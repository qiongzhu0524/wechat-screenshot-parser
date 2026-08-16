# WeChat Screenshot Parser

将微信聊天长截图识别为可审计、可人工修正的结构化 JSONL 数据。

这个仓库只负责 **识别层**：

```text
聊天截图
  -> 布局检测
  -> OCR
  -> 内容分类
  -> 人工复核
  -> 媒体资产化
  -> 结构化聊天记录
```

RAG、知识库、人物风格建模和 Agent 不在本仓库中实现。它们应消费本项目导出的结构化数据，并放在独立项目中演进。

## Features

- OpenCV 微信布局检测：区分左右消息、引用、媒体和时间区域
- Hybrid OCR：PaddleOCR CPU 优先，低置信度时回退到本地 GLM-OCR
- 可恢复批处理：区域级缓存、原子写入、状态日志
- 审计友好：保留原始 bbox、OCR 尝试和置信度
- 本地人工复核：修正文案、布局角色、内容类型和裁切框
- 追加式人工决定：不覆盖原始识别结果，可确定性重放
- 媒体管线：稳定资产 ID、SHA-256 去重、实际图片引用和分析缓存
- Transcript 导出：JSONL、Markdown、分页 Markdown 和 HTML 预览

## Architecture

```mermaid
flowchart LR
    A[WeChat screenshots] --> B[OpenCV layout detector]
    B --> C[PaddleOCR]
    C -->|low confidence| D[GLM-OCR fallback]
    C --> E[Cleaned JSONL]
    D --> E
    E --> F[Human review]
    F --> G[Reviewed JSONL]
    G --> H[Media assets and manifest]
    H --> I[Transcript JSONL / Markdown / HTML]
```

布局角色与内容语义分开保存。例如，`media` 表示几何布局，不自动等同于 `image`。

## Requirements

- Python 3.12
- [uv](https://docs.astral.sh/uv/)
- Ollama 和 `glm-ocr:q8_0`，用于 GLM OCR 或 hybrid fallback
- PaddleOCR 可选，仅 hybrid 模式需要

基础环境：

```bash
uv sync --locked
```

包含 PaddleOCR 的独立环境：

```bash
uv venv --python 3.12 .venv-paddle
UV_PROJECT_ENVIRONMENT=.venv-paddle uv sync --extra paddle --locked
```

Paddle 依赖较大，建议与默认开发环境分开。

## Quick Start

将 JPG、JPEG 或 PNG 截图放入独立目录。输入截图和输出数据默认都被 Git 忽略。

### 1. 检查布局

`--dry-run` 只检测布局，不调用 OCR：

```bash
.venv/bin/python scripts/run_batch.py \
  --source-dir ./screenshots \
  --batch-dir ./output/demo \
  --dry-run
```

### 2. 批量识别

Hybrid 模式：

```bash
.venv-paddle/bin/python scripts/run_batch.py \
  --source-dir ./screenshots \
  --batch-dir ./output/demo \
  --recognizer-mode hybrid \
  --paddle-min-confidence 0.80
```

纯 GLM 模式：

```bash
.venv/bin/python scripts/run_batch.py \
  --source-dir ./screenshots \
  --batch-dir ./output/demo \
  --recognizer-mode glm
```

批处理可安全续跑；已完成区域由缓存恢复。缓存绑定源图内容和 OCR 配置，替换截图或切换模型参数时会自动失效。

### 3. 人工复核

构建审核队列：

```bash
.venv/bin/python scripts/apply_human_reviews.py \
  --batch-dir ./output/demo \
  build-queue
```

启动本地审核页：

```bash
.venv/bin/python scripts/review_server.py \
  --batch-dir ./output/demo \
  --port 8765
```

打开 <http://127.0.0.1:8765>。审核决定追加写入 `review-decisions.jsonl`，不会修改原始 `results.jsonl`。

应用最终决定：

```bash
.venv/bin/python scripts/apply_human_reviews.py \
  --batch-dir ./output/demo \
  apply
```

生成：

- `reviewed-results.jsonl`
- `reviewed-needs-review.jsonl`

### 4. 处理媒体

```bash
.venv/bin/python scripts/process_media.py \
  --results ./output/demo/reviewed-results.jsonl \
  --output-dir ./output/media
```

媒体分析质量依赖所用视觉模型。OCR-only 模型产生的开放式描述不会被当作可靠 RAG 文本。

### 5. 导出结构化聊天记录

```bash
.venv/bin/python scripts/export_existing_transcript.py \
  --results ./output/media/media-enriched-results.jsonl \
  --output-dir ./output/transcript

.venv/bin/python scripts/render_transcript_html.py \
  --jsonl ./output/transcript/chat-transcript-preview.jsonl \
  --summary ./output/transcript/summary.json \
  --output ./output/transcript/chat-transcript-preview.html
```

面向下游系统的主要交付物：

- `chat-transcript-preview.jsonl`：去除截图重叠后的聊天记录
- `media-enriched-results.jsonl`：完整区域级结构和媒体元数据
- `media/manifest.jsonl`：稳定媒体 ID、路径、哈希及引用关系

字段说明见 [docs/schema.md](docs/schema.md)。Hybrid OCR 细节见 [docs/hybrid-ocr.md](docs/hybrid-ocr.md)。

## Tests

```bash
uv run pytest -q
```

涉及真实本地模型的测试使用 `local_model` marker，可按环境选择运行。

## Privacy

聊天截图、OCR 结果、人工审核日志和媒体资产通常包含隐私信息。本仓库的 `.gitignore` 默认排除截图、JSONL、输出目录、模型文件和本地环境。推送前仍应执行：

```bash
git status --short
git diff --cached --check
```

不要提交真实聊天数据、API key、模型权重或本机缓存。

## Acknowledgements

本项目早期方向受 [pochy/chat-screenshot-parser](https://github.com/pochy/chat-screenshot-parser) 启发。当前代码库已作为独立的截图解析流程重新实现。
