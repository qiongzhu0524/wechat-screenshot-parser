# Hybrid OCR

The current OpenCV pipeline can use PaddleOCR as the fast primary recognizer and GLM-OCR as a low-confidence fallback.

## Environment

The project uses Python 3.12 and uv. Paddle is an optional dependency so the default environment remains lightweight.

```bash
uv venv --python 3.12 .venv-paddle
UV_PROJECT_ENVIRONMENT=.venv-paddle uv sync --extra paddle --locked
```

Pinned versions:

- PaddlePaddle 3.3.1 (CPU)
- PaddleOCR 3.7.0

The Paddle adapter disables MKL-DNN because the PaddlePaddle 3.3.1 CPU OneDNN runner fails on the current PP-OCRv6 model attributes. Regular Paddle CPU inference is verified.

## Run

Keep Ollama running with `glm-ocr:q8_0`, then run:

```bash
PYTHONPATH=src .venv-paddle/bin/python \
  scripts/run_batch.py \
  --source-dir ./screenshots \
  --recognizer-mode hybrid \
  --batch-dir ./output/hybrid \
  --paddle-min-confidence 0.80
```

Behavior:

1. OpenCV emits structural roles: `primary`, `quote`, `time`, and `media`. A `primary` region is the main message area, not a promise that it contains only text.
2. PaddleOCR recognizes each `primary`, `quote`, and `time` crop on CPU.
3. A non-empty result with confidence at least `0.80` is accepted.
4. Empty or lower-confidence results are sent to GLM-OCR.
5. Every attempt, confidence, elapsed time, and selected result is stored in JSONL and the atomic region cache.
6. `media` regions remain metadata-only and are not OCR'd.

Hybrid caches are stored under `recognition-cache-hybrid`, separate from pure GLM caches.

## Result schema

Layout and content are separate concerns:

```json
{
  "layout": {"side": "right", "role": "primary"},
  "text": "好的",
  "content": {
    "type": "mixed",
    "description": "微笑表情",
    "emoji": "😊",
    "classification": {"source": "visual_audit", "confidence": 0.94}
  }
}
```

`text` contains transcription only. Emoji, sticker, image, or document descriptions belong in `content.description` and are never inserted into `text`. The complete role-to-content-type matrix is documented in [schema.md](schema.md).

Clean OCR is classified as `text`. Layout `media` remains `unknown` until human review or media analysis supplies a semantic type. OCR anomalies remain `unknown` until a structured content annotation is available. An annotation may resolve the anomaly or keep it reviewable with `crop_issue` or `uncertain_content`.

Outputs are split by purpose:

- `results.jsonl`: cleaned text plus structured content.
- `needs-review.jsonl`: concise human review view without raw model prompts.
- `needs-review-audit.jsonl`: complete OCR evidence and attempts.
- `content-annotations.jsonl`: reusable visual classifications keyed by stable `region_key`.

## Human review

Build the concise queue after a batch completes:

```bash
PYTHONPATH=src .venv/bin/python scripts/apply_human_reviews.py build-queue \
  --batch-dir /path/to/batch
```

Start the local-only reviewer:

```bash
PYTHONPATH=src .venv/bin/python scripts/review_server.py \
  --batch-dir /path/to/batch
```

The reviewer shows source context, the exact crop, current text, sender side, layout role, content type, and concise review reasons. It does not expose raw model output or recognition attempts. Every submission is appended and synced to `review-decisions.jsonl`; the latest `decision_version` for a region wins.

Apply decisions without modifying `results.jsonl`:

```bash
PYTHONPATH=src .venv/bin/python scripts/apply_human_reviews.py apply \
  --batch-dir /path/to/batch
```

This writes `reviewed-results.jsonl` and `reviewed-needs-review.jsonl`. Decisions whose `region_key` is absent from the current result set are rejected, so decisions from an obsolete layout run cannot be applied silently.

## Verified benchmark

A stratified sample of 100 existing crops produced:

- median Paddle latency: 288 ms
- mean Paddle latency: 412 ms
- P90 Paddle latency: 558 ms
- accepted by the 0.80 threshold: 85%
- expected GLM fallback rate: 15%

Benchmark artifacts are intentionally not committed because they may contain private source paths and OCR samples.
