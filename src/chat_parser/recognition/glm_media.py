from __future__ import annotations

import base64
import json
import urllib.error
import urllib.request
from pathlib import Path


MEDIA_PROMPT = """分析这个微信聊天媒体裁图，只输出一个 JSON 对象，不要 Markdown，不要解释。
字段：
- media_type: image、sticker、share_card、document_card、video、unknown 之一
- description: 不超过 40 个汉字的客观简短描述；看不清就写“聊天中的媒体内容”
- visible_text: 确实可见的文字原文，没有则为空字符串
- confidence: 0 到 1
不要猜测人物身份、关系、事件背景或不可见信息。微信表情包/贴纸归 sticker；链接分享卡片归 share_card；文件卡片归 document_card。"""


class GlmMediaAnalyzer:
    def __init__(
        self,
        endpoint: str = "http://127.0.0.1:11434",
        model: str = "glm-ocr:q8_0",
        timeout_seconds: int = 300,
    ):
        self.endpoint = endpoint.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds

    def analyze(self, image_path: Path) -> dict:
        image_path = Path(image_path)
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        payload = {
            "model": self.model,
            "prompt": MEDIA_PROMPT,
            "images": [base64.b64encode(image_path.read_bytes()).decode("ascii")],
            "stream": False,
            "format": "json",
            "options": {"temperature": 0, "num_ctx": 4096, "num_predict": 256},
        }
        request = urllib.request.Request(
            f"{self.endpoint}/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                frame = json.loads(response.read())
        except urllib.error.URLError as exc:
            raise RuntimeError(f"cannot reach Ollama at {self.endpoint}: {exc}") from exc
        if frame.get("error"):
            raise RuntimeError(frame["error"])
        raw = str(frame.get("response") or "").strip()
        if raw.startswith("```"):
            raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        try:
            value = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError("media analyzer returned invalid JSON") from exc
        if not isinstance(value, dict):
            raise ValueError("media analyzer response must be a JSON object")
        return value
