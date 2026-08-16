import base64
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

from chat_parser.recognition.base import RecognitionResult


TRANSCRIPTION_PROMPT = "逐字识别图片中的文字，只输出原文。"


class GlmOcrRecognizer:
    def __init__(
        self,
        endpoint: str = "http://127.0.0.1:11434",
        model: str = "glm-ocr:q8_0",
        timeout_seconds: int = 300,
        prompt: str = TRANSCRIPTION_PROMPT,
        num_ctx: int = 4096,
        num_predict: int = 256,
    ):
        self.endpoint = endpoint.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.prompt = prompt
        self.num_ctx = num_ctx
        self.num_predict = num_predict

    def recognize(self, image_path: Path) -> RecognitionResult:
        image_path = Path(image_path)
        if not image_path.is_file():
            raise FileNotFoundError(image_path)

        payload = {
            "model": self.model,
            "prompt": self.prompt,
            "images": [base64.b64encode(image_path.read_bytes()).decode("ascii")],
            "stream": True,
            "options": {
                "temperature": 0,
                "num_ctx": self.num_ctx,
                "num_predict": self.num_predict,
            },
        }
        request = urllib.request.Request(
            f"{self.endpoint}/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )

        frames = []
        started = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                for raw_line in response:
                    if not raw_line.strip():
                        continue
                    frame = json.loads(raw_line)
                    if frame.get("error"):
                        raise RuntimeError(frame["error"])
                    frames.append(frame)
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"cannot reach Ollama at {self.endpoint}: {exc}"
            ) from exc

        if not frames:
            raise RuntimeError("Ollama returned an empty response")

        return RecognitionResult(
            text="".join(frame.get("response", "") for frame in frames),
            recognizer=self.model,
            elapsed_ms=round((time.monotonic() - started) * 1000),
            completed=bool(frames[-1].get("done", False)),
            raw_frames=tuple(frames),
        )
