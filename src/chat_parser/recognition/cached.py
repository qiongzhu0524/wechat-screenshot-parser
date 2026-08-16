import json
from pathlib import Path

from chat_parser.recognition.base import RecognitionResult, TextRecognizer


class CachedRecognizer:
    def __init__(self, cache_dir: Path, fallback: TextRecognizer | None = None):
        self.cache_dir = cache_dir
        self.fallback = fallback

    def recognize(self, image_path: Path) -> RecognitionResult:
        cache_path = self.cache_dir / f"{image_path.stem}.json"
        if cache_path.is_file():
            try:
                row = json.loads(cache_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                row = None
            if row and row.get("ocr_status", "completed") == "completed":
                recognizer = row.get("recognizer") or "unknown"
                return RecognitionResult(
                    text=row.get("text", ""),
                    recognizer=f"cache:{recognizer}",
                    elapsed_ms=0,
                    completed=bool(row.get("completed", True)),
                    raw_frames=({"cache_path": str(cache_path)},),
                )

        if self.fallback is None:
            raise FileNotFoundError(f"no cached recognition for {image_path.stem}")
        return self.fallback.recognize(image_path)
