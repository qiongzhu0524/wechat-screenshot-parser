from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True, slots=True)
class RecognitionAttempt:
    text: str
    recognizer: str
    elapsed_ms: int
    completed: bool
    selected: bool
    review_reasons: tuple[str, ...]
    confidence: float | None = None


@dataclass(frozen=True, slots=True)
class RecognitionResult:
    text: str
    recognizer: str
    elapsed_ms: int
    completed: bool
    raw_frames: tuple[dict, ...]
    attempts: tuple[RecognitionAttempt, ...] = ()
    confidence: float | None = None


class TextRecognizer(Protocol):
    def recognize(self, image_path: Path) -> RecognitionResult: ...
