from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from chat_parser.recognition.base import RecognitionResult
from chat_parser.recognition.retrying import (
    ConfidenceFallbackRecognizer,
    RetryingRecognizer,
    ScaledRecognizer,
)


@dataclass
class SequenceRecognizer:
    results: list[RecognitionResult]
    calls: int = 0

    def recognize(self, image_path: Path) -> RecognitionResult:
        result = self.results[self.calls]
        self.calls += 1
        return result


def _result(
    text: str,
    *,
    completed: bool,
    confidence: float | None = None,
    recognizer: str = "fake",
) -> RecognitionResult:
    return RecognitionResult(
        text=text,
        recognizer=recognizer,
        elapsed_ms=10,
        completed=completed,
        raw_frames=(),
        confidence=confidence,
    )


@dataclass
class RecordingRecognizer:
    size: tuple[int, int] | None = None
    suffix: str | None = None

    def recognize(self, image_path: Path) -> RecognitionResult:
        with Image.open(image_path) as image:
            self.size = image.size
        self.suffix = image_path.suffix
        return _result("放大结果", completed=True)


def test_scaled_recognizer_uses_png_with_expected_dimensions(tmp_path):
    image_path = tmp_path / "crop.jpg"
    Image.new("RGB", (40, 20), "white").save(image_path)
    delegate = RecordingRecognizer()

    result = ScaledRecognizer(delegate, scale=2.0).recognize(image_path)

    assert result.text == "放大结果"
    assert delegate.size == (80, 40)
    assert delegate.suffix == ".png"


def test_confidence_fallback_keeps_high_confidence_primary(tmp_path):
    primary = SequenceRecognizer([
        _result("高置信度文本", completed=True, confidence=0.94, recognizer="paddleocr")
    ])
    fallback = SequenceRecognizer([
        _result("不应调用", completed=True, recognizer="glm-ocr")
    ])
    recognizer = ConfidenceFallbackRecognizer(primary, fallback, min_confidence=0.80)

    result = recognizer.recognize(tmp_path / "crop.jpg")

    assert primary.calls == 1
    assert fallback.calls == 0
    assert result.text == "高置信度文本"
    assert result.recognizer == "paddleocr"
    assert result.confidence == 0.94
    assert len(result.attempts) == 1
    assert result.attempts[0].selected is True


def test_confidence_fallback_audits_but_keeps_complete_low_confidence_primary(tmp_path):
    primary = SequenceRecognizer([
        _result("可能识别错", completed=True, confidence=0.52, recognizer="paddleocr")
    ])
    fallback = SequenceRecognizer([
        _result("GLM 识别结果", completed=True, recognizer="glm-ocr")
    ])
    recognizer = ConfidenceFallbackRecognizer(primary, fallback, min_confidence=0.80)

    result = recognizer.recognize(tmp_path / "crop.jpg")

    assert primary.calls == 1
    assert fallback.calls == 1
    assert result.text == "可能识别错"
    assert result.recognizer == "paddleocr"
    assert result.elapsed_ms == 20
    assert len(result.attempts) == 2
    assert result.attempts[0].selected is True
    assert result.attempts[1].selected is False


def test_confidence_fallback_keeps_primary_when_fallback_is_empty(tmp_path):
    primary = SequenceRecognizer([
        _result("可用但低置信度", completed=True, confidence=0.52, recognizer="paddleocr")
    ])
    fallback = SequenceRecognizer([_result("", completed=True, recognizer="glm-ocr")])

    result = ConfidenceFallbackRecognizer(primary, fallback).recognize(tmp_path / "crop.jpg")

    assert result.text == "可用但低置信度"
    assert result.recognizer == "paddleocr"
    assert result.attempts[0].selected is True
    assert result.attempts[1].selected is False


def test_confidence_fallback_keeps_primary_when_fallback_is_incomplete(tmp_path):
    primary = SequenceRecognizer([
        _result("可用但低置信度", completed=True, confidence=0.52, recognizer="paddleocr")
    ])
    fallback = SequenceRecognizer([
        _result("截断结果", completed=False, recognizer="glm-ocr")
    ])

    result = ConfidenceFallbackRecognizer(primary, fallback).recognize(tmp_path / "crop.jpg")

    assert result.text == "可用但低置信度"
    assert result.recognizer == "paddleocr"
    assert result.attempts[0].selected is True
    assert result.attempts[1].selected is False


def test_confidence_fallback_keeps_incomplete_primary_when_it_has_text(tmp_path):
    primary = SequenceRecognizer([
        _result("截断但可审计的原文", completed=False, confidence=0.20, recognizer="paddleocr")
    ])
    fallback = SequenceRecognizer([
        _result("语义可能错误的流畅答案", completed=True, recognizer="glm-ocr")
    ])

    result = ConfidenceFallbackRecognizer(primary, fallback).recognize(tmp_path / "crop.jpg")

    assert result.text == "截断但可审计的原文"
    assert result.recognizer == "paddleocr"
    assert result.attempts[0].selected is True
    assert result.attempts[1].selected is False


def test_confidence_fallback_keeps_primary_when_fallback_is_much_shorter(tmp_path):
    primary = SequenceRecognizer([
        _result("这是一段较长且仍然可用的识别文本", completed=True, confidence=0.52, recognizer="paddleocr")
    ])
    fallback = SequenceRecognizer([_result("短句", completed=True, recognizer="glm-ocr")])

    result = ConfidenceFallbackRecognizer(primary, fallback).recognize(tmp_path / "crop.jpg")

    assert result.text == "这是一段较长且仍然可用的识别文本"
    assert result.recognizer == "paddleocr"


def test_does_not_retry_clean_completed_result(tmp_path):
    first = SequenceRecognizer([_result("正常文本", completed=True)])
    retry = SequenceRecognizer([_result("不应调用", completed=True)])
    recognizer = RetryingRecognizer(first, retry)

    result = recognizer.recognize(tmp_path / "crop.jpg")

    assert first.calls == 1
    assert retry.calls == 0
    assert result.text == "正常文本"
    assert len(result.attempts) == 1
    assert result.attempts[0].selected is True


def test_keeps_primary_when_retry_is_still_repeated_generation(tmp_path):
    repeated_primary = _result("原文内容 " * 30, completed=True)
    repeated_retry = _result("原文改写 " * 10, completed=True)
    first = SequenceRecognizer([repeated_primary])
    retry = SequenceRecognizer([repeated_retry])

    result = RetryingRecognizer(first, retry).recognize(tmp_path / "crop.jpg")

    assert retry.calls == 1
    assert result.text == repeated_primary.text
    assert result.attempts[0].selected is True
    assert result.attempts[1].selected is False


def test_retries_incomplete_result_and_selects_completed_attempt(tmp_path):
    first = SequenceRecognizer([_result("部分文本", completed=False)])
    retry = SequenceRecognizer([_result("完整文本", completed=True)])
    recognizer = RetryingRecognizer(first, retry)

    result = recognizer.recognize(tmp_path / "crop.jpg")

    assert first.calls == 1
    assert retry.calls == 1
    assert result.text == "完整文本"
    assert result.completed is True
    assert len(result.attempts) == 2
    assert result.attempts[0].selected is False
    assert result.attempts[1].selected is True
