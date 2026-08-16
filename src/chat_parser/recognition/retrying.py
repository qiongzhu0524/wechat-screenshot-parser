from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image

from chat_parser.cleaning import clean_text
from chat_parser.recognition.base import RecognitionAttempt, RecognitionResult, TextRecognizer


class ScaledRecognizer:
    def __init__(self, delegate: TextRecognizer, scale: float = 2.0):
        if scale <= 0:
            raise ValueError("scale must be positive")
        self.delegate = delegate
        self.scale = scale

    def recognize(self, image_path: Path) -> RecognitionResult:
        with Image.open(image_path) as image:
            image.load()
            size = (
                max(1, round(image.width * self.scale)),
                max(1, round(image.height * self.scale)),
            )
            resized = image.resize(size, Image.Resampling.LANCZOS)
            with NamedTemporaryFile(suffix=".png") as temporary:
                resized.save(temporary.name, format="PNG")
                return self.delegate.recognize(Path(temporary.name))


class ConfidenceFallbackRecognizer:
    def __init__(
        self,
        primary: TextRecognizer,
        fallback: TextRecognizer,
        min_confidence: float = 0.8,
    ):
        self.primary = primary
        self.fallback = fallback
        self.min_confidence = min_confidence

    def recognize(self, image_path: Path) -> RecognitionResult:
        first = self.primary.recognize(image_path)
        if (
            first.completed
            and bool(first.text.strip())
            and first.confidence is not None
            and first.confidence >= self.min_confidence
        ):
            quality = clean_text(first.text, completed=first.completed)
            attempt = RecognitionAttempt(
                text=first.text,
                recognizer=first.recognizer,
                elapsed_ms=first.elapsed_ms,
                completed=first.completed,
                selected=True,
                review_reasons=quality.review_reasons,
                confidence=first.confidence,
            )
            return RecognitionResult(
                text=first.text,
                recognizer=first.recognizer,
                elapsed_ms=first.elapsed_ms,
                completed=first.completed,
                raw_frames=first.raw_frames,
                attempts=(attempt,),
                confidence=first.confidence,
            )

        second = self.fallback.recognize(image_path)
        first_quality = clean_text(first.text, completed=first.completed)
        second_quality = clean_text(second.text, completed=second.completed)
        primary_missing = not first_quality.text_clean
        use_fallback = (
            primary_missing
            and second.completed
            and bool(second_quality.text_clean)
            and not second_quality.needs_review
            and not second_quality.generation_warnings
        )
        selected = second if use_fallback else first
        attempts = (
            RecognitionAttempt(
                text=first.text,
                recognizer=first.recognizer,
                elapsed_ms=first.elapsed_ms,
                completed=first.completed,
                selected=not use_fallback,
                review_reasons=first_quality.review_reasons,
                confidence=first.confidence,
            ),
            RecognitionAttempt(
                text=second.text,
                recognizer=second.recognizer,
                elapsed_ms=second.elapsed_ms,
                completed=second.completed,
                selected=use_fallback,
                review_reasons=second_quality.review_reasons,
                confidence=second.confidence,
            ),
        )
        return RecognitionResult(
            text=selected.text,
            recognizer=selected.recognizer,
            elapsed_ms=first.elapsed_ms + second.elapsed_ms,
            completed=selected.completed,
            raw_frames=selected.raw_frames,
            attempts=attempts,
            confidence=selected.confidence,
        )


class RetryingRecognizer:
    def __init__(self, primary: TextRecognizer, retry: TextRecognizer):
        self.primary = primary
        self.retry = retry

    def recognize(self, image_path: Path) -> RecognitionResult:
        first = self.primary.recognize(image_path)
        first_quality = clean_text(first.text, completed=first.completed)
        results = [first]
        qualities = [first_quality]

        if first_quality.needs_review or first_quality.generation_warnings:
            second = self.retry.recognize(image_path)
            results.append(second)
            qualities.append(clean_text(second.text, completed=second.completed))

        selected_index = 0
        if len(results) == 2:
            second_quality = qualities[1]
            retry_resolved_quality = (
                not second_quality.needs_review
                and not second_quality.generation_warnings
            )
            retry_completed_missing_primary = (
                (not first.completed or not first_quality.text_clean)
                and results[1].completed
                and bool(second_quality.text_clean)
            )
            if retry_resolved_quality or retry_completed_missing_primary:
                selected_index = 1
        selected = results[selected_index]
        attempts = tuple(
            RecognitionAttempt(
                text=result.text,
                recognizer=result.recognizer,
                elapsed_ms=result.elapsed_ms,
                completed=result.completed,
                selected=index == selected_index,
                review_reasons=quality.review_reasons,
                confidence=result.confidence,
            )
            for index, (result, quality) in enumerate(zip(results, qualities, strict=True))
        )
        return RecognitionResult(
            text=selected.text,
            recognizer=selected.recognizer,
            elapsed_ms=sum(result.elapsed_ms for result in results),
            completed=selected.completed,
            raw_frames=selected.raw_frames,
            attempts=attempts,
            confidence=selected.confidence,
        )
