import time
from pathlib import Path
from typing import Any, Iterable, Mapping

from chat_parser.recognition.base import RecognitionResult


def _mapping(result: Any) -> Mapping[str, Any]:
    if isinstance(result, Mapping):
        return result.get("res", result)
    json_value = getattr(result, "json", None)
    if callable(json_value):
        json_value = json_value()
    if isinstance(json_value, Mapping):
        return json_value.get("res", json_value)
    raise TypeError(f"unsupported PaddleOCR result type: {type(result).__name__}")


def _box_values(box: Any) -> list[float]:
    if hasattr(box, "tolist"):
        box = box.tolist()
    if len(box) == 4 and not isinstance(box[0], (list, tuple)):
        return [float(value) for value in box]
    points = box
    xs = [float(point[0]) for point in points]
    ys = [float(point[1]) for point in points]
    return [min(xs), min(ys), max(xs), max(ys)]


def parse_paddle_result(results: Iterable[Any]) -> tuple[str, float, list[dict]]:
    lines = []
    for raw_result in results:
        result = _mapping(raw_result)
        texts = result.get("rec_texts", [])
        scores = result.get("rec_scores", [])
        boxes = result.get("rec_boxes", result.get("rec_polys", []))
        for text, score, box in zip(texts, scores, boxes, strict=True):
            value = str(text).strip()
            if not value:
                continue
            x1, y1, x2, y2 = _box_values(box)
            lines.append(
                {
                    "text": value,
                    "confidence": float(score),
                    "bbox": [round(x1), round(y1), round(x2), round(y2)],
                }
            )

    lines.sort(key=lambda line: (line["bbox"][1], line["bbox"][0]))
    rows: list[list[dict]] = []
    for line in lines:
        y1, y2 = line["bbox"][1], line["bbox"][3]
        height = max(1, y2 - y1)
        if rows:
            previous_y = rows[-1][0]["bbox"][1]
            if abs(y1 - previous_y) <= max(4, round(height * 0.5)):
                rows[-1].append(line)
                rows[-1].sort(key=lambda item: item["bbox"][0])
                continue
        rows.append([line])

    text = "\n".join(" ".join(line["text"] for line in row) for row in rows)
    confidence = sum(line["confidence"] for line in lines) / len(lines) if lines else 0.0
    return text, confidence, [line for row in rows for line in row]


class PaddleOcrRecognizer:
    def __init__(self, *, lang: str = "ch", device: str = "cpu"):
        try:
            from paddleocr import PaddleOCR
        except ImportError as exc:
            raise RuntimeError(
                "PaddleOCR is not installed; run this recognizer with .venv-paddle"
            ) from exc

        self.lang = lang
        self.device = device
        self._ocr = PaddleOCR(
            lang=lang,
            device=device,
            enable_mkldnn=False,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
        )

    def recognize(self, image_path: Path) -> RecognitionResult:
        image_path = Path(image_path)
        if not image_path.is_file():
            raise FileNotFoundError(image_path)

        started = time.monotonic()
        results = list(self._ocr.predict(str(image_path)))
        text, confidence, lines = parse_paddle_result(results)
        return RecognitionResult(
            text=text,
            recognizer=f"paddleocr:3.7.0:{self.lang}:{self.device}",
            elapsed_ms=round((time.monotonic() - started) * 1000),
            completed=True,
            raw_frames=({"lines": lines},),
            confidence=confidence,
        )
