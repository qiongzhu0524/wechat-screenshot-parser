import argparse
import hashlib
import json
import os
import time
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
from PIL import Image

from chat_parser.cleaning import clean_row, review_view
from chat_parser.content import apply_content_annotation, derive_content
from chat_parser.domain.models import BBox, Tile
from chat_parser.layout.opencv_wechat import OpenCvWeChatDetector
from chat_parser.recognition.glm_ollama import GlmOcrRecognizer, TRANSCRIPTION_PROMPT
from chat_parser.recognition.paddle import PaddleOcrRecognizer
from chat_parser.recognition.retrying import (
    ConfidenceFallbackRecognizer,
    RetryingRecognizer,
    ScaledRecognizer,
)
from chat_parser.schema_migration import migrate_batch_schema

OCR_ROLES = frozenset({"primary", "quote", "time"})


def write_json_atomic(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def write_jsonl_atomic(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def emit(status_path: Path, event: str, **values) -> None:
    row = {"at": datetime.now(timezone.utc).isoformat(), "event": event, **values}
    status_path.parent.mkdir(parents=True, exist_ok=True)
    with status_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(row, ensure_ascii=False), flush=True)


def stable_region_key(image_path: Path, region) -> str:
    bbox = region.source_bbox
    identity = f"{image_path.name}|{bbox.x1},{bbox.y1},{bbox.x2},{bbox.y2}|{region.side}"
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()[:20]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cache_metadata(
    image_path: Path,
    recognizer_identity: str,
    detector: OpenCvWeChatDetector,
    region,
) -> dict:
    bbox = region.source_bbox
    return {
        "cache_version": 2,
        "source_sha256": file_sha256(image_path),
        "recognizer": recognizer_identity,
        "detector": asdict(detector),
        "region": {
            "bbox": [bbox.x1, bbox.y1, bbox.x2, bbox.y2],
            "side": region.side,
            "role": region.layout_role,
            "detector": region.detector,
            "confidence": region.confidence,
        },
    }


def cached_ocr(envelope: object, expected_metadata: dict) -> dict | None:
    if not isinstance(envelope, dict):
        return None
    if envelope.get("cache_metadata") != expected_metadata:
        return None
    ocr = envelope.get("ocr")
    return ocr if isinstance(ocr, dict) else None


def recognizer_identity(args) -> str:
    configuration = {
        "mode": args.recognizer_mode,
        "model": args.model,
        "endpoint": args.ollama_url,
        "prompt": TRANSCRIPTION_PROMPT,
        "retry_num_predict": args.retry_num_predict,
        "retry_scale": args.retry_scale,
        "paddle_lang": args.paddle_lang,
        "paddle_min_confidence": args.paddle_min_confidence,
    }
    return hashlib.sha256(
        json.dumps(configuration, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()


def detect_regions(image_path: Path, detector: OpenCvWeChatDetector):
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"unable to read image: {image_path}")
    height, width = image.shape[:2]
    tile = Tile(
        tile_id=f"{image_path.name}:full",
        source_path=str(image_path),
        source_bbox=BBox(0, 0, width, height),
        overlap_before=0,
        overlap_after=0,
    )
    return detector.detect(image_path, tile)


def serialize_attempts(result) -> list[dict]:
    return [
        {
            "text": attempt.text,
            "recognizer": attempt.recognizer,
            "elapsed_ms": attempt.elapsed_ms,
            "completed": attempt.completed,
            "selected": attempt.selected,
            "review_reasons": list(attempt.review_reasons),
            "confidence": attempt.confidence,
        }
        for attempt in result.attempts
    ]


def layout_row(image_path: Path, image_index: int, region_index: int, region) -> dict:
    bbox = region.source_bbox
    return {
        "region_id": f"{image_path.name}:region-{region_index:04d}",
        "region_key": stable_region_key(image_path, region),
        "image_index": image_index,
        "source": {
            "path": str(image_path),
            "bbox": [bbox.x1, bbox.y1, bbox.x2, bbox.y2],
        },
        "layout": {
            "side": region.side,
            "role": region.layout_role,
            "detector": region.detector,
            "confidence": region.confidence,
        },
    }


def recognize_with_recovery(recognizer, crop_path: Path, attempts: int = 3):
    last_error = None
    for attempt in range(1, attempts + 1):
        try:
            return recognizer.recognize(crop_path)
        except Exception as exc:
            last_error = exc
            if attempt < attempts:
                time.sleep(5 * attempt)
    raise RuntimeError(f"OCR failed after {attempts} attempts: {last_error}") from last_error


def rebuild_aggregate(batch_dir: Path) -> list[dict]:
    rows = []
    for path in sorted((batch_dir / "images").glob("image-*/cleaned.jsonl")):
        rows.extend(
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    write_jsonl_atomic(batch_dir / "results.jsonl", rows)
    review_rows = [row for row in rows if row.get("quality", {}).get("needs_review")]
    write_jsonl_atomic(
        batch_dir / "needs-review.jsonl",
        [review_view(row) for row in review_rows],
    )
    write_jsonl_atomic(batch_dir / "needs-review-audit.jsonl", review_rows)
    classified_rows = [
        row
        for row in rows
        if str(row.get("content", {}).get("classification", {}).get("source", ""))
        .startswith("visual_audit")
    ]
    write_jsonl_atomic(batch_dir / "content-classification-audit.jsonl", classified_rows)
    return rows


def write_summary(
    source_dir: Path,
    batch_dir: Path,
    images: list[Path],
    rows: list[dict],
    *,
    completed: bool,
) -> None:
    types = Counter(row["layout"]["role"] for row in rows)
    statuses = Counter(row["ocr_status"] for row in rows)
    elapsed = [row.get("elapsed_ms", 0) for row in rows if row["ocr_status"] == "completed"]
    summary = {
        "source_dir": str(source_dir),
        "batch_dir": str(batch_dir),
        "completed": completed,
        "image_count": len(images),
        "result_count": len(rows),
        "layout_types": dict(types),
        "ocr_statuses": dict(statuses),
        "ocr_elapsed_ms": sum(elapsed),
        "review_count": sum(row.get("quality", {}).get("needs_review", False) for row in rows),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    write_json_atomic(batch_dir / "summary.json", summary)


def clean_and_classify(row: dict, annotations: dict[str, dict]) -> dict:
    cleaned = clean_row(row) if row["ocr_status"] == "completed" else row
    annotation = annotations.get(cleaned["region_key"])
    return (
        apply_content_annotation(cleaned, annotation)
        if annotation is not None
        else derive_content(cleaned)
    )


def load_content_annotations(batch_dir: Path) -> dict[str, dict]:
    path = batch_dir / "content-annotations.jsonl"
    if not path.is_file():
        return {}
    annotations = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        annotation = json.loads(line)
        key = annotation["region_key"]
        if key in annotations:
            raise ValueError(f"duplicate content annotation: {key}")
        annotations[key] = annotation
    return annotations


def rebuild_cleaned_outputs(batch_dir: Path, images: list[Path]) -> list[dict]:
    image_root = batch_dir / "images"
    image_dirs = sorted(path for path in image_root.glob("image-*") if path.is_dir())
    if len(image_dirs) != len(images):
        raise RuntimeError(
            f"expected {len(images)} image directories, found {len(image_dirs)}"
        )

    annotations = load_content_annotations(batch_dir)
    for image_dir in image_dirs:
        recognition_path = image_dir / "recognitions.jsonl"
        if not recognition_path.is_file():
            raise RuntimeError(f"missing raw recognitions: {recognition_path}")
        rows = [
            json.loads(line)
            for line in recognition_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        cleaned = [clean_and_classify(row, annotations) for row in rows]
        write_jsonl_atomic(image_dir / "cleaned.jsonl", cleaned)

    return rebuild_aggregate(batch_dir)


def process(args) -> int:
    source_dir = args.source_dir
    batch_dir = args.batch_dir
    status_path = batch_dir / "status.jsonl"
    images = sorted(
        path
        for pattern in ("*.jpg", "*.jpeg", "*.png")
        for path in source_dir.glob(pattern)
    )
    if not images:
        raise ValueError(f"no JPG, JPEG, or PNG screenshots found in {source_dir}")
    if args.limit_images:
        images = images[: args.limit_images]

    if args.migrate_schema_from is not None:
        summary = migrate_batch_schema(args.migrate_schema_from, batch_dir)
        aggregate = rebuild_cleaned_outputs(batch_dir, images)
        write_summary(source_dir, batch_dir, images, aggregate, completed=True)
        print(json.dumps({**summary, "review_count": sum(
            row.get("quality", {}).get("needs_review", False) for row in aggregate
        )}, ensure_ascii=False))
        return 0

    if args.reclean_only:
        aggregate = rebuild_cleaned_outputs(batch_dir, images)
        write_summary(source_dir, batch_dir, images, aggregate, completed=True)
        print(
            json.dumps(
                {
                    "images": len(images),
                    "rows": len(aggregate),
                    "review_count": sum(
                        row.get("quality", {}).get("needs_review", False)
                        for row in aggregate
                    ),
                },
                ensure_ascii=False,
            )
        )
        return 0

    annotations = load_content_annotations(batch_dir)
    detector = OpenCvWeChatDetector()

    if args.dry_run:
        counts = Counter()
        for image_index, image_path in enumerate(images, 1):
            regions = detect_regions(image_path, detector)
            counts.update(region.layout_role for region in regions)
            print(f"{image_index:02d}/{len(images)} {image_path.name} {len(regions)}", flush=True)
        ocr_count = sum(counts[kind] for kind in OCR_ROLES)
        print(json.dumps({"images": len(images), "regions": sum(counts.values()), "types": dict(counts), "ocr_requests": ocr_count}, ensure_ascii=False))
        return 0

    glm = GlmOcrRecognizer(endpoint=args.ollama_url, model=args.model)
    strict = GlmOcrRecognizer(
        endpoint=args.ollama_url,
        model=args.model,
        prompt=TRANSCRIPTION_PROMPT,
        num_predict=args.retry_num_predict,
    )
    if args.recognizer_mode == "hybrid":
        recognizer = ConfidenceFallbackRecognizer(
            PaddleOcrRecognizer(lang=args.paddle_lang, device="cpu"),
            glm,
            min_confidence=args.paddle_min_confidence,
        )
        cache_dir = batch_dir / "recognition-cache-hybrid"
    else:
        recognizer = RetryingRecognizer(glm, ScaledRecognizer(strict, scale=args.retry_scale))
        cache_dir = batch_dir / "recognition-cache"
    crops_dir = batch_dir / "crops"
    cache_dir.mkdir(parents=True, exist_ok=True)
    crops_dir.mkdir(parents=True, exist_ok=True)
    identity = recognizer_identity(args)

    completed_ocr = 0
    emit(status_path, "batch_started", images=len(images), model=args.model)
    for image_index, image_path in enumerate(images, 1):
        image_dir = batch_dir / "images" / f"image-{image_index:03d}"
        regions = detect_regions(image_path, detector)
        rows = []
        emit(status_path, "image_started", position=image_index, image=image_path.name, regions=len(regions))
        with Image.open(image_path) as source:
            source.load()
            for region_index, region in enumerate(regions):
                base = layout_row(image_path, image_index, region_index, region)
                key = base["region_key"]
                if region.layout_role not in OCR_ROLES:
                    rows.append({
                        **base,
                        "ocr_status": "skipped_non_text",
                        "text": "",
                        "recognizer": None,
                        "elapsed_ms": 0,
                        "completed": True,
                        "recognition_attempts": [],
                    })
                    continue

                cache_path = cache_dir / f"{key}.json"
                metadata = cache_metadata(image_path, identity, detector, region)
                if cache_path.is_file():
                    try:
                        envelope = json.loads(cache_path.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError):
                        envelope = None
                    cached = cached_ocr(envelope, metadata)
                    if cached is not None:
                        rows.append({**base, **cached})
                        continue
                if args.max_ocr and completed_ocr >= args.max_ocr:
                    write_jsonl_atomic(image_dir / "recognitions.jsonl", rows)
                    cleaned = [clean_and_classify(row, annotations) for row in rows]
                    write_jsonl_atomic(image_dir / "cleaned.jsonl", cleaned)
                    aggregate = rebuild_aggregate(batch_dir)
                    write_summary(source_dir, batch_dir, images, aggregate, completed=False)
                    emit(status_path, "batch_stopped_at_limit", max_ocr=args.max_ocr)
                    return 0

                bbox = region.source_bbox
                crop_path = crops_dir / f"{key}.jpg"
                source.crop((bbox.x1, bbox.y1, bbox.x2, bbox.y2)).save(crop_path, quality=95)
                try:
                    result = recognize_with_recovery(recognizer, crop_path)
                    ocr = {
                        "ocr_status": "completed",
                        "text": result.text,
                        "recognizer": result.recognizer,
                        "confidence": result.confidence,
                        "elapsed_ms": result.elapsed_ms,
                        "completed": result.completed,
                        "recognition_attempts": serialize_attempts(result),
                    }
                    row = {**base, **ocr}
                    write_json_atomic(
                        cache_path,
                        {"cache_metadata": metadata, "ocr": ocr},
                    )
                    rows.append(row)
                    completed_ocr += 1
                    emit(
                        status_path,
                        "region_completed",
                        position=image_index,
                        region=region_index,
                        region_key=key,
                        type=region.layout_role,
                        elapsed_ms=result.elapsed_ms,
                    )
                except Exception as exc:
                    rows.append({
                        **base,
                        "ocr_status": "failed",
                        "text": "",
                        "recognizer": args.model,
                        "elapsed_ms": 0,
                        "completed": False,
                        "recognition_attempts": [],
                        "error": str(exc),
                    })
                    emit(status_path, "region_failed", position=image_index, region=region_index, region_key=key, error=str(exc))

        write_jsonl_atomic(image_dir / "recognitions.jsonl", rows)
        cleaned = [clean_and_classify(row, annotations) for row in rows]
        write_jsonl_atomic(image_dir / "cleaned.jsonl", cleaned)
        aggregate = rebuild_aggregate(batch_dir)
        write_summary(source_dir, batch_dir, images, aggregate, completed=False)
        emit(status_path, "image_completed", position=image_index, image=image_path.name, rows=len(rows))

    aggregate = rebuild_aggregate(batch_dir)
    write_summary(source_dir, batch_dir, images, aggregate, completed=True)
    failures = sum(row["ocr_status"] == "failed" for row in aggregate)
    emit(status_path, "batch_completed", images=len(images), rows=len(aggregate), failures=failures)
    return 1 if failures else 0


def parse_args():
    parser = argparse.ArgumentParser(
        description="Batch-recognize WeChat screenshots into auditable JSONL records."
    )
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--batch-dir", type=Path, required=True)
    parser.add_argument("--model", default="glm-ocr:q8_0")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--recognizer-mode", choices=("glm", "hybrid"), default="glm")
    parser.add_argument("--paddle-lang", default="ch")
    parser.add_argument("--paddle-min-confidence", type=float, default=0.80)
    parser.add_argument("--retry-scale", type=float, default=2.0)
    parser.add_argument("--retry-num-predict", type=int, default=256)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--migrate-schema-from", type=Path)
    parser.add_argument("--reclean-only", action="store_true")
    parser.add_argument("--limit-images", type=int)
    parser.add_argument("--max-ocr", type=int)
    args = parser.parse_args()
    return args


if __name__ == "__main__":
    raise SystemExit(process(parse_args()))
