import hashlib
import json
import os
from dataclasses import asdict, dataclass, is_dataclass
from datetime import timedelta, timezone
from pathlib import Path

from PIL import Image

from chat_parser.domain.models import BBox, SourceImage
from chat_parser.imaging.tiler import build_tiles, parse_capture_time
from chat_parser.layout.base import LayoutDetector, WholeTileDetector
from chat_parser.recognition.base import TextRecognizer


@dataclass(frozen=True, slots=True)
class PipelineConfig:
    tile_height: int = 2400
    tile_overlap: int = 240
    capture_timezone_hours: int = 8
    jpeg_quality: int = 95


@dataclass(frozen=True, slots=True)
class RecognitionArtifact:
    region_id: str
    tile_id: str
    source_path: str
    source_bbox: BBox
    captured_at: str | None
    message_time: str | None
    time_source: str
    time_confidence: float | None
    side: str
    layout_role: str
    layout_detector: str
    layout_confidence: float | None
    text: str
    recognizer: str
    elapsed_ms: int
    completed: bool
    recognition_attempts: tuple[dict, ...] = ()

    def to_json(self) -> dict:
        return {
            "region_id": self.region_id,
            "tile_id": self.tile_id,
            "source": {
                "path": self.source_path,
                "captured_at": self.captured_at,
                "bbox": list(asdict(self.source_bbox).values()),
            },
            "message_time": self.message_time,
            "time_source": self.time_source,
            "time_confidence": self.time_confidence,
            "layout": {
                "side": self.side,
                "role": self.layout_role,
                "detector": self.layout_detector,
                "confidence": self.layout_confidence,
            },
            "text": self.text,
            "recognizer": self.recognizer,
            "elapsed_ms": self.elapsed_ms,
            "completed": self.completed,
            "recognition_attempts": list(self.recognition_attempts),
        }

    @classmethod
    def from_json(cls, value: dict) -> "RecognitionArtifact":
        source = value["source"]
        layout = value["layout"]
        return cls(
            region_id=value["region_id"],
            tile_id=value["tile_id"],
            source_path=source["path"],
            source_bbox=BBox(*source["bbox"]),
            captured_at=source["captured_at"],
            message_time=value.get("message_time"),
            time_source=value.get("time_source", "unknown"),
            time_confidence=value.get("time_confidence"),
            side=layout["side"],
            layout_role=layout["role"],
            layout_detector=layout["detector"],
            layout_confidence=layout["confidence"],
            text=value["text"],
            recognizer=value["recognizer"],
            elapsed_ms=value["elapsed_ms"],
            completed=value["completed"],
            recognition_attempts=tuple(value.get("recognition_attempts", ())),
        )


class ScreenshotPipeline:
    def __init__(
        self,
        recognizer: TextRecognizer,
        config: PipelineConfig | None = None,
        layout_detector: LayoutDetector | None = None,
        cache_identity: str | None = None,
    ):
        self.recognizer = recognizer
        self.config = config or PipelineConfig()
        self.layout_detector = layout_detector or WholeTileDetector()
        recognizer_type = type(recognizer)
        self.cache_identity = cache_identity or (
            f"{recognizer_type.__module__}.{recognizer_type.__qualname__}"
        )

    def _cache_metadata(self, source_sha256: str, region) -> dict:
        detector_type = type(self.layout_detector)
        detector_config = (
            json.loads(json.dumps(asdict(self.layout_detector), sort_keys=True))
            if is_dataclass(self.layout_detector)
            else None
        )
        return {
            "cache_version": 1,
            "source_sha256": source_sha256,
            "pipeline_config": asdict(self.config),
            "layout_detector": (
                f"{detector_type.__module__}.{detector_type.__qualname__}"
            ),
            "layout_config": detector_config,
            "recognizer": self.cache_identity,
            "region": {
                "source_bbox": list(asdict(region.source_bbox).values()),
                "side": region.side,
                "role": region.layout_role,
            },
        }

    @staticmethod
    def _load_cached_artifact(cache_path: Path, metadata: dict):
        try:
            envelope = json.loads(cache_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(envelope, dict) or envelope.get("cache_metadata") != metadata:
            return None
        artifact = envelope.get("artifact")
        if not isinstance(artifact, dict):
            return None
        return RecognitionArtifact.from_json(artifact)

    @staticmethod
    def _write_cached_artifact(cache_path: Path, metadata: dict, artifact) -> None:
        temporary = cache_path.with_suffix(cache_path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(
                {"cache_metadata": metadata, "artifact": artifact.to_json()},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        os.replace(temporary, cache_path)

    def process_image(self, image_path: Path, work_dir: Path) -> list[RecognitionArtifact]:
        image_path = Path(image_path)
        work_dir = Path(work_dir)
        tiles_dir = work_dir / "tiles"
        crops_dir = work_dir / "crops"
        cache_dir = work_dir / "recognition-cache"
        for directory in (tiles_dir, crops_dir, cache_dir):
            directory.mkdir(parents=True, exist_ok=True)

        source_sha256 = hashlib.sha256(image_path.read_bytes()).hexdigest()
        tz = timezone(timedelta(hours=self.config.capture_timezone_hours))
        with Image.open(image_path) as image:
            image.load()
            source = SourceImage(
                path=str(image_path),
                width=image.width,
                height=image.height,
                captured_at=parse_capture_time(image_path.name, tz),
            )
            tiles = build_tiles(
                source,
                tile_height=self.config.tile_height,
                overlap=self.config.tile_overlap,
            )

            artifacts = []
            region_index = 0
            for tile_index, tile in enumerate(tiles):
                tile_path = tiles_dir / f"tile-{tile_index:04d}.jpg"
                tile_image = image.crop(
                    (
                        tile.source_bbox.x1,
                        tile.source_bbox.y1,
                        tile.source_bbox.x2,
                        tile.source_bbox.y2,
                    )
                )
                tile_image.save(tile_path, quality=self.config.jpeg_quality)

                for region in self.layout_detector.detect(tile_path, tile):
                    crop_path = crops_dir / f"region-{region_index:06d}.jpg"
                    cache_path = cache_dir / f"region-{region_index:06d}.json"
                    metadata = self._cache_metadata(source_sha256, region)
                    if cache_path.is_file():
                        cached = self._load_cached_artifact(cache_path, metadata)
                        if cached is not None:
                            artifacts.append(cached)
                            region_index += 1
                            continue

                    crop = tile_image.crop(
                        (
                            region.tile_bbox.x1,
                            region.tile_bbox.y1,
                            region.tile_bbox.x2,
                            region.tile_bbox.y2,
                        )
                    )
                    crop.save(crop_path, quality=self.config.jpeg_quality)
                    result = self.recognizer.recognize(crop_path)
                    artifact = RecognitionArtifact(
                        region_id=region.region_id,
                        tile_id=tile.tile_id,
                        source_path=source.path,
                        source_bbox=region.source_bbox,
                        captured_at=(
                            source.captured_at.isoformat() if source.captured_at else None
                        ),
                        message_time=None,
                        time_source="unknown",
                        time_confidence=None,
                        side=region.side,
                        layout_role=region.layout_role,
                        layout_detector=region.detector,
                        layout_confidence=region.confidence,
                        text=result.text,
                        recognizer=result.recognizer,
                        elapsed_ms=result.elapsed_ms,
                        completed=result.completed,
                        recognition_attempts=tuple(
                            {
                                "text": attempt.text,
                                "recognizer": attempt.recognizer,
                                "elapsed_ms": attempt.elapsed_ms,
                                "completed": attempt.completed,
                                "selected": attempt.selected,
                                "review_reasons": list(attempt.review_reasons),
                            }
                            for attempt in result.attempts
                        ),
                    )
                    self._write_cached_artifact(cache_path, metadata, artifact)
                    artifacts.append(artifact)
                    region_index += 1

        output_path = work_dir / "recognitions.jsonl"
        output_path.write_text(
            "".join(
                json.dumps(artifact.to_json(), ensure_ascii=False) + "\n"
                for artifact in artifacts
            ),
            encoding="utf-8",
        )
        return artifacts
