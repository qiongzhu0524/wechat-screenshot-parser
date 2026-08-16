import json
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from chat_parser.domain.models import BBox, Region, SourceImage, Tile
from chat_parser.layout.base import LayoutDetector
from chat_parser.pipeline import PipelineConfig, ScreenshotPipeline
from chat_parser.recognition.base import RecognitionResult


@dataclass
class FakeLayoutDetector:
    def detect(self, tile_path: Path, tile: Tile) -> list[Region]:
        return [
            Region(
                region_id=f"{tile.tile_id}:region-0000",
                tile_id=tile.tile_id,
                tile_bbox=BBox(10, 10, tile.source_bbox.width - 10, tile.source_bbox.height - 10),
                source_bbox=tile.to_source_bbox(
                    BBox(10, 10, tile.source_bbox.width - 10, tile.source_bbox.height - 10)
                ),
                side="unknown",
                layout_role="unknown",
                detector="fake-layout",
                confidence=None,
            )
        ]


@dataclass
class FakeRecognizer:
    calls: int = 0

    def recognize(self, image_path: Path) -> RecognitionResult:
        self.calls += 1
        return RecognitionResult(
            text=f"recognized:{image_path.stem}",
            recognizer="fake",
            elapsed_ms=1,
            completed=True,
            raw_frames=(),
        )


def test_pipeline_writes_tiles_and_reuses_recognition_artifacts(tmp_path):
    source = tmp_path / "Screenshot_2026-08-04-14-59-13-384_chat.jpg"
    Image.new("RGB", (100, 250), "white").save(source)
    work_dir = tmp_path / "work"
    recognizer = FakeRecognizer()
    pipeline = ScreenshotPipeline(
        recognizer,
        PipelineConfig(tile_height=120, tile_overlap=20),
        layout_detector=FakeLayoutDetector(),
    )

    first = pipeline.process_image(source, work_dir)
    second = pipeline.process_image(source, work_dir)

    assert recognizer.calls == 3
    assert len(first) == len(second) == 3
    assert [item.source_bbox.y1 for item in first] == [10, 110, 210]
    assert [item.source_bbox.y2 for item in first] == [110, 210, 240]
    assert all(item.text.startswith("recognized:") for item in first)

    rows = [json.loads(line) for line in (work_dir / "recognitions.jsonl").read_text().splitlines()]
    assert len(rows) == 3
    assert rows[0]["source"]["captured_at"] == "2026-08-04T14:59:13.384000+08:00"
    assert rows[0]["message_time"] is None
    assert rows[0]["time_source"] == "unknown"
    assert rows[0]["time_confidence"] is None
    assert rows[0]["source"]["bbox"] == [10, 10, 90, 110]
    assert rows[0]["layout"] == {
        "side": "unknown",
        "role": "unknown",
        "detector": "fake-layout",
        "confidence": None,
    }
    assert "type_hint" not in rows[0]["layout"]
    assert rows[0]["recognition_attempts"] == []
    assert (work_dir / "tiles" / "tile-0000.jpg").is_file()
    assert (work_dir / "crops" / "region-000000.jpg").is_file()


def test_pipeline_invalidates_cache_when_source_content_changes(tmp_path):
    source = tmp_path / "chat.jpg"
    Image.new("RGB", (100, 100), "white").save(source)
    recognizer = FakeRecognizer()
    pipeline = ScreenshotPipeline(
        recognizer,
        layout_detector=FakeLayoutDetector(),
        cache_identity="fake-v1",
    )

    pipeline.process_image(source, tmp_path / "work")
    Image.new("RGB", (100, 100), "black").save(source)
    pipeline.process_image(source, tmp_path / "work")

    assert recognizer.calls == 2


def test_pipeline_invalidates_cache_when_recognizer_identity_changes(tmp_path):
    source = tmp_path / "chat.jpg"
    Image.new("RGB", (100, 100), "white").save(source)
    work_dir = tmp_path / "work"
    first = FakeRecognizer()
    second = FakeRecognizer()

    ScreenshotPipeline(
        first,
        layout_detector=FakeLayoutDetector(),
        cache_identity="fake-v1",
    ).process_image(source, work_dir)
    ScreenshotPipeline(
        second,
        layout_detector=FakeLayoutDetector(),
        cache_identity="fake-v2",
    ).process_image(source, work_dir)

    assert first.calls == 1
    assert second.calls == 1
