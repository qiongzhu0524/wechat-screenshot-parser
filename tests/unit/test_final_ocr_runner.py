import importlib.util
from pathlib import Path
from types import SimpleNamespace

from PIL import Image


def _load_runner():
    path = Path(__file__).parents[2] / "scripts" / "run_batch.py"
    spec = importlib.util.spec_from_file_location("run_final_ocr", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_region_key_does_not_change_with_layout_role():
    runner = _load_runner()
    image = Path("chat.jpg")
    bbox = SimpleNamespace(x1=10, y1=20, x2=30, y2=40)
    primary = SimpleNamespace(source_bbox=bbox, side="left", layout_role="primary")
    media = SimpleNamespace(source_bbox=bbox, side="left", layout_role="media")

    assert runner.stable_region_key(image, primary) == runner.stable_region_key(image, media)


def test_cache_metadata_binds_source_content_and_recognizer_config(tmp_path):
    runner = _load_runner()
    image = tmp_path / "chat.png"
    Image.new("RGB", (20, 20), "white").save(image)
    detector = runner.OpenCvWeChatDetector()
    region = SimpleNamespace(
        source_bbox=SimpleNamespace(x1=1, y1=2, x2=10, y2=12),
        side="left",
        layout_role="primary",
        detector="opencv-wechat",
        confidence=0.9,
    )
    first = runner.cache_metadata(image, "config-a", detector, region)

    Image.new("RGB", (20, 20), "black").save(image)
    changed_image = runner.cache_metadata(image, "config-a", detector, region)
    changed_config = runner.cache_metadata(image, "config-b", detector, region)
    changed_role = runner.cache_metadata(
        image,
        "config-a",
        detector,
        SimpleNamespace(**{**vars(region), "layout_role": "quote"}),
    )

    assert first != changed_image
    assert changed_image != changed_config
    assert changed_image != changed_role


def test_cached_ocr_requires_matching_metadata_and_contains_no_layout():
    runner = _load_runner()
    ocr = {"text": "cached", "ocr_status": "completed"}
    metadata = {"source_sha256": "a", "recognizer": "x"}
    envelope = {"cache_metadata": metadata, "ocr": ocr}

    assert runner.cached_ocr(envelope, metadata) == ocr
    assert runner.cached_ocr(envelope, {**metadata, "source_sha256": "b"}) is None
    assert runner.cached_ocr(ocr, metadata) is None

    current_layout = {"layout": {"role": "quote"}, "region_key": "stable"}
    assert {**current_layout, **runner.cached_ocr(envelope, metadata)} == {
        "layout": {"role": "quote"},
        "region_key": "stable",
        **ocr,
    }
