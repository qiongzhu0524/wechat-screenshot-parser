from io import BytesIO

import pytest
from PIL import Image

from scripts.review_server import (
    CONTENT_LABELS,
    LAYOUT_LABELS,
    PAGE,
    context_bounds,
    public_item,
    render_image,
    save_manual_crop,
    validate_bbox_in_image,
)


def test_public_item_does_not_expose_internal_ocr_evidence(tmp_path):
    source = tmp_path / "chat.jpg"
    Image.new("RGB", (100, 100), "white").save(source)
    item = {
        "region_key": "key",
        "image_index": 2,
        "source": {"path": str(source), "bbox": [1, 2, 3, 4]},
        "layout": {"side": "right", "role": "primary"},
        "content": {"type": "text"},
        "text": "原文",
        "candidate_text": "候选",
        "candidate_confidence": 0.7,
        "review_reasons": ["empty_text"],
        "text_raw": "secret raw",
        "recognition_attempts": [{"prompt": "secret"}],
    }

    result = public_item(item, None)

    assert result["source_name"] == "chat.jpg"
    assert "text_raw" not in result
    assert "recognition_attempts" not in result
    assert "source" not in result


def test_chinese_labels_keep_stable_english_values():
    assert CONTENT_LABELS["image"] == "图片"
    assert CONTENT_LABELS["emoji"] == "标准 Emoji"
    assert LAYOUT_LABELS["media"] == "媒体区域"
    assert '<option value="image">图片</option>' in PAGE
    assert '<option value="media">媒体区域</option>' in PAGE
    assert CONTENT_LABELS["share_card"] == "分享卡片"
    assert "contentTypesByRole" in PAGE
    assert "rebuildContentOptions" in PAGE


def test_crop_canvas_does_not_inherit_image_margin():
    assert ".canvas-wrap canvas{position:absolute;inset:0;margin:0;" in PAGE

def test_context_bounds_and_public_item_support_absolute_manual_crop(tmp_path):
    source = tmp_path / "chat.jpg"
    Image.new("RGB", (1000, 2000), "white").save(source)
    item = {
        "region_key": "key",
        "image_index": 2,
        "source": {"path": str(source), "bbox": [400, 900, 600, 1100]},
        "layout": {"side": "right", "role": "primary"},
        "content": {"type": "unknown"},
    }

    assert context_bounds(item, (1000, 2000)) == [160, 540, 840, 1460]
    result = public_item(item, None)
    assert result["source_bbox"] == [400, 900, 600, 1100]
    assert result["context_bounds"] == [160, 540, 840, 1460]


def test_manual_crop_is_validated_and_written(tmp_path):
    source = tmp_path / "chat.jpg"
    Image.new("RGB", (100, 80), "white").save(source)

    validate_bbox_in_image([10, 20, 70, 60], (100, 80))
    output = save_manual_crop(source, [10, 20, 70, 60], tmp_path / "crops", "key")

    with Image.open(output) as crop:
        assert crop.size == (60, 40)

    with pytest.raises(ValueError, match="positive area"):
        save_manual_crop(source, [10, 20, 10, 60], tmp_path / "bad", "key")
    assert not (tmp_path / "bad").exists()


def test_render_crop_prefers_saved_manual_crop(tmp_path):
    source = tmp_path / "chat.jpg"
    manual = tmp_path / "manual.jpg"
    Image.new("RGB", (100, 80), "white").save(source)
    Image.new("RGB", (30, 20), "black").save(manual)
    item = {"source": {"path": str(source), "bbox": [10, 10, 70, 60]}}

    body = render_image(
        item,
        context=False,
        decision={"manual_crop_path": str(manual), "source_bbox": [20, 20, 50, 40]},
    )

    with Image.open(BytesIO(body)) as crop:
        assert crop.size == (30, 20)
