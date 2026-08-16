import json
from pathlib import Path

from chat_parser.media import apply_media_annotations


def test_applies_image_annotation_and_preserves_ocr_text(tmp_path: Path):
    input_path = tmp_path / "cleaned.jsonl"
    annotations_path = tmp_path / "media.json"
    output_path = tmp_path / "annotated.jsonl"
    input_path.write_text(
        json.dumps(
            {
                "region_id": "region-1",
                "region_key": "region-1",
                "text": "prompt echo",
                "quality": {"needs_review": True},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    annotations_path.write_text(
        json.dumps(
            [
                {
                    "region_key": "region-1",
                    "content_type": "image",
                    "description": "白色卡通猫抱着蓝色圆球",
                    "emoji": None,
                    "confidence": 1.0,
                    "source": "visual_audit",
                }
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    count = apply_media_annotations(input_path, annotations_path, output_path)

    assert count == 1
    row = json.loads(output_path.read_text(encoding="utf-8"))
    assert row["text"] == "prompt echo"
    assert row["content"] == {
        "type": "image",
        "description": "白色卡通猫抱着蓝色圆球",
        "emoji": None,
        "document_text": None,
        "classification": {"source": "visual_audit", "confidence": 1.0},
    }
    assert row["quality"] == {
        "needs_review": False,
        "review_reasons": [],
        "ocr_review_reasons": [],
    }


def test_unannotated_row_is_explicit_text(tmp_path: Path):
    input_path = tmp_path / "cleaned.jsonl"
    annotations_path = tmp_path / "media.json"
    output_path = tmp_path / "annotated.jsonl"
    input_path.write_text(
        json.dumps({"region_id": "region-2", "text": "你好"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    annotations_path.write_text("[]", encoding="utf-8")

    apply_media_annotations(input_path, annotations_path, output_path)

    row = json.loads(output_path.read_text(encoding="utf-8"))
    assert row["content"]["type"] == "text"
    assert row["text"] == "你好"
