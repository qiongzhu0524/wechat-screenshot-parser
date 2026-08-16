import json

from scripts.export_existing_transcript import export


def test_export_trusts_reviewed_role_and_manual_bbox_without_redetection(tmp_path):
    row = {
        "region_key": "manual-region",
        "image_index": 1,
        "source": {
            "path": str(tmp_path / "source-does-not-need-to-exist.png"),
            "bbox": [101, 202, 303, 404],
        },
        "layout": {"side": "left", "role": "quote"},
        "text": "人工确认内容",
        "content": {"type": "text"},
        "quality": {"needs_review": False},
    }

    summary = export([row], tmp_path / "output")

    assert summary["exported_entries"] == 1
    exported = json.loads(
        (tmp_path / "output/chat-transcript-preview.jsonl").read_text()
    )
    assert exported["role"] == "quote"
    assert exported["current_bbox"] == [101, 202, 303, 404]
