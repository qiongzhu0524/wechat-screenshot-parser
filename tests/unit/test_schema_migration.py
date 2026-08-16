import json
from pathlib import Path

import pytest

from chat_parser.schema_migration import migrate_batch_schema, migrate_row


def _old_row() -> dict:
    return {
        "region_id": "chat.jpg:region-0000",
        "region_key": "old-key",
        "image_index": 1,
        "source": {"path": "/source/chat.jpg", "bbox": [10, 20, 30, 40]},
        "layout": {
            "side": "left",
            "type_hint": "text",
            "detector": "opencv",
            "confidence": None,
        },
        "ocr_status": "completed",
        "text": "你好",
        "recognition_attempts": [],
    }


def test_migrate_row_uses_role_and_role_independent_key():
    row, old_key = migrate_row(_old_row())

    assert old_key == "old-key"
    assert row["layout"] == {
        "side": "left",
        "role": "primary",
        "detector": "opencv",
        "confidence": None,
    }
    assert row["region_key"] != old_key
    assert "type_hint" not in row["layout"]


def test_migrate_batch_keeps_raw_evidence_and_renames_artifacts(tmp_path: Path):
    source = tmp_path / "old"
    target = tmp_path / "new"
    image_dir = source / "images" / "image-001"
    image_dir.mkdir(parents=True)
    row = _old_row()
    (image_dir / "recognitions.jsonl").write_text(json.dumps(row) + "\n")
    (source / "crops").mkdir()
    (source / "crops" / "old-key.jpg").write_bytes(b"crop")
    (source / "recognition-cache-hybrid").mkdir()
    (source / "recognition-cache-hybrid" / "old-key.json").write_text(json.dumps(row))

    summary = migrate_batch_schema(source, target)

    migrated = json.loads(
        (target / "images" / "image-001" / "recognitions.jsonl").read_text()
    )
    key = migrated["region_key"]
    assert migrated["text"] == "你好"
    assert migrated["recognition_attempts"] == []
    assert (target / "crops" / f"{key}.jpg").read_bytes() == b"crop"
    cache = json.loads((target / "recognition-cache-hybrid" / f"{key}.json").read_text())
    assert cache == migrated
    assert summary == {"rows": 1, "keys": 1, "crops": 1, "cache_files": 1}


def test_migrate_batch_refuses_nonempty_target(tmp_path: Path):
    source = tmp_path / "old"
    target = tmp_path / "new"
    source.mkdir()
    target.mkdir()
    (target / "keep.txt").write_text("user data")

    with pytest.raises(ValueError, match="target directory is not empty"):
        migrate_batch_schema(source, target)
