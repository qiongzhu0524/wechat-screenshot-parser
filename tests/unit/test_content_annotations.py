import json
from pathlib import Path

import pytest

from chat_parser.content_annotations import build_annotations


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def _annotation(key: str, content_type: str = "emoji") -> dict:
    return {
        "region_key": key,
        "content_type": content_type,
        "description": "表情",
        "emoji": None,
        "confidence": 0.9,
        "source": "visual_audit",
        "review_reasons": [],
    }


def _row(key: str, role_field: str, role: str) -> dict:
    return {
        "region_key": key,
        "source": {"path": "/source/chat.jpg", "bbox": [1, 2, 3, 4]},
        "layout": {"side": "left", role_field: role},
    }


def test_build_annotations_applies_override_and_maps_to_new_key(tmp_path: Path):
    audit = tmp_path / "audit.jsonl"
    override = tmp_path / "override.jsonl"
    old_results = tmp_path / "old.jsonl"
    new_results = tmp_path / "new.jsonl"
    output = tmp_path / "output.jsonl"
    _write_jsonl(audit, [_annotation("old")])
    changed = _annotation("old", "sticker")
    changed["source"] = "visual_audit_review"
    changed["review_reasons"] = ["crop_issue"]
    _write_jsonl(override, [changed])
    _write_jsonl(old_results, [_row("old", "type_hint", "text")])
    _write_jsonl(new_results, [_row("new", "role", "primary")])

    summary = build_annotations([audit], override, old_results, new_results, output)

    result = json.loads(output.read_text())
    assert result["region_key"] == "new"
    assert result["content_type"] == "sticker"
    assert result["source"] == "visual_audit_review"
    assert result["review_reasons"] == ["crop_issue"]
    assert summary == {"annotations": 1, "overrides": 1}


def test_build_annotations_rejects_unknown_override(tmp_path: Path):
    audit = tmp_path / "audit.jsonl"
    override = tmp_path / "override.jsonl"
    old_results = tmp_path / "old.jsonl"
    new_results = tmp_path / "new.jsonl"
    output = tmp_path / "output.jsonl"
    _write_jsonl(audit, [_annotation("old")])
    _write_jsonl(override, [_annotation("missing")])
    _write_jsonl(old_results, [_row("old", "type_hint", "text")])
    _write_jsonl(new_results, [_row("new", "role", "primary")])

    with pytest.raises(ValueError, match="override has no base annotation"):
        build_annotations([audit], override, old_results, new_results, output)

    assert not output.exists()
