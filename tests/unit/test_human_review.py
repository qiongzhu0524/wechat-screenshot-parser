import json

import pytest

from chat_parser.human_review import (
    apply_decision,
    append_decision,
    latest_decisions,
)


def _row() -> dict:
    return {
        "region_key": "region-1",
        "text": "原识别",
        "text_raw": "immutable raw",
        "recognition_attempts": [{"text": "immutable attempt"}],
        "layout": {"side": "left", "role": "primary"},
        "content": {
            "type": "unknown",
            "description": None,
            "emoji": None,
            "document_text": None,
            "classification": {"source": "unclassified", "confidence": None},
        },
        "quality": {
            "needs_review": True,
            "review_reasons": ["empty_text"],
            "ocr_review_reasons": ["empty_text"],
        },
    }


def test_latest_decision_wins_without_rewriting_history(tmp_path):
    path = tmp_path / "review-decisions.jsonl"
    first = append_decision(
        path,
        {"region_key": "region-1", "action": "accept", "reviewer": "human"},
        run_id="run-v1",
    )
    second = append_decision(
        path,
        {
            "region_key": "region-1",
            "action": "correct",
            "text": "人工原文",
            "content_type": "text",
            "reviewer": "human",
        },
        run_id="run-v1",
    )

    history = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(history) == 2
    assert first["decision_version"] == 1
    assert second["decision_version"] == 2
    assert latest_decisions(path)["region-1"] == second


def test_latest_decision_inherits_manual_crop_from_earlier_version(tmp_path):
    path = tmp_path / "review-decisions.jsonl"
    append_decision(
        path,
        {
            "region_key": "region-1",
            "action": "correct_bbox",
            "reviewer": "human",
            "source_bbox": [12, 18, 42, 55],
            "manual_crop_path": "/tmp/manual.jpg",
            "content_type": "image",
            "layout_role": "media",
        },
        run_id="run-v1",
    )
    accepted = append_decision(
        path,
        {
            "region_key": "region-1",
            "action": "accept",
            "reviewer": "human",
            "content_type": "sticker",
            "layout_role": "media",
        },
        run_id="run-v1",
    )

    latest = latest_decisions(path)["region-1"]
    assert latest["decision_version"] == accepted["decision_version"]
    assert latest["action"] == "accept"
    assert latest["content_type"] == "sticker"
    assert latest["source_bbox"] == [12, 18, 42, 55]
    assert latest["manual_crop_path"] == "/tmp/manual.jpg"

    row = _row()
    row["source"] = {"path": "/tmp/source.jpg", "bbox": [10, 20, 30, 40]}
    reviewed = apply_decision(row, latest)
    assert reviewed["source"]["bbox"] == [12, 18, 42, 55]
    assert reviewed["source"]["auto_bbox"] == [10, 20, 30, 40]
    assert reviewed["source"]["manual_crop_path"] == "/tmp/manual.jpg"


def test_persisted_legacy_role_type_pair_remains_replayable():
    decision = {
        "region_key": "region-1",
        "action": "accept",
        "reviewer": "human",
        "content_type": "text",
        "layout_role": "media",
        "run_id": "legacy",
        "reviewed_at": "2026-01-01T00:00:00+00:00",
        "decision_version": 1,
    }

    reviewed = apply_decision(_row(), decision)

    assert reviewed["content"]["type"] == "text"
    assert reviewed["layout"]["role"] == "media"


def test_correct_decision_updates_only_derived_fields():
    original = _row()
    reviewed = apply_decision(
        original,
        {
            "region_key": "region-1",
            "action": "correct",
            "text": "人工原文",
            "content_type": "text",
            "layout_role": "primary",
            "reviewer": "human",
            "reviewed_at": "2026-08-15T00:00:00+00:00",
            "decision_version": 1,
        },
    )

    assert reviewed["text"] == "人工原文"
    assert reviewed["content"]["type"] == "text"
    assert reviewed["quality"]["needs_review"] is False
    assert reviewed["quality"]["review_reasons"] == []
    assert reviewed["text_raw"] == "immutable raw"
    assert reviewed["recognition_attempts"] == [{"text": "immutable attempt"}]
    assert reviewed["human_review"]["action"] == "correct"
    assert original == _row()


def test_crop_issue_stays_in_review_queue():
    reviewed = apply_decision(
        _row(),
        {
            "region_key": "region-1",
            "action": "crop_issue",
            "reviewer": "human",
            "reviewed_at": "2026-08-15T00:00:00+00:00",
            "decision_version": 1,
        },
    )

    assert reviewed["quality"]["needs_review"] is True
    assert reviewed["quality"]["review_reasons"] == ["crop_issue"]


def test_manual_crop_becomes_authoritative_and_preserves_auto_bbox():
    row = _row()
    row["source"] = {"path": "/tmp/source.jpg", "bbox": [10, 20, 30, 40]}

    reviewed = apply_decision(
        row,
        {
            "region_key": "region-1",
            "action": "correct_bbox",
            "reviewer": "human",
            "source_bbox": [12, 18, 42, 55],
            "manual_crop_path": "/tmp/manual-crops/region-1.jpg",
            "content_type": "image",
            "layout_role": "media",
            "text": "",
            "reviewed_at": "2026-08-15T00:00:00+00:00",
            "decision_version": 1,
        },
    )

    assert reviewed["source"]["bbox"] == [12, 18, 42, 55]
    assert reviewed["source"]["auto_bbox"] == [10, 20, 30, 40]
    assert reviewed["source"]["manual_crop_path"] == "/tmp/manual-crops/region-1.jpg"
    assert reviewed["content"]["type"] == "image"
    assert reviewed["layout"]["role"] == "media"
    assert reviewed["quality"]["needs_review"] is False


@pytest.mark.parametrize(
    "bbox",
    ([1, 2, 1, 4], [4, 2, 1, 8], [1, 2, 3], [1, 2, 3, "4"]),
)
def test_manual_crop_rejects_invalid_bbox(tmp_path, bbox):
    with pytest.raises(ValueError, match="source_bbox"):
        append_decision(
            tmp_path / "decisions.jsonl",
            {
                "region_key": "region-1",
                "action": "correct_bbox",
                "reviewer": "human",
                "source_bbox": bbox,
            },
            run_id="run-v1",
        )


def test_accept_classifies_visible_text_instead_of_leaving_unknown():
    reviewed = apply_decision(
        _row(),
        {
            "region_key": "region-1",
            "action": "accept",
            "reviewer": "human",
            "reviewed_at": "2026-08-15T00:00:00+00:00",
            "decision_version": 1,
        },
    )

    assert reviewed["text"] == "原识别"
    assert reviewed["content"]["type"] == "text"
    assert reviewed["content"]["classification"]["source"] == "human_review"


def test_accept_saves_current_content_type_and_layout_role():
    reviewed = apply_decision(
        _row(),
        {
            "region_key": "region-1",
            "action": "accept",
            "reviewer": "human",
            "text": "",
            "content_type": "sticker",
            "layout_role": "media",
            "reviewed_at": "2026-08-15T00:00:00+00:00",
            "decision_version": 1,
        },
    )

    assert reviewed["text"] == ""
    assert reviewed["content"]["type"] == "sticker"
    assert reviewed["layout"]["role"] == "media"
    assert reviewed["quality"]["needs_review"] is False


def test_unknown_decision_is_resolved_without_inventing_text():
    reviewed = apply_decision(
        _row(),
        {
            "region_key": "region-1",
            "action": "unknown",
            "reviewer": "human",
            "reviewed_at": "2026-08-15T00:00:00+00:00",
            "decision_version": 1,
        },
    )

    assert reviewed["text"] == ""
    assert reviewed["content"]["type"] == "unknown"
    assert reviewed["quality"]["needs_review"] is False


def test_document_correction_keeps_document_text_out_of_chat_text():
    reviewed = apply_decision(
        _row(),
        {
            "region_key": "region-1",
            "action": "correct",
            "text": "文档内文字",
            "content_type": "document",
            "reviewer": "human",
            "reviewed_at": "2026-08-15T00:00:00+00:00",
            "decision_version": 1,
        },
    )

    assert reviewed["text"] == ""
    assert reviewed["content"]["document_text"] == "文档内文字"
