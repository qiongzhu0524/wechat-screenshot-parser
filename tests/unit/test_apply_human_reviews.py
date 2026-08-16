import json

import pytest

from scripts.apply_human_reviews import apply_reviews, build_queue


def _write(path, rows):
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def _row(key, needs_review=True):
    return {
        "region_id": key,
        "region_key": key,
        "image_index": 1,
        "source": {"path": "/images/chat.jpg", "bbox": [1, 2, 3, 4]},
        "layout": {"side": "left", "role": "primary"},
        "content": {"type": "unknown"},
        "text": "候选",
        "text_raw": "raw",
        "recognition_attempts": [],
        "quality": {"needs_review": needs_review, "review_reasons": ["empty_text"]},
    }


def test_build_queue_exposes_review_view_only(tmp_path):
    results = tmp_path / "results.jsonl"
    queue = tmp_path / "review-queue.jsonl"
    _write(results, [_row("a"), _row("b", False)])

    summary = build_queue(results, queue)
    item = json.loads(queue.read_text())

    assert summary["queued"] == 1
    assert item["region_key"] == "a"
    assert "text_raw" not in item
    assert "recognition_attempts" not in item


def test_apply_reviews_outputs_derived_results_and_remaining_queue(tmp_path):
    results = tmp_path / "results.jsonl"
    decisions = tmp_path / "review-decisions.jsonl"
    output = tmp_path / "reviewed-results.jsonl"
    remaining = tmp_path / "remaining.jsonl"
    _write(results, [_row("a"), _row("b")])
    _write(
        decisions,
        [
            {
                "region_key": "a",
                "action": "accept",
                "reviewer": "human",
                "run_id": "v3",
                "reviewed_at": "now",
                "decision_version": 1,
            },
            {
                "region_key": "b",
                "action": "crop_issue",
                "reviewer": "human",
                "run_id": "v3",
                "reviewed_at": "now",
                "decision_version": 1,
            },
        ],
    )

    summary = apply_reviews(results, decisions, output, remaining)

    assert summary["decisions"] == 2
    assert summary["remaining"] == 1
    assert json.loads(remaining.read_text())["region_key"] == "b"


def test_apply_reviews_rejects_decision_from_another_layout_run(tmp_path):
    results = tmp_path / "results.jsonl"
    decisions = tmp_path / "review-decisions.jsonl"
    _write(results, [_row("current")])
    _write(
        decisions,
        [
            {
                "region_key": "old-key",
                "action": "accept",
                "reviewer": "human",
                "run_id": "old",
                "reviewed_at": "now",
                "decision_version": 1,
            }
        ],
    )

    with pytest.raises(ValueError, match="do not match this run"):
        apply_reviews(results, decisions, tmp_path / "out", tmp_path / "remaining")