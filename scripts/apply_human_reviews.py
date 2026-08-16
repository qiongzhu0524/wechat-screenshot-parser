#!/usr/bin/env python3
"""Build a review queue or apply append-only decisions to OCR results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from chat_parser.cleaning import review_view
from chat_parser.human_review import apply_decision, latest_decisions


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    temporary.replace(path)


def build_queue(results_path: Path, queue_path: Path) -> dict:
    rows = read_jsonl(results_path)
    queue = [
        review_view(row)
        for row in rows
        if row.get("quality", {}).get("needs_review", False)
    ]
    write_jsonl(queue_path, queue)
    return {"results": len(rows), "queued": len(queue), "queue": str(queue_path)}


def apply_reviews(
    results_path: Path,
    decisions_path: Path,
    output_path: Path,
    remaining_path: Path,
) -> dict:
    rows = read_jsonl(results_path)
    by_key = {row["region_key"]: row for row in rows}
    if len(by_key) != len(rows):
        raise ValueError("duplicate region_key in results")

    decisions = latest_decisions(decisions_path)
    unknown = sorted(set(decisions) - set(by_key))
    if unknown:
        raise ValueError(f"review decisions do not match this run: {unknown[:5]}")

    reviewed = [
        apply_decision(row, decisions[row["region_key"]])
        if row["region_key"] in decisions
        else row
        for row in rows
    ]
    remaining = [
        review_view(row)
        for row in reviewed
        if row.get("quality", {}).get("needs_review", False)
    ]
    write_jsonl(output_path, reviewed)
    write_jsonl(remaining_path, remaining)
    return {
        "results": len(rows),
        "decisions": len(decisions),
        "remaining": len(remaining),
        "output": str(output_path),
        "remaining_queue": str(remaining_path),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("build-queue", "apply"))
    parser.add_argument("--batch-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    batch_dir = args.batch_dir
    if args.mode == "build-queue":
        summary = build_queue(batch_dir / "results.jsonl", batch_dir / "review-queue.jsonl")
    else:
        summary = apply_reviews(
            batch_dir / "results.jsonl",
            batch_dir / "review-decisions.jsonl",
            batch_dir / "reviewed-results.jsonl",
            batch_dir / "reviewed-needs-review.jsonl",
        )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())