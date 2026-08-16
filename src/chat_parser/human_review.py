"""Append-only human review decisions and deterministic result application."""

from __future__ import annotations

import copy
import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

from chat_parser.content import CONTENT_TYPES, validate_role_content_type


ACTIONS = frozenset({"accept", "correct", "correct_bbox", "unknown", "crop_issue"})
LAYOUT_ROLES = frozenset({"primary", "quote", "media", "time", "system"})
_APPEND_LOCK = threading.Lock()


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def latest_decisions(path: Path) -> dict[str, dict]:
    latest: dict[str, dict] = {}
    for raw in _read_jsonl(Path(path)):
        decision = copy.deepcopy(raw)
        key = decision["region_key"]
        current = latest.get(key)
        if current is None or decision["decision_version"] > current["decision_version"]:
            if current is not None:
                for field in ("source_bbox", "manual_crop_path"):
                    if field not in decision and field in current:
                        decision[field] = copy.deepcopy(current[field])
            latest[key] = decision
    return latest


def validate_decision(decision: dict, *, validate_role_pair: bool = True) -> None:
    if not isinstance(decision.get("region_key"), str) or not decision["region_key"]:
        raise ValueError("region_key is required")
    action = decision.get("action")
    if action not in ACTIONS:
        raise ValueError(f"unsupported review action: {action}")
    if not isinstance(decision.get("reviewer"), str) or not decision["reviewer"].strip():
        raise ValueError("reviewer is required")
    content_type = decision.get("content_type")
    if content_type is not None and content_type not in CONTENT_TYPES:
        raise ValueError(f"unsupported content type: {content_type}")
    layout_role = decision.get("layout_role")
    if layout_role is not None and layout_role not in LAYOUT_ROLES:
        raise ValueError(f"unsupported layout role: {layout_role}")
    if action == "correct" and not any(
        field in decision for field in ("text", "content_type", "layout_role")
    ):
        raise ValueError("correct requires text, content_type, or layout_role")
    if "text" in decision and not isinstance(decision["text"], str):
        raise ValueError("text must be a string")
    if (
        validate_role_pair
        and decision.get("layout_role") is not None
        and decision.get("content_type") is not None
    ):
        validate_role_content_type(decision["layout_role"], decision["content_type"])
    source_bbox = decision.get("source_bbox")
    if source_bbox is not None and (
        not isinstance(source_bbox, list)
        or len(source_bbox) != 4
        or any(not isinstance(value, int) for value in source_bbox)
        or source_bbox[0] < 0
        or source_bbox[1] < 0
        or source_bbox[2] <= source_bbox[0]
        or source_bbox[3] <= source_bbox[1]
    ):
        raise ValueError("source_bbox must be [x1, y1, x2, y2] with positive area")


def append_decision(path: Path, decision: dict, *, run_id: str) -> dict:
    path = Path(path)
    validate_decision(decision)
    with _APPEND_LOCK:
        previous = latest_decisions(path).get(decision["region_key"])
        value = {
            **decision,
            "reviewer": decision["reviewer"].strip(),
            "run_id": run_id,
            "reviewed_at": datetime.now(timezone.utc).isoformat(),
            "decision_version": 1 if previous is None else previous["decision_version"] + 1,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(value, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
    return value


def apply_decision(row: dict, decision: dict) -> dict:
    if row.get("region_key") != decision.get("region_key"):
        raise ValueError("review decision does not match region")
    # Persisted decisions predate role/type constraints and remain replayable.
    validate_decision(decision, validate_role_pair="decision_version" not in decision)

    result = copy.deepcopy(row)
    action = decision["action"]
    quality = result.setdefault("quality", {})
    content = result.setdefault("content", {})

    if action in {"correct", "accept", "correct_bbox"}:
        if decision.get("source_bbox") is not None:
            source = result.setdefault("source", {})
            source.setdefault("auto_bbox", copy.deepcopy(source.get("bbox")))
            source["bbox"] = copy.deepcopy(decision["source_bbox"])
            if decision.get("manual_crop_path"):
                source["manual_crop_path"] = decision["manual_crop_path"]
        if "text" in decision:
            result["text"] = decision["text"]
        if decision.get("content_type") is not None:
            content["type"] = decision["content_type"]
            content["classification"] = {"source": "human_review", "confidence": 1.0}
            if decision["content_type"] == "document":
                content["document_text"] = result.get("text", "")
                result["text"] = ""
        if decision.get("layout_role") is not None:
            result.setdefault("layout", {})["role"] = decision["layout_role"]
        if (
            content.get("type") == "unknown"
            and result.get("text")
            and "content_type" not in decision
        ):
            content["type"] = "text"
            content["classification"] = {"source": "human_review", "confidence": 1.0}
        quality["needs_review"] = False
        quality["review_reasons"] = []
    elif action == "unknown":
        result["text"] = ""
        content["type"] = "unknown"
        content["classification"] = {"source": "human_review", "confidence": 1.0}
        quality["needs_review"] = False
        quality["review_reasons"] = []
    else:
        quality["needs_review"] = True
        quality["review_reasons"] = ["crop_issue"]

    result["human_review"] = {
        key: decision[key]
        for key in (
            "action",
            "reviewer",
            "reviewed_at",
            "decision_version",
            "run_id",
        )
        if key in decision
    }
    return result