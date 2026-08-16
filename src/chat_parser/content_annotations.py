import json
import os
from pathlib import Path

from chat_parser.content import validate_content_annotation


def _read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _identity(row: dict) -> tuple:
    source = row["source"]
    return (
        Path(source["path"]).name,
        tuple(source["bbox"]),
        row["layout"]["side"],
    )


def _unique_by_key(rows: list[dict], label: str) -> dict[str, dict]:
    result = {}
    for row in rows:
        key = row["region_key"]
        if key in result:
            raise ValueError(f"duplicate {label} key: {key}")
        result[key] = row
    return result


def build_annotations(
    audit_paths: list[Path],
    override_path: Path,
    old_results_path: Path,
    new_results_path: Path,
    output_path: Path,
) -> dict[str, int]:
    audit_rows = [row for path in audit_paths for row in _read_jsonl(path)]
    annotations = _unique_by_key(audit_rows, "annotation")
    overrides = _unique_by_key(_read_jsonl(override_path), "override")
    missing_overrides = set(overrides) - set(annotations)
    if missing_overrides:
        raise ValueError(
            f"override has no base annotation: {sorted(missing_overrides)}"
        )
    annotations.update(overrides)

    old_rows = _unique_by_key(_read_jsonl(old_results_path), "old result")
    new_by_identity = {}
    for row in _read_jsonl(new_results_path):
        identity = _identity(row)
        if identity in new_by_identity:
            raise ValueError(f"duplicate new result identity: {identity}")
        new_by_identity[identity] = row["region_key"]

    output = []
    for old_key, annotation in annotations.items():
        old_row = old_rows.get(old_key)
        if old_row is None:
            raise ValueError(f"annotation has no old result: {old_key}")
        identity = _identity(old_row)
        new_key = new_by_identity.get(identity)
        if new_key is None:
            raise ValueError(f"old result has no new identity match: {old_key}")
        migrated = {**annotation, "region_key": new_key}
        validate_content_annotation(migrated)
        output.append(migrated)

    if len({row["region_key"] for row in output}) != len(output):
        raise ValueError("annotations do not map one-to-one to new region keys")

    output.sort(key=lambda row: row["region_key"])
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in output),
        encoding="utf-8",
    )
    os.replace(temporary, output_path)
    return {"annotations": len(output), "overrides": len(overrides)}
