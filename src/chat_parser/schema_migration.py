import hashlib
import json
import shutil
from pathlib import Path


ROLE_MAP = {"text": "primary", "quote": "quote", "time": "time", "media": "media"}


def _stable_key(row: dict) -> str:
    bbox = row["source"]["bbox"]
    image_name = Path(row["source"]["path"]).name
    side = row["layout"]["side"]
    identity = f"{image_name}|{','.join(map(str, bbox))}|{side}"
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()[:20]


def migrate_row(row: dict) -> tuple[dict, str]:
    old_key = row["region_key"]
    old_layout = row["layout"]
    role = ROLE_MAP[old_layout["type_hint"]]
    result = dict(row)
    result["region_key"] = _stable_key(row)
    result["layout"] = {
        "side": old_layout["side"],
        "role": role,
        "detector": old_layout["detector"],
        "confidence": old_layout["confidence"],
    }
    return result, old_key


def _read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def migrate_batch_schema(source: Path, target: Path) -> dict[str, int]:
    source = Path(source)
    target = Path(target)
    if target.exists() and any(target.iterdir()):
        raise ValueError(f"target directory is not empty: {target}")
    target.mkdir(parents=True, exist_ok=True)

    key_map: dict[str, str] = {}
    row_count = 0
    for source_path in sorted((source / "images").glob("image-*/recognitions.jsonl")):
        migrated = []
        for row in _read_jsonl(source_path):
            result, old_key = migrate_row(row)
            new_key = result["region_key"]
            if old_key in key_map or new_key in key_map.values():
                raise ValueError(f"duplicate region key during migration: {old_key} -> {new_key}")
            key_map[old_key] = new_key
            migrated.append(result)
            row_count += 1
        relative = source_path.relative_to(source)
        _write_jsonl(target / relative, migrated)

    crop_count = 0
    crops_dir = source / "crops"
    if crops_dir.is_dir():
        for source_path in sorted(crops_dir.glob("*.jpg")):
            new_key = key_map[source_path.stem]
            destination = target / "crops" / f"{new_key}.jpg"
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_path, destination)
            crop_count += 1

    cache_count = 0
    for cache_name in ("recognition-cache", "recognition-cache-hybrid"):
        source_cache = source / cache_name
        if not source_cache.is_dir():
            continue
        for source_path in sorted(source_cache.glob("*.json")):
            old_row = json.loads(source_path.read_text(encoding="utf-8"))
            migrated, old_key = migrate_row(old_row)
            if old_key not in key_map:
                raise ValueError(f"orphan cache entry: {source_path}")
            destination = target / cache_name / f"{migrated['region_key']}.json"
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(
                json.dumps(migrated, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            cache_count += 1

    if len(key_map) != row_count:
        raise ValueError("region keys are not unique after migration")
    return {
        "rows": row_count,
        "keys": len(key_map),
        "crops": crop_count,
        "cache_files": cache_count,
    }
