import json
from pathlib import Path

from chat_parser.content import apply_content_annotation, derive_content


def apply_media_annotations(
    input_path: Path,
    annotations_path: Path,
    output_path: Path,
) -> int:
    annotations = json.loads(Path(annotations_path).read_text(encoding="utf-8"))
    by_region: dict[str, dict] = {}
    for annotation in annotations:
        region_key = annotation["region_key"]
        if region_key in by_region:
            raise ValueError(f"duplicate content annotation: {region_key}")
        by_region[region_key] = annotation

    rows = [
        json.loads(line)
        for line in Path(input_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    output = []
    for row in rows:
        annotation = by_region.get(row.get("region_key"))
        output.append(
            apply_content_annotation(row, annotation)
            if annotation is not None
            else derive_content(row)
        )

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in output),
        encoding="utf-8",
    )
    return len(output)
