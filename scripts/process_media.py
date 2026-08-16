#!/usr/bin/env python3
"""Enrich reviewed media regions with stable assets and conservative visual metadata."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from chat_parser.media_pipeline import build_media_corpus
from chat_parser.recognition.glm_media import GlmMediaAnalyzer


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--model", default="glm-ocr:q8_0")
    args = parser.parse_args()

    analyzer = GlmMediaAnalyzer(endpoint=args.ollama_url, model=args.model)
    rows, manifest = build_media_corpus(load_jsonl(args.results), args.output_dir / "media", analyzer)
    results_path = args.output_dir / "media-enriched-results.jsonl"
    manifest_path = args.output_dir / "media" / "manifest.jsonl"
    write_atomic(
        results_path,
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
    )
    write_atomic(
        manifest_path,
        "".join(json.dumps(asset, ensure_ascii=False) + "\n" for asset in manifest),
    )
    print(
        json.dumps(
            {
                "rows": len(rows),
                "media_regions": sum(row.get("layout", {}).get("role") == "media" for row in rows),
                "unique_assets": len(manifest),
                "results": str(results_path),
                "manifest": str(manifest_path),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
