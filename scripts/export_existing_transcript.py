#!/usr/bin/env python3
"""Render the current OCR corpus as a conservative readable transcript."""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from chat_parser.media_pipeline import media_markdown


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


_EXPLANATION_PATTERN = re.compile(
    r"\s+(?:Okay,?\s+I(?:'m| am) ready to|I(?:'ll| will)|Let me)\s+transcribe\b",
    re.IGNORECASE,
)


def sanitize_ocr_explanation(value: str) -> tuple[str, bool]:
    marker = _EXPLANATION_PATTERN.search(value)
    if marker is None:
        return value, False
    prefix = value[: marker.start()].strip()
    return (prefix or "[文字待复核]"), True


def display_content(row: dict[str, Any]) -> tuple[str, bool]:
    if (row.get("content") or {}).get("media"):
        return media_markdown(row), False
    text = normalize_text(row.get("text") or "")
    if text:
        return sanitize_ocr_explanation(text)
    content = row.get("content") or {}
    content_type = content.get("type") or "unknown"
    emoji = content.get("emoji")
    description = content.get("description")
    document_text = content.get("document_text")
    if emoji:
        return emoji, False
    if content_type == "document" and document_text:
        return f"[文档：{document_text}]", False
    labels = {
        "image": "图片",
        "sticker": "贴图",
        "emoji": "表情",
        "document": "文档",
        "empty": "空白内容",
        "unknown": "内容待确认",
    }
    label = labels.get(content_type, content_type)
    return f"[{label}{'：' + description if description else ''}]", False


def signature(entry: dict[str, Any]) -> tuple[str, str, str]:
    normalized = re.sub(r"\s+", " ", entry["content"]).strip()
    return entry["side"], entry["role"], normalized


def overlap_size(previous: list[dict[str, Any]], current: list[dict[str, Any]]) -> int:
    max_size = min(len(previous), len(current), 500)
    for size in range(max_size, 2, -1):
        if [signature(entry) for entry in previous[-size:]] == [
            signature(entry) for entry in current[:size]
        ]:
            return size
    return 0


def render_line(entry: dict[str, Any], *, media_prefix: str = "") -> str:
    role = entry["role"]
    content = entry["content"]
    if media_prefix and entry.get("media"):
        content = content.replace("](media/", f"]({media_prefix}media/")
    stale = " ⚠ 待按新分区重跑" if entry["stale_bbox"] else ""
    review = " ⚠ 待复核" if entry["needs_review"] else ""
    if role == "time":
        return f"\n### {content}\n"
    if role == "quote":
        return f"> 引用：{content}{stale}{review}"
    speaker = {"left": "对方", "right": "我"}.get(entry["side"], "系统")
    return f"**{speaker}：** {content}{stale}{review}"


def export(rows: list[dict[str, Any]], output_dir: Path) -> dict[str, Any]:
    grouped: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)

    for row in rows:
        source = row["source"]["path"]
        bbox = row["source"]["bbox"]
        content, explanation_residue = display_content(row)
        grouped[(row["image_index"], source)].append(
            {
                "region_key": row["region_key"],
                "source": source,
                "old_bbox": bbox,
                "current_bbox": bbox,
                "side": row["layout"]["side"],
                "role": row["layout"]["role"],
                "content": content,
                "content_type": (row.get("content") or {}).get("type"),
                "media": (row.get("content") or {}).get("media"),
                "stale_bbox": False,
                "needs_review": explanation_residue
                or bool((row.get("quality") or {}).get("needs_review")),
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    all_entries: list[dict[str, Any]] = []
    markdown = [
        "# 聊天记录预览",
        "",
        "> 本文件由人工审核后的结构化结果导出；审核后的布局角色和裁切框是权威值。",
        "",
    ]
    pages_dir = output_dir / "by-screenshot"
    pages_dir.mkdir(exist_ok=True)
    duplicate_count = 0
    for (image_index, source), image_rows in sorted(grouped.items()):
        image_rows.sort(key=lambda entry: (entry["current_bbox"][1], entry["current_bbox"][0]))
        duplicate_prefix = overlap_size(all_entries, image_rows)
        duplicate_count += duplicate_prefix
        kept = image_rows[duplicate_prefix:]
        markdown.extend(
            [
                "",
                f"## 截图 {image_index:02d} · {Path(source).name}",
                "",
            ]
        )
        page = [
            f"# 截图 {image_index:02d}",
            "",
            f"源文件：`{Path(source).name}`",
            "",
        ]
        if duplicate_prefix:
            note = f"> 已保守去除与上一段连续重叠的 {duplicate_prefix} 个区域。"
            markdown.append(note)
            markdown.append("")
            page.extend([note, ""])
        rendered = [render_line(entry) for entry in kept]
        page_rendered = [render_line(entry, media_prefix="../") for entry in kept]
        markdown.extend(rendered)
        markdown.append("")
        page.extend(page_rendered)
        page.append("")
        (pages_dir / f"{image_index:02d}.md").write_text(
            "\n".join(page), encoding="utf-8"
        )
        all_entries.extend(kept)

    transcript_path = output_dir / "chat-transcript-preview.md"
    transcript_path.write_text("\n".join(markdown), encoding="utf-8")
    jsonl_path = output_dir / "chat-transcript-preview.jsonl"
    jsonl_path.write_text(
        "".join(json.dumps(entry, ensure_ascii=False) + "\n" for entry in all_entries),
        encoding="utf-8",
    )
    summary = {
        "source_rows": len(rows),
        "exported_entries": len(all_entries),
        "deduplicated_overlap_entries": duplicate_count,
        "excluded_old_regions": {},
        "new_regions_without_reusable_ocr": {},
        "stale_bbox_entries": sum(entry["stale_bbox"] for entry in all_entries),
        "review_entries": sum(entry["needs_review"] for entry in all_entries),
        "transcript": str(transcript_path),
        "jsonl": str(jsonl_path),
        "pages_dir": str(pages_dir),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(export(load_jsonl(args.results), args.output_dir), ensure_ascii=False))


if __name__ == "__main__":
    main()