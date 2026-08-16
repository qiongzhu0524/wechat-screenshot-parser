#!/usr/bin/env python3
"""Build a self-contained browser viewer for a transcript preview JSONL."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Any


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def group_entries(entries: list[dict[str, Any]]) -> list[tuple[str, list[dict[str, Any]]]]:
    groups: list[tuple[str, list[dict[str, Any]]]] = []
    for entry in entries:
        source = Path(entry["source"]).name
        if not groups or groups[-1][0] != source:
            groups.append((source, []))
        groups[-1][1].append(entry)
    return groups


def render_entry(entry: dict[str, Any], index: int) -> str:
    side = entry["side"]
    role = entry["role"]
    content = html.escape(entry["content"])
    media = entry.get("media")
    if media:
        description = html.escape(media.get("description") or "媒体内容")
        asset_path = html.escape(media.get("asset_path") or "", quote=True)
        publish_analysis = media.get("description_status") == "accepted"
        visible_text = html.escape(media.get("visible_text") or "") if publish_analysis else ""
        content = (
            f'<a class="media-link" href="{asset_path}" target="_blank">'
            f'<img class="media-asset" src="{asset_path}" alt="{description}"></a>'
            f'<div class="media-description">{description}</div>'
            + (f'<div class="media-text">{visible_text}</div>' if visible_text else "")
        )
    flags = []
    if entry["stale_bbox"]:
        flags.append('<span class="flag stale">待重跑</span>')
    if entry["needs_review"]:
        flags.append('<span class="flag review">待复核</span>')
    flag_html = "".join(flags)
    searchable_text = entry["content"]
    if media:
        publish_analysis = media.get("description_status") == "accepted"
        searchable_text = " ".join(
            str(value)
            for value in (
                media.get("asset_id"),
                media.get("description"),
                media.get("visible_text") if publish_analysis else None,
            )
            if value
        )
    searchable = html.escape(searchable_text.lower(), quote=True)
    attrs = (
        f'data-search="{searchable}" data-stale="{str(entry["stale_bbox"]).lower()}" '
        f'data-review="{str(entry["needs_review"]).lower()}"'
    )
    if role == "time":
        return f'<div class="entry time" {attrs}><span>{content}</span></div>'
    if role == "quote":
        return (
            f'<div class="entry quote {side}" {attrs}>'
            f'<div class="quote-line">引用 · {content}{flag_html}</div></div>'
        )
    speaker = "我" if side == "right" else "对方" if side == "left" else "系统"
    return (
        f'<div class="entry message {side}" {attrs} id="entry-{index}">'
        f'<div class="speaker">{speaker}</div><div class="bubble">{content}{flag_html}</div></div>'
    )


def render(entries: list[dict[str, Any]], summary: dict[str, Any]) -> str:
    groups = group_entries(entries)
    sections = []
    entry_index = 0
    for image_index, (source, image_entries) in enumerate(groups, 1):
        rendered = []
        for entry in image_entries:
            rendered.append(render_entry(entry, entry_index))
            entry_index += 1
        sections.append(
            f'''<section class="shot" id="shot-{image_index}" data-shot="{image_index}">
  <header class="shot-header"><span>截图 {image_index:02d}</span><code>{html.escape(source)}</code></header>
  <div class="conversation">{''.join(rendered)}</div>
</section>'''
        )
    options = "".join(
        f'<option value="shot-{index}">截图 {index:02d}</option>'
        for index in range(1, len(groups) + 1)
    )
    stats = {
        "entries": len(entries),
        "shots": len(groups),
        "stale": sum(bool(entry["stale_bbox"]) for entry in entries),
        "review": sum(bool(entry["needs_review"]) for entry in entries),
        "dedup": summary.get("deduplicated_overlap_entries", 0),
    }
    return f'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>聊天记录预览</title>
<style>
:root {{ color-scheme: light; --bg:#f4f5f2; --paper:#fff; --ink:#20231f; --muted:#6c736d; --line:#d9ddd7; --mine:#95d86b; --other:#fff; --warn:#a44516; --review:#9b2c2c; }}
* {{ box-sizing:border-box; }}
html {{ scroll-behavior:smooth; }}
body {{ margin:0; background:var(--bg); color:var(--ink); font-family:"Noto Sans SC","Microsoft YaHei",Arial,sans-serif; font-size:15px; letter-spacing:0; }}
.toolbar {{ position:sticky; top:0; z-index:10; background:rgba(255,255,255,.97); border-bottom:1px solid var(--line); }}
.toolbar-inner {{ max-width:920px; margin:auto; padding:12px 18px; display:grid; grid-template-columns:auto minmax(180px,1fr) 128px auto; gap:10px; align-items:center; }}
h1 {{ margin:0 12px 0 0; font-size:18px; font-weight:700; white-space:nowrap; }}
input,select,button {{ height:40px; border:1px solid #c8cec7; border-radius:6px; background:#fff; color:var(--ink); font:inherit; }}
input {{ min-width:0; padding:0 12px; }} select {{ padding:0 8px; }}
.filters {{ display:flex; gap:4px; }}
button {{ width:40px; padding:0; cursor:pointer; font-weight:700; }} button.active {{ background:#29352b; color:#fff; border-color:#29352b; }}
.meta {{ max-width:920px; margin:auto; padding:7px 18px 9px; color:var(--muted); font-size:12px; display:flex; gap:18px; border-top:1px solid #edf0ec; }}
main {{ max-width:920px; margin:0 auto; background:var(--paper); min-height:100vh; }}
.shot {{ scroll-margin-top:112px; }}
.shot-header {{ position:sticky; top:96px; z-index:5; min-height:38px; padding:9px 20px; display:flex; justify-content:space-between; gap:16px; background:#eef0ec; border-block:1px solid var(--line); color:#555d56; font-size:12px; }}
.shot-header code {{ overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }}
.conversation {{ padding:20px 26px 28px; }}
.entry {{ margin:7px 0; }}
.message {{ display:flex; flex-direction:column; max-width:78%; }}
.message.left {{ align-items:flex-start; margin-right:auto; }} .message.right {{ align-items:flex-end; margin-left:auto; }}
.speaker {{ color:var(--muted); font-size:11px; margin:0 6px 3px; }}
.bubble {{ padding:9px 12px; border:1px solid #e1e4df; border-radius:6px; line-height:1.55; overflow-wrap:anywhere; white-space:pre-wrap; }}
.media-link {{ display:block; }} .media-asset {{ display:block; max-width:min(360px,100%); max-height:360px; object-fit:contain; }}
.media-description {{ margin-top:6px; font-size:12px; color:var(--muted); }} .media-text {{ margin-top:3px; font-size:12px; }}
.left .bubble {{ background:var(--other); }} .right .bubble {{ background:var(--mine); border-color:#82c35d; }}
.time {{ display:flex; align-items:center; gap:12px; color:#818781; font-size:12px; margin:18px 0; }}
.time::before,.time::after {{ content:""; height:1px; background:#e7e9e5; flex:1; }}
.quote {{ max-width:72%; margin-top:-4px; color:#6a716b; font-size:12px; }}
.quote.left {{ margin-right:auto; }} .quote.right {{ margin-left:auto; }}
.quote-line {{ padding:6px 10px; border-left:2px solid #aeb5ae; line-height:1.5; }}
.flag {{ display:inline-block; margin-left:7px; padding:1px 5px; border:1px solid currentColor; border-radius:3px; font-size:10px; vertical-align:1px; }}
.flag.stale {{ color:var(--warn); }} .flag.review {{ color:var(--review); }}
.hidden {{ display:none !important; }}
.empty {{ display:none; padding:80px 24px; text-align:center; color:var(--muted); }}
@media (max-width:720px) {{
  .toolbar-inner {{ grid-template-columns:1fr 88px auto; padding:10px 12px; }} h1 {{ grid-column:1/-1; font-size:16px; }}
  .meta {{ padding-inline:12px; overflow:auto; white-space:nowrap; }} .shot-header {{ top:142px; padding-inline:12px; }}
  .conversation {{ padding:16px 12px 24px; }} .message,.quote {{ max-width:88%; }}
}}
</style>
</head>
<body>
<header class="toolbar">
  <div class="toolbar-inner">
    <h1>聊天记录预览</h1>
    <input id="search" type="search" placeholder="搜索聊天内容" autocomplete="off">
    <select id="shot-select" aria-label="跳转截图"><option value="">跳转截图</option>{options}</select>
    <div class="filters" aria-label="状态筛选">
      <button type="button" id="all" class="active" title="显示全部">全</button>
      <button type="button" id="stale" title="只看待重跑">重</button>
      <button type="button" id="review" title="只看待复核">核</button>
    </div>
  </div>
  <div class="meta"><span>{stats['shots']} 张截图</span><span>{stats['entries']} 条区域</span><span>{stats['stale']} 条待重跑</span><span>{stats['review']} 条待复核</span><span>已去重 {stats['dedup']} 条</span><span id="visible-count"></span></div>
</header>
<main id="content">{''.join(sections)}<div class="empty" id="empty">没有匹配内容</div></main>
<script>
const entries=[...document.querySelectorAll('.entry')];
const shots=[...document.querySelectorAll('.shot')];
const search=document.querySelector('#search');
const visibleCount=document.querySelector('#visible-count');
let mode='all';
function applyFilters(){{
  const query=search.value.trim().toLowerCase(); let visible=0;
  for(const entry of entries){{
    const modeMatch=mode==='all'||entry.dataset[mode]==='true';
    const searchMatch=!query||entry.dataset.search.includes(query);
    const show=modeMatch&&searchMatch; entry.classList.toggle('hidden',!show); if(show) visible++;
  }}
  for(const shot of shots) shot.classList.toggle('hidden',!shot.querySelector('.entry:not(.hidden)'));
  document.querySelector('#empty').style.display=visible?'none':'block';
  visibleCount.textContent=visible===entries.length?'':`当前 ${{visible}} 条`;
}}
search.addEventListener('input',applyFilters);
document.querySelector('#shot-select').addEventListener('change',event=>{{
  if(event.target.value) document.getElementById(event.target.value).scrollIntoView();
}});
for(const button of document.querySelectorAll('.filters button')) button.addEventListener('click',()=>{{
  mode=button.id; for(const item of document.querySelectorAll('.filters button')) item.classList.toggle('active',item===button); applyFilters();
}});
applyFilters();
</script>
</body>
</html>'''


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jsonl", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    entries = load_jsonl(args.jsonl)
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    args.output.write_text(render(entries, summary), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "entries": len(entries)}, ensure_ascii=False))


if __name__ == "__main__":
    main()