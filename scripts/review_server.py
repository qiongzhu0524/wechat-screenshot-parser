#!/usr/bin/env python3
"""Local-only browser UI for the append-only human review queue."""

from __future__ import annotations

import argparse
import io
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from PIL import Image, ImageDraw

from chat_parser.content import CONTENT_TYPES_BY_ROLE
from chat_parser.human_review import append_decision, latest_decisions, validate_decision


CONTENT_LABELS = {
    "text": "文字",
    "mixed": "文字与其他内容混合",
    "emoji": "标准 Emoji",
    "sticker": "微信表情包 / 贴纸",
    "image": "图片",
    "document": "文件 / 文档",
    "share_card": "分享卡片",
    "document_card": "文件卡片",
    "video": "视频",
    "empty": "无有效内容",
    "unknown": "无法判断",
}
LAYOUT_LABELS = {
    "primary": "消息主体",
    "quote": "引用内容",
    "media": "媒体区域",
    "time": "时间分隔",
    "system": "系统提示",
}


def _options(labels: dict[str, str]) -> str:
    return "".join(f'<option value="{value}">{label}</option>' for value, label in labels.items())


PAGE = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>聊天记录人工复核</title><style>
:root{color-scheme:light;--bg:#f2f3f5;--line:#d9dde3;--ink:#1f2329;--muted:#646a73;--accent:#1769aa;--danger:#b42318}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 system-ui,sans-serif;letter-spacing:0}
header{position:sticky;top:0;z-index:2;display:flex;gap:16px;align-items:center;padding:12px 20px;background:#fff;border-bottom:1px solid var(--line)}
h1{font-size:18px;margin:0}#progress{color:var(--muted);margin-left:auto}main{max-width:1180px;margin:auto;padding:20px}
.viewer{display:grid;grid-template-columns:minmax(0,1.35fr) minmax(300px,.65fr);gap:20px}.visual,.form{background:#fff;border:1px solid var(--line);border-radius:6px;padding:16px}
img,canvas{display:block;max-width:100%;margin:8px auto 0;background:#eee}.canvas-wrap{position:relative;width:fit-content;max-width:100%;margin:auto}.canvas-wrap img{margin-top:8px}.canvas-wrap canvas{position:absolute;inset:0;margin:0;width:100%;height:100%;cursor:crosshair;background:transparent}.crop-label{display:block;margin-top:18px}.crop{max-height:220px}.crop-tools{display:flex;gap:8px;align-items:center;margin-top:10px}.crop-tools span{color:var(--muted)}.meta{color:var(--muted);margin-bottom:10px}
label{display:block;font-weight:600;margin:12px 0 5px}textarea,input,select{width:100%;border:1px solid #b8bec7;border-radius:4px;padding:9px;font:inherit;background:#fff}textarea{min-height:120px;resize:vertical}
.row{display:grid;grid-template-columns:1fr 1fr;gap:10px}.actions{display:flex;flex-wrap:wrap;gap:8px;margin-top:18px}button{border:1px solid #aeb5be;background:#fff;border-radius:4px;padding:8px 12px;font:inherit;cursor:pointer}button.primary{background:var(--accent);border-color:var(--accent);color:#fff}button.danger{color:var(--danger)}button:disabled{opacity:.45;cursor:default}
#notice{min-height:22px;margin-top:10px;color:var(--muted)}.reason{font-family:ui-monospace,monospace;color:var(--danger)}
@media(max-width:760px){header{padding:10px 12px}.viewer{grid-template-columns:1fr}main{padding:12px}.row{grid-template-columns:1fr}}
</style></head><body><header><h1>聊天记录人工复核</h1><button id="prev" title="上一条">←</button><button id="next" title="下一条">→</button><span id="progress"></span></header>
<main><div class="viewer"><section class="visual"><div id="source" class="meta"></div><strong>原图上下文（红框为自动区域，蓝框为人工区域）</strong><div class="canvas-wrap"><img id="context" alt="原图上下文"><canvas id="cropCanvas"></canvas></div><div class="crop-tools"><button id="startCrop">手动裁切</button><button id="saveCrop" class="primary" disabled>保存人工裁切</button><span id="cropHint"></span></div><strong class="crop-label">当前裁图</strong><img id="crop" class="crop" alt="当前裁图"></section>
<section class="form"><div id="meta" class="meta"></div><div id="reason" class="reason"></div><label for="text">逐字原文</label><textarea id="text"></textarea><div class="row"><div><label for="type">内容类型</label><select id="type">__CONTENT_OPTIONS__</select></div><div><label for="role">布局角色</label><select id="role">__LAYOUT_OPTIONS__</select></div></div>
<label for="reviewer">审核人</label><input id="reviewer" value="reviewer"><div class="actions"><button class="primary" id="accept">确认并保存当前值</button><button id="correct">保存修改</button><button id="unknown">标记为无法辨认</button></div><div id="notice"></div></section></div></main>
<script>
let items = [], index = 0, drawing = false, drawStart = null, manualRect = null;
const $ = id => document.getElementById(id);
const reasonNames = {model_explanation:'模型输出夹带解释',empty_text:'未识别到文字',format_noise:'格式噪声',crop_issue:'裁切需要检查',incomplete_ocr_response:'OCR 响应不完整',prompt_echo:'模型复述了识别指令',uncertain_content:'内容类型不确定'};
const sideNames = {left:'左侧', right:'右侧', center:'居中'};
const contentLabels = __CONTENT_LABELS__;
const contentTypesByRole = __CONTENT_TYPES_BY_ROLE__;
const canvas = $('cropCanvas'), ctx = canvas.getContext('2d');

function optionLabel(id, value) {
  return [...$(id).options].find(option => option.value === value)?.text || value;
}

function rebuildContentOptions(role, selected = 'unknown') {
  const allowed = contentTypesByRole[role] || ['unknown'];
  $('type').innerHTML = allowed.map(type => `<option value="${type}">${contentLabels[type]}</option>`).join('');
  $('type').value = allowed.includes(selected) ? selected : 'unknown';
}

async function load() {
  const response = await fetch('/api/items');
  items = await response.json();
  const first = items.findIndex(item => !item.decision);
  index = first < 0 ? 0 : first;
  show();
}

function show() {
  const item = items[index];
  if (!item) {$('progress').textContent = '队列为空'; return;}
  manualRect = null;
  $('saveCrop').disabled = true;
  $('cropHint').textContent = '';
  $('progress').textContent = `${index + 1} / ${items.length} · 已处理 ${items.filter(i => i.decision).length}`;
  $('source').textContent = `截图 ${String(item.image_index).padStart(2,'0')} · ${item.source_name}`;
  const role = item.decision?.layout_role || item.layout.role;
  const type = item.decision?.content_type || item.content.type || 'unknown';
  $('role').value = role;
  rebuildContentOptions(role, type);
  $('meta').textContent = `${sideNames[item.layout.side] || item.layout.side} · ${optionLabel('role', role)} · ${optionLabel('type', type)}`;
  $('reason').textContent = (item.review_reasons || []).map(reason => reasonNames[reason] || reason).join(' · ');
  $('text').value = item.decision?.text ?? item.text ?? item.candidate_text ?? '';
  $('context').src = `/image/context?key=${item.region_key}&v=${Date.now()}`;
  $('crop').src = `/image/crop?key=${item.region_key}&v=${Date.now()}`;
  $('notice').textContent = item.decision ? `已处理：${item.decision.action}（版本 ${item.decision.decision_version}）` : '';
  $('prev').disabled = index === 0;
  $('next').disabled = index === items.length - 1;
}

$('context').onload = () => {
  canvas.width = $('context').naturalWidth;
  canvas.height = $('context').naturalHeight;
  canvas.style.pointerEvents = 'none';
  ctx.clearRect(0, 0, canvas.width, canvas.height);
};

function point(event) {
  const rect = canvas.getBoundingClientRect();
  return {
    x: Math.round((event.clientX - rect.left) * canvas.width / rect.width),
    y: Math.round((event.clientY - rect.top) * canvas.height / rect.height),
  };
}

function paint(rect) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!rect) return;
  ctx.strokeStyle = '#1769aa';
  ctx.lineWidth = 4;
  ctx.strokeRect(rect.x, rect.y, rect.w, rect.h);
}

$('startCrop').onclick = () => {
  manualRect = null;
  paint(null);
  canvas.style.pointerEvents = 'auto';
  $('saveCrop').disabled = true;
  $('cropHint').textContent = '请在上下文图上按住并拖出新裁切框';
};
canvas.onpointerdown = event => {drawing = true; drawStart = point(event); canvas.setPointerCapture(event.pointerId);};
canvas.onpointermove = event => {
  if (!drawing) return;
  const end = point(event);
  manualRect = {x:Math.min(drawStart.x,end.x), y:Math.min(drawStart.y,end.y), w:Math.abs(end.x-drawStart.x), h:Math.abs(end.y-drawStart.y)};
  paint(manualRect);
};
canvas.onpointerup = () => {
  drawing = false;
  const valid = manualRect && manualRect.w >= 5 && manualRect.h >= 5;
  $('saveCrop').disabled = !valid;
  $('cropHint').textContent = valid ? '蓝框已选择，可保存或重新拖动' : '裁切框太小，请重新拖动';
};

function formFields(body) {
  body.text = $('text').value;
  body.content_type = $('type').value;
  body.layout_role = $('role').value;
  return body;
}

async function decide(action) {
  const item = items[index];
  const body = {region_key:item.region_key, action, reviewer:$('reviewer').value};
  if (action === 'accept' || action === 'correct') formFields(body);
  if (action === 'correct_bbox') {
    if (!manualRect) return;
    const [left, top] = item.context_bounds;
    body.source_bbox = [left + manualRect.x, top + manualRect.y, left + manualRect.x + manualRect.w, top + manualRect.y + manualRect.h];
    formFields(body);
  }
  const response = await fetch('/api/decision',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  const data = await response.json();
  if (!response.ok) {$('notice').textContent = data.error; return;}
  item.decision = data;
  $('notice').textContent = '已保存';
  if (action === 'correct_bbox') { show(); return; }
  const next = items.findIndex((candidate, position) => position > index && !candidate.decision);
  if (next >= 0) index = next;
  show();
}

$('saveCrop').onclick = () => decide('correct_bbox');
$('role').onchange = () => rebuildContentOptions($('role').value, $('type').value);
$('prev').onclick = () => {if (index) {index--; show();}};
$('next').onclick = () => {if (index < items.length - 1) {index++; show();}};
$('accept').onclick = () => decide('accept');
$('correct').onclick = () => decide('correct');
$('unknown').onclick = () => decide('unknown');
document.addEventListener('keydown', event => {
  if (event.target.matches('textarea,input,select')) return;
  if (event.key === 'ArrowLeft') $('prev').click();
  if (event.key === 'ArrowRight') $('next').click();
  if (event.key === 'Enter') $('accept').click();
});
load();
</script></body></html>"""
PAGE = (
    PAGE.replace("__CONTENT_OPTIONS__", _options(CONTENT_LABELS))
    .replace("__LAYOUT_OPTIONS__", _options(LAYOUT_LABELS))
    .replace("__CONTENT_LABELS__", json.dumps(CONTENT_LABELS, ensure_ascii=False))
    .replace(
        "__CONTENT_TYPES_BY_ROLE__",
        json.dumps(
            {role: sorted(types) for role, types in CONTENT_TYPES_BY_ROLE.items()},
            ensure_ascii=False,
        ),
    )
)


def read_queue(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def context_bounds(item: dict, image_size: tuple[int, int]) -> list[int]:
    width, height = image_size
    x1, y1, x2, y2 = item["source"]["bbox"]
    return [
        max(0, x1 - 240),
        max(0, y1 - 360),
        min(width, x2 + 240),
        min(height, y2 + 360),
    ]


def validate_bbox_in_image(bbox: list[int], image_size: tuple[int, int]) -> None:
    width, height = image_size
    if (
        len(bbox) != 4
        or any(not isinstance(value, int) for value in bbox)
        or bbox[0] < 0
        or bbox[1] < 0
        or bbox[2] <= bbox[0]
        or bbox[3] <= bbox[1]
        or bbox[2] > width
        or bbox[3] > height
    ):
        raise ValueError("source_bbox must have positive area inside the source image")


def save_manual_crop(
    source_path: Path, bbox: list[int], output_dir: Path, region_key: str
) -> Path:
    with Image.open(source_path) as source:
        validate_bbox_in_image(bbox, source.size)
        crop = source.convert("RGB").crop((bbox[0], bbox[1], bbox[2], bbox[3]))
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"{region_key}.jpg"
    crop.save(output, format="JPEG", quality=95)
    return output


def public_item(item: dict, decision: dict | None) -> dict:
    with Image.open(item["source"]["path"]) as source:
        bounds = context_bounds(item, source.size)
    return {
        "region_key": item["region_key"],
        "image_index": item["image_index"],
        "source_name": Path(item["source"]["path"]).name,
        "layout": item["layout"],
        "content": item["content"],
        "text": item.get("text", ""),
        "candidate_text": item.get("candidate_text", ""),
        "candidate_confidence": item.get("candidate_confidence"),
        "review_reasons": item.get("review_reasons", []),
        "source_bbox": item["source"]["bbox"],
        "context_bounds": bounds,
        "decision": decision,
    }


def render_image(item: dict, *, context: bool, decision: dict | None = None) -> bytes:
    with Image.open(item["source"]["path"]) as opened:
        source = opened.convert("RGB")
    x1, y1, x2, y2 = item["source"]["bbox"]
    if context:
        left, top, right, bottom = context_bounds(item, source.size)
        image = source.crop((left, top, right, bottom))
        draw = ImageDraw.Draw(image)
        draw.rectangle(
            (x1 - left, y1 - top, x2 - left - 1, y2 - top - 1),
            outline="#e11919",
            width=4,
        )
        if decision and decision.get("source_bbox"):
            mx1, my1, mx2, my2 = decision["source_bbox"]
            draw.rectangle(
                (mx1 - left, my1 - top, mx2 - left - 1, my2 - top - 1),
                outline="#1769aa",
                width=4,
            )
    elif decision and decision.get("manual_crop_path"):
        with Image.open(decision["manual_crop_path"]) as manual:
            image = manual.convert("RGB")
    else:
        image = source.crop((x1, y1, x2, y2))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=92)
    return buffer.getvalue()


def make_handler(
    queue_path: Path,
    decisions_path: Path,
    manual_crops_dir: Path,
    run_id: str,
):
    queue = read_queue(queue_path)
    by_key = {item["region_key"]: item for item in queue}

    class Handler(BaseHTTPRequestHandler):
        def send_bytes(self, body: bytes, content_type: str, status=HTTPStatus.OK):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, value, status=HTTPStatus.OK):
            self.send_bytes(json.dumps(value, ensure_ascii=False).encode(), "application/json; charset=utf-8", status)

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path == "/":
                self.send_bytes(PAGE.encode(), "text/html; charset=utf-8")
                return
            if parsed.path == "/api/items":
                decisions = latest_decisions(decisions_path)
                self.send_json([public_item(item, decisions.get(item["region_key"])) for item in queue])
                return
            if parsed.path in {"/image/context", "/image/crop"}:
                key = parse_qs(parsed.query).get("key", [""])[0]
                item = by_key.get(key)
                if item is None:
                    self.send_json({"error": "unknown region_key"}, HTTPStatus.NOT_FOUND)
                    return
                decision = latest_decisions(decisions_path).get(key)
                self.send_bytes(
                    render_image(
                        item,
                        context=parsed.path.endswith("context"),
                        decision=decision,
                    ),
                    "image/jpeg",
                )
                return
            self.send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self):
            if self.path != "/api/decision":
                self.send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                value = json.loads(self.rfile.read(length))
                if value.get("region_key") not in by_key:
                    raise ValueError("region_key is not in this review queue")
                item = by_key[value.get("region_key")]
                validate_decision(value)
                if value.get("action") == "correct_bbox":
                    bbox = value.get("source_bbox")
                    if not isinstance(bbox, list):
                        raise ValueError("source_bbox is required")
                    crop_path = save_manual_crop(
                        Path(item["source"]["path"]),
                        bbox,
                        manual_crops_dir,
                        item["region_key"],
                    )
                    value["manual_crop_path"] = str(crop_path)
                self.send_json(append_decision(decisions_path, value, run_id=run_id))
            except (ValueError, json.JSONDecodeError) as exc:
                self.send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)

        def log_message(self, format, *args):
            return

    return Handler


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-dir", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--run-id", default="full-ocr-v3")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    server = ThreadingHTTPServer(
        (args.host, args.port),
        make_handler(
            args.batch_dir / "review-queue.jsonl",
            args.batch_dir / "review-decisions.jsonl",
            args.batch_dir / "manual-crops",
            args.run_id,
        ),
    )
    print(f"http://{args.host}:{args.port}", flush=True)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())