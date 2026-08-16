from __future__ import annotations

import hashlib
import io
import json
from copy import deepcopy
from pathlib import Path
from typing import Protocol, cast

from PIL import Image


MEDIA_LABELS = {
    "image": "图片",
    "sticker": "微信表情包 / 贴纸",
    "share_card": "分享卡片",
    "document_card": "文件卡片",
    "video": "视频",
    "unknown": "媒体内容",
}
MEDIA_TYPES = frozenset(MEDIA_LABELS)
GENERIC_DESCRIPTIONS = frozenset(
    {"chat media content", "聊天中的媒体内容", "媒体内容"}
)


class MediaAnalyzer(Protocol):
    model: str

    def analyze(self, image_path: Path) -> dict: ...


def _crop(row: dict) -> Image.Image:
    manual = row.get("source", {}).get("manual_crop_path")
    if manual and Path(manual).is_file():
        with Image.open(manual) as image:
            return image.convert("RGB")
    source = row["source"]
    with Image.open(source["path"]) as image:
        return image.convert("RGB").crop(tuple(source["bbox"]))


def _dhash(image: Image.Image, size: int = 8) -> str:
    grayscale = image.convert("L").resize((size + 1, size))
    pixels = cast(list[int], list(grayscale.get_flattened_data()))
    value = 0
    for y in range(size):
        offset = y * (size + 1)
        for x in range(size):
            value = (value << 1) | (pixels[offset + x] > pixels[offset + x + 1])
    return f"{value:0{size * size // 4}x}"


def _validate_analysis(value: dict) -> dict:
    media_type = value.get("media_type", "unknown")
    if media_type not in MEDIA_TYPES:
        media_type = "unknown"
    description = str(value.get("description") or "").strip()[:120]
    visible_text = str(value.get("visible_text") or "").strip()[:500]
    confidence = value.get("confidence")
    if not isinstance(confidence, (int, float)) or isinstance(confidence, bool):
        confidence = None
    elif not 0 <= confidence <= 1:
        confidence = None
    return {
        "media_type": media_type,
        "description": description,
        "visible_text": visible_text,
        "confidence": confidence,
    }


def _supports_visual_description(model: str) -> bool:
    return "ocr" not in model.lower()


def _usable_description(analysis: dict, model: str) -> bool:
    description = analysis["description"].strip().lower()
    confidence = analysis["confidence"]
    return bool(
        _supports_visual_description(model)
        and description
        and description not in GENERIC_DESCRIPTIONS
        and confidence is not None
        and confidence >= 0.6
    )


def build_media_corpus(
    rows: list[dict],
    output_dir: Path,
    analyzer: MediaAnalyzer,
) -> tuple[list[dict], list[dict]]:
    output_dir = Path(output_dir)
    assets_dir = output_dir / "assets"
    cache_dir = output_dir / "analysis-cache"
    assets_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    assets: dict[str, dict] = {}
    enriched: list[dict] = []

    for original in rows:
        if original.get("layout", {}).get("role") != "media":
            enriched.append(original)
            continue
        row = deepcopy(original)
        image = _crop(row)
        encoded = io.BytesIO()
        image.save(encoded, format="JPEG", quality=95)
        data = encoded.getvalue()
        sha256 = hashlib.sha256(data).hexdigest()
        asset_id = f"media-{sha256[:16]}"
        asset_path = assets_dir / f"{asset_id}.jpg"
        if not asset_path.is_file():
            asset_path.write_bytes(data)
        relative_asset = asset_path.relative_to(output_dir.parent).as_posix()
        cache_path = cache_dir / f"{sha256}.json"
        cached = None
        if cache_path.is_file():
            candidate = json.loads(cache_path.read_text(encoding="utf-8"))
            if candidate.get("model") == analyzer.model:
                cached = candidate
        if cached is not None:
            analysis = _validate_analysis(cached["analysis"])
            model = cached["model"]
        else:
            analysis = _validate_analysis(analyzer.analyze(asset_path))
            model = analyzer.model
            cache_path.write_text(
                json.dumps({"model": model, "analysis": analysis}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        human_type = row.get("content", {}).get("type")
        content_type = human_type if human_type in MEDIA_TYPES and human_type != "unknown" else analysis["media_type"]
        description_status = (
            "accepted" if _usable_description(analysis, model) else "needs_better_model"
        )
        description = analysis["description"] if description_status == "accepted" else "未生成可靠描述"
        media = {
            "asset_id": asset_id,
            "asset_path": relative_asset,
            "description": description,
            "description_status": description_status,
            "visible_text": analysis["visible_text"],
            "visible_text_status": (
                "needs_review"
                if analysis["visible_text"] and not _supports_visual_description(model)
                else "extracted"
                if analysis["visible_text"]
                else "empty"
            ),
            "sha256": sha256,
            "perceptual_hash": _dhash(image),
            "analysis": {"source": "glm_media", "model": model, "confidence": analysis["confidence"]},
        }
        row.setdefault("content", {})["type"] = content_type
        row["content"]["media"] = media
        enriched.append(row)
        assets.setdefault(
            asset_id,
            {
                **media,
                "content_type": content_type,
                "region_keys": [],
            },
        )["region_keys"].append(row["region_key"])

    manifest = sorted(assets.values(), key=lambda asset: asset["asset_id"])
    return enriched, manifest


def media_markdown(row: dict) -> str:
    content = row.get("content", {})
    media = content.get("media") or {}
    asset_id = media.get("asset_id", "media-unknown")
    description = media.get("description") or "媒体内容"
    visible_text = (
        media.get("visible_text")
        if media.get("description_status") == "accepted"
        else None
    )
    label = MEDIA_LABELS.get(content.get("type"), "媒体内容")
    searchable = f"[媒体 {asset_id}｜{label}｜{description}"
    if visible_text:
        searchable += f"｜可见文字：{visible_text}"
    searchable += "]"
    return f"{searchable}\n![{description}]({media.get('asset_path', '')})"
