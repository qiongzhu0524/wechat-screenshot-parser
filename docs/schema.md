# Structured Data Schema

The pipeline keeps layout, recognized text, semantic content, quality evidence, and human review as separate concerns.

## Region record

Each line in `results.jsonl`, `reviewed-results.jsonl`, or `media-enriched-results.jsonl` represents one detected region.

```json
{
  "region_id": "chat-001.jpg:region-0001",
  "region_key": "stable-20-character-key",
  "image_index": 1,
  "source": {
    "path": "screenshots/chat-001.jpg",
    "bbox": [120, 480, 860, 620],
    "auto_bbox": [118, 478, 862, 622],
    "manual_crop_path": "output/demo/manual-crops/stable-key.jpg"
  },
  "layout": {
    "side": "left",
    "role": "primary",
    "detector": "opencv-wechat",
    "confidence": 0.96
  },
  "ocr_status": "completed",
  "text": "消息正文",
  "recognizer": "paddle:ch",
  "confidence": 0.93,
  "elapsed_ms": 218,
  "completed": true,
  "content": {
    "type": "text",
    "description": null,
    "emoji": null,
    "document_text": null,
    "classification": {
      "source": "ocr",
      "confidence": null
    }
  },
  "quality": {
    "needs_review": false,
    "review_reasons": []
  }
}
```

Optional fields appear only when applicable. `auto_bbox` and `manual_crop_path` are added after a reviewer corrects the crop.

## Stable identity

`region_key` is derived from:

```text
source filename + source bbox + sender side
```

It deliberately excludes the layout role so that correcting `primary` to `media` does not break review history.

## Layout roles

| Role | Meaning |
|---|---|
| `primary` | Main message body |
| `quote` | Quoted content attached to a message |
| `media` | Geometric media/card region |
| `time` | Timestamp separator |
| `system` | System message |

`media` is a layout classification, not a semantic promise that the content is an image.

## Content types

Content types are constrained by layout role:

| Layout role | Allowed content types |
|---|---|
| `primary` | `text`, `mixed`, `emoji`, `document`, `empty`, `unknown` |
| `quote` | `text`, `mixed`, `emoji`, `document`, `empty`, `unknown` |
| `media` | `image`, `sticker`, `share_card`, `document_card`, `video`, `unknown` |
| `time` | `text`, `unknown` |
| `system` | `text`, `unknown` |

English enum values are stable machine-facing values. UI labels may be localized.

## Human review

`review-decisions.jsonl` is append-only. A region may have multiple versions; the highest `decision_version` wins and persistent fields such as a manual bbox are inherited.

Applying decisions creates a new `reviewed-results.jsonl`. It never overwrites `results.jsonl`.

## Media metadata

A media-enriched record adds `content.media`:

```json
{
  "asset_id": "media-0123456789abcdef",
  "asset_path": "media/assets/media-0123456789abcdef.jpg",
  "description": "未生成可靠描述",
  "description_status": "needs_better_model",
  "visible_text": "",
  "visible_text_status": "empty",
  "sha256": "...",
  "perceptual_hash": "...",
  "analysis": {
    "source": "glm_media",
    "model": "model-name",
    "confidence": null
  }
}
```

SHA-256 merges only byte-identical normalized JPEG assets. The perceptual hash is an approximate lookup fingerprint and is not used for automatic merging.

## Transcript record

`chat-transcript-preview.jsonl` is the recommended input for downstream search or RAG. It removes overlaps caused by scrolling screenshots while preserving source traceability and media references.

Downstream applications should retain `region_key`, source location, and media `asset_id` rather than indexing display text alone.
