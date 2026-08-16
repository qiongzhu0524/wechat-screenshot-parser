CONTENT_TYPES_BY_ROLE = {
    "primary": frozenset({"text", "mixed", "emoji", "document", "empty", "unknown"}),
    "quote": frozenset({"text", "mixed", "emoji", "document", "empty", "unknown"}),
    "media": frozenset(
        {"image", "sticker", "share_card", "document_card", "video", "unknown"}
    ),
    "time": frozenset({"text", "unknown"}),
    "system": frozenset({"text", "unknown"}),
}
CONTENT_TYPES = frozenset().union(*CONTENT_TYPES_BY_ROLE.values())
REVIEW_REASONS = frozenset({"crop_issue", "uncertain_content"})


def validate_role_content_type(layout_role: str, content_type: str) -> None:
    allowed = CONTENT_TYPES_BY_ROLE.get(layout_role)
    if allowed is None:
        raise ValueError(f"unsupported layout role: {layout_role}")
    if content_type not in allowed:
        raise ValueError(f"content type {content_type} is not allowed for layout role {layout_role}")


def validate_content_annotation(annotation: dict) -> None:
    if annotation.get("content_type") not in CONTENT_TYPES:
        raise ValueError(f"unsupported content type: {annotation.get('content_type')}")
    confidence = annotation.get("confidence")
    if not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
        raise ValueError(f"content confidence must be between 0 and 1: {confidence}")
    for field in ("description", "emoji"):
        value = annotation.get(field)
        if value is not None and not isinstance(value, str):
            raise ValueError(f"content {field} must be a string or null")
    invalid_reasons = set(annotation.get("review_reasons", ())) - REVIEW_REASONS
    if invalid_reasons:
        raise ValueError(f"unsupported content review reason: {sorted(invalid_reasons)}")


def _content(
    content_type: str,
    *,
    description: str | None = None,
    emoji: str | None = None,
    document_text: str | None = None,
    source: str,
    confidence: float | None = None,
) -> dict:
    if content_type not in CONTENT_TYPES:
        raise ValueError(f"unsupported content type: {content_type}")
    return {
        "type": content_type,
        "description": description,
        "emoji": emoji,
        "document_text": document_text,
        "classification": {"source": source, "confidence": confidence},
    }


def derive_content(row: dict) -> dict:
    result = dict(row)
    role = row.get("layout", {}).get("role")
    quality = row.get("quality", {})
    if role == "media":
        result["content"] = _content("unknown", source="layout")
    elif row.get("text") and not quality.get("needs_review", False):
        result["content"] = _content("text", source="ocr")
    else:
        result["content"] = _content("unknown", source="unclassified")
    return result


def apply_content_annotation(row: dict, annotation: dict) -> dict:
    validate_content_annotation(annotation)
    if annotation.get("region_key") != row.get("region_key"):
        raise ValueError("content annotation does not match region")

    result = derive_content(row)
    content_type = annotation["content_type"]
    document_text = result.get("text", "") if content_type == "document" else None
    if content_type == "document":
        result["text"] = ""
    result["content"] = _content(
        content_type,
        description=annotation.get("description"),
        emoji=annotation.get("emoji"),
        document_text=document_text,
        source=annotation.get("source", "unknown"),
        confidence=annotation.get("confidence"),
    )

    quality = dict(result.get("quality", {}))
    quality["ocr_review_reasons"] = list(quality.get("review_reasons", ()))
    review_reasons = list(annotation.get("review_reasons", ()))
    if content_type == "unknown" and not review_reasons:
        review_reasons = ["unclassified_content"]
    quality["review_reasons"] = review_reasons
    quality["needs_review"] = bool(review_reasons)
    result["quality"] = quality
    return result
