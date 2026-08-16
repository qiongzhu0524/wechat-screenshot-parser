import pytest

from chat_parser.content import (
    CONTENT_TYPES_BY_ROLE,
    apply_content_annotation,
    derive_content,
    validate_content_annotation,
    validate_role_content_type,
)


def test_clean_ocr_becomes_text_content():
    row = {
        "layout": {"role": "primary"},
        "text": "好的",
        "quality": {"needs_review": False, "review_reasons": []},
    }

    result = derive_content(row)

    assert result["content"] == {
        "type": "text",
        "description": None,
        "emoji": None,
        "document_text": None,
        "classification": {"source": "ocr", "confidence": None},
    }


def test_unresolved_bad_ocr_becomes_unknown_without_visual_description():
    row = {
        "layout": {"role": "primary"},
        "text": "",
        "quality": {"needs_review": True, "review_reasons": ["prompt_echo"]},
    }

    result = derive_content(row)

    assert result["content"]["type"] == "unknown"
    assert result["content"]["description"] is None
    assert result["content"]["classification"]["source"] == "unclassified"


def test_annotation_keeps_visual_description_separate_from_original_text():
    row = {
        "region_key": "abc",
        "layout": {"role": "primary"},
        "text": "",
        "quality": {"needs_review": True, "review_reasons": ["prompt_echo"]},
    }
    annotation = {
        "region_key": "abc",
        "content_type": "emoji",
        "description": "担忧表情",
        "emoji": "😟",
        "confidence": 0.95,
        "source": "visual_audit",
    }

    result = apply_content_annotation(row, annotation)

    assert result["text"] == ""
    assert result["content"] == {
        "type": "emoji",
        "description": "担忧表情",
        "emoji": "😟",
        "document_text": None,
        "classification": {"source": "visual_audit", "confidence": 0.95},
    }
    assert result["quality"]["ocr_review_reasons"] == ["prompt_echo"]
    assert result["quality"]["needs_review"] is False
    assert result["quality"]["review_reasons"] == []


def test_document_annotation_moves_ocr_text_out_of_chat_text():
    row = {
        "region_key": "doc",
        "layout": {"role": "quote"},
        "text": "票据文字",
        "quality": {"needs_review": True, "review_reasons": ["incomplete_ocr_response"]},
    }
    annotation = {
        "region_key": "doc",
        "content_type": "document",
        "description": "票据",
        "emoji": None,
        "confidence": 0.98,
        "source": "visual_audit",
        "review_reasons": ["crop_issue"],
    }

    result = apply_content_annotation(row, annotation)

    assert result["text"] == ""
    assert result["content"]["document_text"] == "票据文字"
    assert result["quality"]["ocr_review_reasons"] == ["incomplete_ocr_response"]
    assert result["quality"]["review_reasons"] == ["crop_issue"]


def test_rejects_invalid_content_annotation():
    annotation = {
        "region_key": "abc",
        "content_type": "emoji",
        "description": "表情",
        "emoji": None,
        "confidence": 1.2,
        "source": "visual_audit",
        "review_reasons": ["made_up_reason"],
    }

    with pytest.raises(ValueError, match="confidence"):
        validate_content_annotation(annotation)

    annotation["confidence"] = 0.9
    with pytest.raises(ValueError, match="review reason"):
        validate_content_annotation(annotation)


def test_crop_issue_remains_reviewable():
    row = {
        "region_key": "abc",
        "layout": {"role": "time"},
        "text": "",
        "quality": {"needs_review": True, "review_reasons": ["empty_text"]},
    }
    annotation = {
        "region_key": "abc",
        "content_type": "unknown",
        "description": None,
        "emoji": None,
        "confidence": 0.9,
        "source": "visual_audit",
        "review_reasons": ["crop_issue"],
    }

    result = apply_content_annotation(row, annotation)

    assert result["content"]["type"] == "unknown"
    assert result["quality"]["needs_review"] is True
    assert result["quality"]["review_reasons"] == ["crop_issue"]
