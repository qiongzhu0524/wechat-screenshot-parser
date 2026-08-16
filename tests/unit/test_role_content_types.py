import pytest

from chat_parser.content import CONTENT_TYPES_BY_ROLE, validate_role_content_type
from chat_parser.human_review import validate_decision


def test_content_types_are_constrained_by_layout_role():
    assert CONTENT_TYPES_BY_ROLE["media"] == frozenset(
        {"image", "sticker", "share_card", "document_card", "video", "unknown"}
    )
    validate_role_content_type("media", "sticker")
    validate_role_content_type("quote", "document")
    with pytest.raises(ValueError, match="not allowed"):
        validate_role_content_type("media", "text")
    with pytest.raises(ValueError, match="not allowed"):
        validate_role_content_type("time", "image")


def test_human_decision_enforces_role_content_type_pair():
    with pytest.raises(ValueError, match="not allowed"):
        validate_decision(
            {
                "region_key": "region-1",
                "action": "accept",
                "reviewer": "human",
                "text": "",
                "content_type": "text",
                "layout_role": "media",
            }
        )
