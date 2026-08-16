from chat_parser.cleaning import clean_row, clean_text, review_view


def test_removes_markdown_fences_and_normalizes_whitespace():
    result = clean_text("```markdown\n而大部分男性都会这样想\n```", completed=True)

    assert result.text_clean == "而大部分男性都会这样想"
    assert "remove_format_noise" in result.operations
    assert result.needs_review is False


def test_collapses_repeated_generation_without_rejecting_clean_text():
    result = clean_text(
        "这是我最讨厌的话术 答：这是我最讨厌的话术 " * 20,
        completed=True,
    )

    assert result.text_clean == "这是我最讨厌的话术"
    assert result.repetition_ratio > 0.35
    assert "repeated_generation" in result.generation_warnings
    assert result.review_reasons == ()
    assert result.needs_review is False


def test_collapses_short_adjacent_duplicate_without_rejecting_clean_text():
    result = clean_text("一半的女性 一半的女性", completed=True)

    assert result.text_clean == "一半的女性"
    assert result.needs_review is False
    assert "repeated_generation" in result.generation_warnings


def test_incomplete_response_is_reviewed_even_when_text_is_readable():
    result = clean_text("因为中国就是父权社会", completed=False)

    assert result.text_clean == "因为中国就是父权社会"
    assert result.needs_review is True
    assert "incomplete_ocr_response" in result.review_reasons


def test_row_preserves_raw_text_and_writes_clean_text():
    row = {"text": "```\n你好\n```", "completed": True, "layout": {"side": "left"}}

    cleaned = clean_row(row)

    assert cleaned["text_raw"] == "```\n你好\n```"
    assert cleaned["text"] == "你好"
    assert cleaned["layout"] == {"side": "left"}
    assert cleaned["cleaning"]["version"] == "rules-v2"
    assert cleaned["quality"]["stable_retry_consensus"] is False


def test_matching_completed_retry_text_clears_repetition_only_review():
    repeated = "我让他重写那个界面 " * 40
    row = {
        "text": repeated,
        "completed": True,
        "recognition_attempts": [
            {"text": repeated, "completed": True},
            {"text": repeated, "completed": True},
        ],
    }

    cleaned = clean_row(row)

    assert cleaned["text"] == "我让他重写那个界面"
    assert cleaned["quality"]["stable_retry_consensus"] is True
    assert cleaned["quality"]["needs_review"] is False
    assert cleaned["quality"]["review_reasons"] == []


def test_disagreeing_retry_text_is_a_warning_not_a_rejection():
    row = {
        "text": "应该能碰到 " * 40,
        "completed": True,
        "recognition_attempts": [
            {"text": "应该能碰到 " * 40, "completed": True},
            {"text": "应该能碰列 " * 40, "completed": True},
        ],
    }

    cleaned = clean_row(row)

    assert cleaned["quality"]["stable_retry_consensus"] is False
    assert cleaned["quality"]["needs_review"] is False
    assert cleaned["quality"]["review_reasons"] == []
    assert "ocr_disagreement" in cleaned["quality"]["generation_warnings"]
    assert "repeated_generation" in cleaned["quality"]["generation_warnings"]


def test_matching_prompt_echo_remains_in_review():
    echoed = "只识别图片中的聊天气泡文字。只输出看到的原文,不要解释。 " * 20
    row = {
        "text": echoed,
        "completed": True,
        "recognition_attempts": [
            {"text": echoed, "completed": True},
            {"text": echoed, "completed": True},
        ],
    }

    cleaned = clean_row(row)

    assert cleaned["quality"]["stable_retry_consensus"] is False
    assert cleaned["quality"]["needs_review"] is True
    assert "prompt_echo" in cleaned["quality"]["review_reasons"]


def test_english_image_explanation_is_reviewed():
    result = clean_text(
        "The image shows two hands with fingers pointing upwards.",
        completed=True,
    )

    assert result.text_clean == ""
    assert result.needs_review is True
    assert result.review_reasons == (
        "empty_text",
        "format_noise",
        "model_explanation",
    )


def test_removes_appended_transcription_instruction_from_readable_text():
    for raw in (
        "早知道早这么干了 只输出转录文字,不要描述图片,不要解释。",
        "早知道早这么干了 逐字识别图片中的文字,只输出原文。",
    ):
        result = clean_text(raw, completed=True)

        assert result.text_clean == "早知道早这么干了"
        assert result.needs_review is False
        assert "remove_prompt_echo_suffix" in result.operations


def test_short_prompt_echo_is_removed_and_reviewed():
    result = clean_text("逐字识别图片中的文字，只输出原文。", completed=True)

    assert result.text_clean == ""
    assert result.needs_review is True
    assert "prompt_echo" in result.review_reasons
    assert "remove_prompt_echo_prefix" in result.operations


def test_prompt_echo_prefix_variants_are_removed_and_reviewed():
    for raw in (
        "逐字识别图片中的文字:",
        "逐字识别图片中的文字：狗 表情 可爱",
        "逐字识别图片中的文字，只输出原文。" * 4,
    ):
        result = clean_text(raw, completed=True)

        assert result.text_clean == ""
        assert result.needs_review is True
        assert "prompt_echo" in result.review_reasons
        assert "remove_prompt_echo_prefix" in result.operations


def test_removes_known_model_instruction_suffixes():
    cases = (
        ("提出表扬 出现的文字只有这个", "提出表扬"),
        ("提出表扬出现的文字只有这个", "提出表扬"),
        ("提出表扬 出 现 的 文 字 只 有 这 个", "提出表扬"),
        ("现在是俩只耳了 逐字识别图片,只输出文本。", "现在是俩只耳了"),
        ("那我咋不换 逐字识别图片,内容为那我咋不换", "那我咋不换"),
    )

    for raw, expected in cases:
        result = clean_text(raw, completed=True)
        assert result.text_clean == expected
        assert "remove_model_instruction_suffix" in result.operations


def test_model_explanation_is_removed_and_reviewed():
    result = clean_text(
        "The image shows a crying face with hands covering its mouth.",
        completed=True,
    )

    assert result.text_clean == ""
    assert result.needs_review is True
    assert result.review_reasons == (
        "empty_text",
        "format_noise",
        "model_explanation",
    )


def test_keeps_stable_prefix_before_model_explanation_suffix():
    result = clean_text(
        "OK Okay, I'm ready to transcribe the text from the image. "
        'The text in the image is: "OK"',
        completed=True,
    )

    assert result.text_clean == "OK"
    assert result.needs_review is True
    assert result.review_reasons == ("model_explanation",)
    assert "remove_model_explanation_suffix" in result.operations


def test_review_view_hides_raw_glm_prompt_but_keeps_paddle_candidate():
    row = {
        "region_id": "image.jpg:region-0001",
        "region_key": "abc",
        "image_index": 1,
        "source": {"path": "/tmp/image.jpg", "bbox": [1, 2, 3, 4]},
        "layout": {"side": "right", "role": "primary"},
        "text": "",
        "text_raw": "逐字识别图片中的文字，只输出原文。",
        "quality": {"needs_review": True, "review_reasons": ["prompt_echo"]},
        "content": {
            "type": "emoji",
            "description": "担忧表情",
            "emoji": None,
            "classification": {"source": "visual_audit", "confidence": 0.9},
        },
        "recognition_attempts": [
            {
                "text": "担心",
                "recognizer": "paddleocr:3.7.0:ch:cpu",
                "confidence": 0.42,
                "selected": False,
            },
            {
                "text": "逐字识别图片中的文字，只输出原文。",
                "recognizer": "glm-ocr:q8_0",
                "confidence": None,
                "selected": True,
            },
        ],
    }

    review = review_view(row)

    assert review["text"] == ""
    assert review["content"] == {
        "type": "emoji",
        "description": "担忧表情",
        "emoji": None,
        "document_text": None,
    }
    assert review["candidate_text"] == "担心"
    assert review["candidate_confidence"] == 0.42
    assert "text_raw" not in review
    assert "recognition_attempts" not in review
    assert "逐字识别图片" not in str(review)


def test_selects_shorter_clean_retry_when_primary_contains_it():
    row = {
        "text": "早知道早这么干了 " * 20,
        "completed": True,
        "recognition_attempts": [
            {"text": "早知道早这么干了 " * 20, "completed": True},
            {"text": "早知道早这么干了", "completed": True},
        ],
    }

    cleaned = clean_row(row)

    assert cleaned["text"] == "早知道早这么干了"
    assert "accept_stable_retry_consensus" in cleaned["cleaning"]["operations"]


def test_selects_stable_prefix_when_both_attempts_append_explanations():
    row = {
        "text": "work all day and then I wake up explain the meaning " * 10,
        "completed": True,
        "recognition_attempts": [
            {
                "text": "work all day and then I wake up explain the meaning " * 10,
                "completed": True,
            },
            {
                "text": "work all day and then I wake up 解读这个句子 " * 10,
                "completed": True,
            },
        ],
    }

    cleaned = clean_row(row)

    assert cleaned["text"] == "work all day and then I wake up"
    assert "select_stable_retry_prefix" in cleaned["cleaning"]["operations"]
