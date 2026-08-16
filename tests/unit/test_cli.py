import json
from pathlib import Path

from chat_parser.cli import build_parser, main


def test_cli_parse_command_has_explicit_pipeline_options():
    args = build_parser().parse_args(
        [
            "parse",
            "chat.jpg",
            "--work-dir",
            "work/run-1",
            "--tile-height",
            "2000",
            "--tile-overlap",
            "200",
            "--model",
            "glm-ocr:q8_0",
            "--retry-scale",
            "2.0",
            "--retry-num-predict",
            "256",
        ]
    )

    assert args.command == "parse"
    assert args.image == Path("chat.jpg")
    assert args.work_dir == Path("work/run-1")
    assert args.tile_height == 2000
    assert args.tile_overlap == 200
    assert args.model == "glm-ocr:q8_0"
    assert args.retry_scale == 2.0
    assert args.retry_num_predict == 256
    assert args.no_retry is False


def test_cli_clean_writes_cleaned_and_review_without_changing_input(tmp_path):
    input_path = tmp_path / "recognitions.jsonl"
    output_path = tmp_path / "cleaned.jsonl"
    review_path = tmp_path / "needs-review.jsonl"
    raw = json.dumps(
        {"text": "测试文本 测试文本", "completed": True},
        ensure_ascii=False,
    ) + "\n"
    input_path.write_text(raw, encoding="utf-8")

    exit_code = main(
        [
            "clean",
            str(input_path),
            "--output",
            str(output_path),
            "--review-output",
            str(review_path),
        ]
    )

    assert exit_code == 0
    assert input_path.read_text(encoding="utf-8") == raw
    cleaned = json.loads(output_path.read_text(encoding="utf-8"))
    assert cleaned["text_raw"] == "测试文本 测试文本"
    assert cleaned["text"] == "测试文本"
    assert cleaned["quality"]["needs_review"] is False
    assert cleaned["quality"]["generation_warnings"] == ["repeated_generation"]
    assert review_path.read_text(encoding="utf-8") == ""
