import argparse
import json
from pathlib import Path

from chat_parser.cleaning import clean_jsonl
from chat_parser.layout.opencv_wechat import OpenCvWeChatDetector
from chat_parser.pipeline import PipelineConfig, ScreenshotPipeline
from chat_parser.recognition.glm_ollama import GlmOcrRecognizer, TRANSCRIPTION_PROMPT
from chat_parser.recognition.retrying import RetryingRecognizer, ScaledRecognizer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="chat-parser")
    subparsers = parser.add_subparsers(dest="command", required=True)

    parse = subparsers.add_parser("parse", help="prepare and recognize a screenshot")
    parse.add_argument("image", type=Path)
    parse.add_argument("--work-dir", type=Path, required=True)
    parse.add_argument("--tile-height", type=int, default=2400)
    parse.add_argument("--tile-overlap", type=int, default=240)
    parse.add_argument("--model", default="glm-ocr:q8_0")
    parse.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parse.add_argument("--no-retry", action="store_true")
    parse.add_argument("--retry-scale", type=float, default=2.0)
    parse.add_argument("--retry-num-predict", type=int, default=256)

    clean = subparsers.add_parser("clean", help="clean OCR JSONL without changing raw input")
    clean.add_argument("input", type=Path)
    clean.add_argument("--output", type=Path, required=True)
    clean.add_argument("--review-output", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "parse":
        primary = GlmOcrRecognizer(endpoint=args.ollama_url, model=args.model)
        recognizer = primary
        if not args.no_retry:
            strict = GlmOcrRecognizer(
                endpoint=args.ollama_url,
                model=args.model,
                prompt=TRANSCRIPTION_PROMPT,
                num_predict=args.retry_num_predict,
            )
            recognizer = RetryingRecognizer(
                primary,
                ScaledRecognizer(strict, scale=args.retry_scale),
            )
        pipeline = ScreenshotPipeline(
            recognizer,
            PipelineConfig(
                tile_height=args.tile_height,
                tile_overlap=args.tile_overlap,
            ),
            layout_detector=OpenCvWeChatDetector(),
            cache_identity=json.dumps(
                {
                    "model": args.model,
                    "endpoint": args.ollama_url,
                    "retry": not args.no_retry,
                    "retry_scale": args.retry_scale,
                    "retry_num_predict": args.retry_num_predict,
                    "prompt": TRANSCRIPTION_PROMPT,
                },
                ensure_ascii=False,
                sort_keys=True,
            ),
        )
        artifacts = pipeline.process_image(args.image, args.work_dir)
        print(f"recognized {len(artifacts)} tiles -> {args.work_dir / 'recognitions.jsonl'}")
        return 0
    if args.command == "clean":
        cleaned_count, review_count = clean_jsonl(
            args.input,
            args.output,
            args.review_output,
        )
        print(
            f"cleaned {cleaned_count} records -> {args.output}; "
            f"review {review_count} records -> {args.review_output}"
        )
        return 0
    raise AssertionError(f"unhandled command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
