import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class CleaningResult:
    text_raw: str
    text_clean: str
    repetition_ratio: float
    format_noise_ratio: float
    needs_review: bool
    review_reasons: tuple[str, ...]
    generation_warnings: tuple[str, ...]
    operations: tuple[str, ...]

    def apply_to(self, row: dict) -> dict:
        result = dict(row)
        result["text"] = self.text_clean
        result["text_raw"] = self.text_raw
        result["quality"] = {
            "repetition_ratio": self.repetition_ratio,
            "format_noise_ratio": self.format_noise_ratio,
            "needs_review": self.needs_review,
            "review_reasons": list(self.review_reasons),
            "generation_warnings": list(self.generation_warnings),
        }
        result["cleaning"] = {
            "version": "rules-v2",
            "operations": list(self.operations),
        }
        return result


def _collapse_exact_repetition(text: str) -> tuple[str, float, bool]:
    original_length = len(text)
    total_removed = 0
    changed = False

    # Scan adjacent blocks instead of relying on one large regex. This avoids
    # partial matches such as a repeated phrase being reduced to "答:这是".
    for _ in range(8):
        best: tuple[int, int, int] | None = None
        for start in range(len(text)):
            max_unit = min(240, (len(text) - start) // 2)
            for unit_length in range(4, max_unit + 1):
                unit = text[start : start + unit_length]
                count = 1
                cursor = start + unit_length
                while True:
                    next_start = cursor
                    while next_start < len(text) and text[next_start].isspace():
                        next_start += 1
                    if not text.startswith(unit, next_start):
                        break
                    count += 1
                    cursor = next_start + unit_length
                minimum_count = 2 if unit_length >= 4 else 3
                if count < minimum_count:
                    continue
                removed = (cursor - start) - unit_length
                if best is None or removed > best[2]:
                    best = (start, cursor, removed)
        if best is None:
            break
        start, end, removed = best
        unit_length = (end - start) - removed
        text = text[:start] + text[start : start + unit_length] + text[end:]
        total_removed += removed
        changed = True

    ratio = total_removed / original_length if original_length else 0.0
    return text.strip(), min(1.0, ratio), changed


def _remove_generation_wrappers(text: str, repetition_ratio: float) -> tuple[str, bool]:
    if repetition_ratio < 0.35 or "答:" not in text:
        return text, False
    prefix, remainder = text.split("答:", 1)
    prefix = prefix.strip()
    if len(prefix) >= 4 and prefix in remainder:
        return prefix, True
    return text, False


def _remove_repeated_suffix(text: str, *, enabled: bool) -> tuple[str, bool]:
    if not enabled:
        return text, False
    for length in range(len(text) // 2, 5, -1):
        suffix = text[-length:]
        earlier = text[:-length]
        if suffix in earlier:
            return earlier.rstrip(), True
    return text, False


def _collapse_spaced_cjk_runs(text: str) -> tuple[str, bool]:
    pattern = re.compile(r"(?:[\u3400-\u9fff]\s+){4,}[\u3400-\u9fff]")

    def join_run(match: re.Match[str]) -> str:
        return re.sub(r"\s+", "", match.group(0))

    collapsed = pattern.sub(join_run, text)
    return collapsed, collapsed != text


def clean_text(text: str, *, completed: bool = True) -> CleaningResult:
    raw = text or ""
    value = unicodedata.normalize("NFKC", raw)
    operations: list[str] = []

    control_clean = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", value)
    if control_clean != value:
        operations.append("remove_control_chars")
    value = control_clean

    before_format = value
    value = re.sub(r"```(?:markdown|text|json)?", "", value, flags=re.IGNORECASE)
    value = re.sub(r"(?m)^\s*stroke\s*$", "", value, flags=re.IGNORECASE)
    value = re.sub(r"(?m)^\s*markdown\s*$", "", value, flags=re.IGNORECASE)
    if value != before_format:
        operations.append("remove_format_noise")

    value = re.sub(r"\s+", " ", value).strip()
    explanation_suffix = re.search(
        r"\s+(?:Okay,?\s+I(?:'m| am) ready to|I(?:'ll| will)|Let me)\s+transcribe\b",
        value,
        flags=re.IGNORECASE,
    )
    model_explanation_suffix_detected = explanation_suffix is not None
    if explanation_suffix:
        value = value[: explanation_suffix.start()].rstrip()
        operations.append("remove_model_explanation_suffix")
    prompt_echo_detected = bool(
        re.match(r"^逐字识别图片中的文字(?:\s*[:,，。]|\s*$)", value)
    )
    model_explanation_detected = _has_model_explanation(value)
    if prompt_echo_detected:
        value = ""
        operations.append("remove_prompt_echo_prefix")
    elif model_explanation_detected:
        value = ""
        operations.append("remove_model_explanation")

    prompt_suffix = re.search(
        r"\s+(?:只输出转录文字|仅转录图片中实际可见的文字|逐字识别图片中的文字)[,，].*$",
        value,
        flags=re.IGNORECASE,
    )
    if prompt_suffix:
        value = value[: prompt_suffix.start()].rstrip()
        operations.append("remove_prompt_echo_suffix")
    instruction_suffix = re.search(
        r"(?:\s+逐字识别图片|出现的文字只有).*$",
        value,
        flags=re.IGNORECASE,
    )
    if instruction_suffix and instruction_suffix.start() >= 2:
        value = value[: instruction_suffix.start()].rstrip()
        operations.append("remove_model_instruction_suffix")
    value, spaced_cjk_collapsed = _collapse_spaced_cjk_runs(value)
    post_normalize_suffix = re.search(r"出现的文字只有.*$", value)
    if post_normalize_suffix and post_normalize_suffix.start() >= 2:
        value = value[: post_normalize_suffix.start()].rstrip()
        operations.append("remove_model_instruction_suffix")
    if value != raw.strip():
        operations.append("normalize_whitespace")
    if spaced_cjk_collapsed:
        operations.append("collapse_spaced_cjk")

    format_noise_chars = max(0, len(raw) - len(value))
    format_noise_ratio = format_noise_chars / len(raw) if raw else 0.0

    value, repetition_ratio, repeated = _collapse_exact_repetition(value)
    value, wrapper_removed = _remove_generation_wrappers(value, repetition_ratio)
    value, suffix_removed = _remove_repeated_suffix(
        value,
        enabled=repetition_ratio >= 0.35 or format_noise_ratio >= 0.25,
    )
    if repeated or wrapper_removed or suffix_removed:
        operations.append("collapse_repeated_generation")

    reasons: list[str] = []
    warnings: list[str] = []
    if not completed:
        reasons.append("incomplete_ocr_response")
    if not value:
        reasons.append("empty_text")
    if repetition_ratio >= 0.35:
        warnings.append("repeated_generation")
    # Markdown wrappers are deterministic and safe to remove. Keep the
    # metric for audit, but only review format noise when nothing remains.
    if format_noise_ratio >= 0.25 and not value:
        reasons.append("format_noise")
    if prompt_echo_detected:
        reasons.append("prompt_echo")
    elif model_explanation_detected or model_explanation_suffix_detected:
        reasons.append("model_explanation")
    elif _has_prompt_echo(value):
        reasons.append("prompt_echo")
    elif _has_model_explanation(value):
        reasons.append("model_explanation")

    return CleaningResult(
        text_raw=raw,
        text_clean=value,
        repetition_ratio=round(repetition_ratio, 4),
        format_noise_ratio=round(format_noise_ratio, 4),
        needs_review=bool(reasons),
        review_reasons=tuple(reasons),
        generation_warnings=tuple(warnings),
        operations=tuple(operations),
    )


_PROMPT_ECHO_PATTERNS = (
    re.compile(r"只识别图片中的聊天气泡文字"),
    re.compile(r"仅转录图片中实际可见的文字"),
    re.compile(r"逐字识别图片中的文字[,，]只输出原文"),
    re.compile(r"不要\s*Markdown|不要解释|不要添加答复前缀", re.IGNORECASE),
)

_MODEL_EXPLANATION_PATTERNS = (
    re.compile(r"\bThe image (?:shows|depicts|contains)\b", re.IGNORECASE),
    re.compile(r"\bThis image (?:shows|depicts|contains)\b", re.IGNORECASE),
    re.compile(r"\bI don['’]?t know (?:what|how)\b", re.IGNORECASE),
    re.compile(r"\bCould you please provide more context\b", re.IGNORECASE),
    re.compile(r"<\/?(?:table|tr|td)\b", re.IGNORECASE),
    re.compile(r"\b(?:stride|str)\b", re.IGNORECASE),
)


def _has_prompt_echo(text: str) -> bool:
    return any(pattern.search(text) for pattern in _PROMPT_ECHO_PATTERNS)


def _has_model_explanation(text: str) -> bool:
    return any(pattern.search(text) for pattern in _MODEL_EXPLANATION_PATTERNS)


def clean_row(row: dict) -> dict:
    result = clean_text(
        row.get("text", ""), completed=bool(row.get("completed", False))
    ).apply_to(row)
    result["quality"]["stable_retry_consensus"] = False

    attempts = row.get("recognition_attempts", ())
    completed_attempts = [attempt for attempt in attempts if attempt.get("completed")]
    if len(completed_attempts) < 2:
        return result

    attempt_texts = [
        clean_text(attempt.get("text", ""), completed=True).text_clean
        for attempt in completed_attempts
    ]
    stable_text = attempt_texts[0]
    has_consensus = stable_text and all(text == stable_text for text in attempt_texts[1:])
    has_repetition_warning = "repeated_generation" in result["quality"][
        "generation_warnings"
    ]
    if has_consensus and has_repetition_warning and not result["quality"]["review_reasons"]:
        result["quality"]["stable_retry_consensus"] = True
        result["cleaning"]["operations"].append("accept_stable_retry_consensus")
    elif not has_consensus and has_repetition_warning:
        stable_prefix = _stable_text_prefix(attempt_texts[:2])
        if stable_prefix:
            result["text"] = stable_prefix
            result["quality"]["needs_review"] = False
            result["quality"]["review_reasons"] = []
            result["cleaning"]["operations"].append("select_stable_retry_prefix")
        if "ocr_disagreement" not in result["quality"]["generation_warnings"]:
            result["quality"]["generation_warnings"].append("ocr_disagreement")

    return result


def _stable_text_prefix(texts: list[str]) -> str:
    if len(texts) < 2:
        return ""
    limit = min(len(text) for text in texts)
    end = 0
    while end < limit and texts[0][end] == texts[1][end]:
        end += 1
    raw_prefix = texts[0][:end]
    ended_at_boundary = bool(raw_prefix) and raw_prefix[-1].isspace()
    prefix = raw_prefix.rstrip()
    if len(prefix) < 8:
        return ""
    if (
        end < limit
        and not ended_at_boundary
        and prefix[-1].isascii()
        and prefix[-1].isalnum()
    ):
        prefix = prefix.rsplit(" ", 1)[0].rstrip()
    return prefix if len(prefix) >= 8 else ""


def review_view(row: dict) -> dict:
    paddle_attempt = next(
        (
            attempt
            for attempt in row.get("recognition_attempts", ())
            if str(attempt.get("recognizer", "")).startswith("paddleocr:")
        ),
        {},
    )
    return {
        "region_id": row.get("region_id"),
        "region_key": row.get("region_key"),
        "image_index": row.get("image_index"),
        "source": row.get("source"),
        "layout": row.get("layout"),
        "content": {
            key: row.get("content", {}).get(key)
            for key in ("type", "description", "emoji", "document_text")
        },
        "text": row.get("text", ""),
        "candidate_text": paddle_attempt.get("text", ""),
        "candidate_confidence": paddle_attempt.get("confidence"),
        "review_reasons": row.get("quality", {}).get("review_reasons", []),
    }


def clean_jsonl(input_path: Path, output_path: Path, review_path: Path) -> tuple[int, int]:
    rows = [
        json.loads(line)
        for line in Path(input_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    cleaned = [clean_row(row) for row in rows]
    review = [row for row in cleaned if row["quality"]["needs_review"]]

    for path, values in ((Path(output_path), cleaned), (Path(review_path), review)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "".join(json.dumps(value, ensure_ascii=False) + "\n" for value in values),
            encoding="utf-8",
        )
    return len(cleaned), len(review)
