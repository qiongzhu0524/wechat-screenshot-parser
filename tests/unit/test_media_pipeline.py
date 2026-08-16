import json
from pathlib import Path

from PIL import Image

from chat_parser.media_pipeline import build_media_corpus, media_markdown


class FakeAnalyzer:
    model = "fake-vision"

    def __init__(self):
        self.calls = 0

    def analyze(self, image_path: Path) -> dict:
        self.calls += 1
        return {
            "media_type": "image",
            "description": "一只卡通猫捂脸",
            "visible_text": "",
            "confidence": 0.88,
        }


def _row(key: str, source: Path, content_type: str = "sticker") -> dict:
    return {
        "region_key": key,
        "source": {"path": str(source), "bbox": [10, 10, 70, 60]},
        "layout": {"role": "media", "side": "left"},
        "text": "",
        "content": {
            "type": content_type,
            "description": None,
            "classification": {"source": "human_review", "confidence": None},
        },
        "quality": {"needs_review": False, "review_reasons": []},
    }


def test_build_media_corpus_deduplicates_and_preserves_human_type(tmp_path):
    source = tmp_path / "source.jpg"
    Image.new("RGB", (100, 80), "white").save(source)
    analyzer = FakeAnalyzer()

    enriched, manifest = build_media_corpus(
        [_row("one", source), _row("two", source)],
        tmp_path / "media",
        analyzer,
    )

    assert analyzer.calls == 1
    assert len(manifest) == 1
    first, second = enriched
    assert first["content"]["type"] == "sticker"
    assert first["content"]["media"]["asset_id"] == second["content"]["media"]["asset_id"]
    assert first["content"]["media"]["description"] == "一只卡通猫捂脸"
    assert (tmp_path / first["content"]["media"]["asset_path"]).is_file()
    assert media_markdown(first) == (
        f'[媒体 {first["content"]["media"]["asset_id"]}｜微信表情包 / 贴纸｜一只卡通猫捂脸]\n'
        f'![一只卡通猫捂脸]({first["content"]["media"]["asset_path"]})'
    )


def test_media_cache_allows_resume_without_model_call(tmp_path):
    source = tmp_path / "source.jpg"
    Image.new("RGB", (100, 80), "black").save(source)
    output = tmp_path / "media"
    first = FakeAnalyzer()
    build_media_corpus([_row("one", source, "unknown")], output, first)

    second = FakeAnalyzer()
    enriched, _ = build_media_corpus([_row("one", source, "unknown")], output, second)

    assert second.calls == 0
    assert enriched[0]["content"]["type"] == "image"
    cache = list((output / "analysis-cache").glob("*.json"))
    assert len(cache) == 1
    assert json.loads(cache[0].read_text())["model"] == "fake-vision"


def test_non_media_rows_are_untouched(tmp_path):
    row = _row("text", tmp_path / "missing.jpg")
    row["layout"]["role"] = "primary"

    enriched, manifest = build_media_corpus([row], tmp_path / "media", FakeAnalyzer())

    assert enriched == [row]
    assert manifest == []


def test_generic_low_confidence_description_is_not_exposed_to_rag(tmp_path):
    class WeakAnalyzer:
        model = "weak"

        def analyze(self, image_path: Path) -> dict:
            return {
                "media_type": "unknown",
                "description": "chat media content",
                "visible_text": "",
                "confidence": 0.5,
            }

    source = tmp_path / "source.jpg"
    Image.new("RGB", (100, 80), "white").save(source)
    enriched, _ = build_media_corpus(
        [_row("one", source, "unknown")], tmp_path / "media", WeakAnalyzer()
    )

    media = enriched[0]["content"]["media"]
    assert media["description"] == "未生成可靠描述"
    assert media["description_status"] == "needs_better_model"
    assert "chat media content" not in media_markdown(enriched[0])


def test_ocr_only_model_cannot_publish_visual_description(tmp_path):
    class OcrAnalyzer:
        model = "glm-ocr:q8_0"

        def analyze(self, image_path: Path) -> dict:
            return {
                "media_type": "image",
                "description": "看似具体但未经验证的描述",
                "visible_text": "可能识别错误的文字",
                "confidence": 1.0,
            }

    source = tmp_path / "source.jpg"
    Image.new("RGB", (100, 80), "white").save(source)
    enriched, _ = build_media_corpus(
        [_row("one", source, "unknown")], tmp_path / "media", OcrAnalyzer()
    )

    media = enriched[0]["content"]["media"]
    markdown = media_markdown(enriched[0])
    assert media["description_status"] == "needs_better_model"
    assert "看似具体" not in markdown
    assert "可能识别错误" not in markdown
