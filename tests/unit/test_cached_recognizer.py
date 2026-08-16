import json

from chat_parser.recognition.cached import CachedRecognizer


def test_cached_recognizer_loads_result_by_crop_stem(tmp_path):
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    (cache_dir / "abc123.json").write_text(
        json.dumps(
            {
                "text": "缓存文字",
                "recognizer": "glm-ocr:q8_0",
                "completed": True,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    crop = tmp_path / "abc123.jpg"
    crop.touch()

    result = CachedRecognizer(cache_dir).recognize(crop)

    assert result.text == "缓存文字"
    assert result.recognizer == "cache:glm-ocr:q8_0"
    assert result.elapsed_ms == 0
    assert result.completed is True


def test_cached_recognizer_delegates_on_cache_miss(tmp_path):
    class Fallback:
        def recognize(self, image_path):
            return type("Result", (), {"text": str(image_path)})()

    crop = tmp_path / "missing.jpg"
    result = CachedRecognizer(tmp_path / "cache", Fallback()).recognize(crop)

    assert result.text == str(crop)
