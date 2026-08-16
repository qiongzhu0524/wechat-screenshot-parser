from scripts.render_transcript_html import render_entry


def test_html_renders_media_asset_and_searchable_description():
    entry = {
        "side": "left",
        "role": "media",
        "content": "ignored markdown",
        "stale_bbox": False,
        "needs_review": False,
        "media": {
            "asset_id": "media-abc",
            "asset_path": "media/assets/media-abc.jpg",
            "description": "卡通猫捂脸",
            "description_status": "accepted",
            "visible_text": "救命",
        },
    }

    output = render_entry(entry, 1)

    assert 'src="media/assets/media-abc.jpg"' in output
    assert 'alt="卡通猫捂脸"' in output
    assert 'data-search="media-abc 卡通猫捂脸 救命"' in output
    assert "ignored markdown" not in output
