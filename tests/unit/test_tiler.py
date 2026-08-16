from datetime import datetime, timezone, timedelta

from chat_parser.domain.models import BBox, SourceImage, Tile
from chat_parser.imaging.tiler import build_tiles, parse_capture_time


def test_parse_capture_time_from_android_screenshot_name():
    captured = parse_capture_time(
        "Screenshot_2026-08-04-14-59-13-384_com.tencent.mm.jpg",
        timezone(timedelta(hours=8)),
    )

    assert captured == datetime(
        2026, 8, 4, 14, 59, 13, 384000, tzinfo=timezone(timedelta(hours=8))
    )


def test_build_tiles_covers_long_image_with_overlap_and_source_coordinates():
    source = SourceImage(
        path="chat.jpg",
        width=1080,
        height=5000,
        captured_at=None,
    )

    tiles = build_tiles(source, tile_height=2400, overlap=240)

    assert [tile.source_bbox for tile in tiles] == [
        BBox(0, 0, 1080, 2400),
        BBox(0, 2160, 1080, 4560),
        BBox(0, 4320, 1080, 5000),
    ]
    assert tiles[1].to_source_bbox(BBox(10, 20, 100, 200)) == BBox(
        10, 2180, 100, 2360
    )


def test_short_image_produces_one_tile_without_overlap():
    source = SourceImage("short.jpg", 1080, 1920, None)

    tiles = build_tiles(source, tile_height=2400, overlap=240)

    assert tiles == [
        Tile(
            tile_id="short.jpg:y0-1920",
            source_path="short.jpg",
            source_bbox=BBox(0, 0, 1080, 1920),
            overlap_before=0,
            overlap_after=0,
        )
    ]
