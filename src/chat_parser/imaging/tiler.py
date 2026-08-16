import re
from datetime import datetime, tzinfo
from pathlib import Path

from chat_parser.domain.models import BBox, SourceImage, Tile


_CAPTURE_TIME = re.compile(
    r"Screenshot_(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})-"
    r"(?P<hour>\d{2})-(?P<minute>\d{2})-(?P<second>\d{2})-"
    r"(?P<millisecond>\d{3})(?:_|\.)"
)


def parse_capture_time(filename: str, timezone: tzinfo) -> datetime | None:
    match = _CAPTURE_TIME.search(Path(filename).name)
    if not match:
        return None
    values = {key: int(value) for key, value in match.groupdict().items()}
    milliseconds = values.pop("millisecond")
    return datetime(**values, microsecond=milliseconds * 1000, tzinfo=timezone)


def build_tiles(source: SourceImage, tile_height: int, overlap: int) -> list[Tile]:
    if tile_height <= 0:
        raise ValueError("tile_height must be positive")
    if overlap < 0 or overlap >= tile_height:
        raise ValueError("overlap must satisfy 0 <= overlap < tile_height")
    if source.width <= 0 or source.height <= 0:
        raise ValueError("source dimensions must be positive")

    stride = tile_height - overlap
    bounds: list[tuple[int, int]] = []
    y1 = 0
    while y1 < source.height:
        y2 = min(y1 + tile_height, source.height)
        bounds.append((y1, y2))
        if y2 == source.height:
            break
        y1 += stride

    tiles = []
    source_name = Path(source.path).name
    for index, (y1, y2) in enumerate(bounds):
        previous_y2 = bounds[index - 1][1] if index else y1
        next_y1 = bounds[index + 1][0] if index + 1 < len(bounds) else y2
        tiles.append(
            Tile(
                tile_id=f"{source_name}:y{y1}-{y2}",
                source_path=source.path,
                source_bbox=BBox(0, y1, source.width, y2),
                overlap_before=max(0, previous_y2 - y1),
                overlap_after=max(0, y2 - next_y1),
            )
        )
    return tiles
