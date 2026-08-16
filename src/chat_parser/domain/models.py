from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True, slots=True)
class BBox:
    x1: int
    y1: int
    x2: int
    y2: int

    def __post_init__(self):
        if self.x1 < 0 or self.y1 < 0:
            raise ValueError("bbox coordinates must be non-negative")
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError("bbox must have positive width and height")

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1


@dataclass(frozen=True, slots=True)
class SourceImage:
    path: str
    width: int
    height: int
    captured_at: datetime | None


@dataclass(frozen=True, slots=True)
class Tile:
    tile_id: str
    source_path: str
    source_bbox: BBox
    overlap_before: int
    overlap_after: int

    def to_source_bbox(self, tile_bbox: BBox) -> BBox:
        if tile_bbox.x2 > self.source_bbox.width or tile_bbox.y2 > self.source_bbox.height:
            raise ValueError("tile bbox lies outside tile bounds")
        return BBox(
            self.source_bbox.x1 + tile_bbox.x1,
            self.source_bbox.y1 + tile_bbox.y1,
            self.source_bbox.x1 + tile_bbox.x2,
            self.source_bbox.y1 + tile_bbox.y2,
        )


@dataclass(frozen=True, slots=True)
class Region:
    region_id: str
    tile_id: str
    tile_bbox: BBox
    source_bbox: BBox
    side: str
    layout_role: str
    detector: str
    confidence: float | None
