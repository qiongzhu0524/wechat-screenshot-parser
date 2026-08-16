from pathlib import Path
from typing import Protocol

from chat_parser.domain.models import BBox, Region, Tile


class LayoutDetector(Protocol):
    def detect(self, tile_path: Path, tile: Tile) -> list[Region]: ...


class WholeTileDetector:
    """Fallback detector that preserves data without claiming message semantics."""

    def detect(self, tile_path: Path, tile: Tile) -> list[Region]:
        tile_bbox = BBox(0, 0, tile.source_bbox.width, tile.source_bbox.height)
        return [
            Region(
                region_id=f"{tile.tile_id}:region-0000",
                tile_id=tile.tile_id,
                tile_bbox=tile_bbox,
                source_bbox=tile.to_source_bbox(tile_bbox),
                side="unknown",
                layout_role="unknown",
                detector="whole-tile-fallback",
                confidence=None,
            )
        ]
