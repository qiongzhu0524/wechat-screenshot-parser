from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from chat_parser.domain.models import BBox, Region, Tile


@dataclass(frozen=True, slots=True)
class _Avatar:
    bbox: BBox
    side: str


@dataclass(frozen=True, slots=True)
class OpenCvWeChatDetector:
    theme: str = "wechat-light"
    reference_width: int = 1080
    auto_scale: bool = True
    auto_background: bool = True
    avatar_edge_ratio: float = 0.17
    message_inner_margin_ratio: float = 0.13
    time_center_tolerance_ratio: float = 0.006
    top_exclusion: int = 350
    avatar_top_exclusion: int = 250
    bottom_exclusion: int = 180
    min_width: int = 60
    min_height: int = 25
    avatar_max_width: int = 120
    avatar_max_height: int = 120
    color_tolerance: int = 18
    white_tolerance: int = 8
    close_width: int = 21
    close_height: int = 9
    media_quote_primary_height_ratio: float = 0.8
    background_color: tuple[int, int, int] = (237, 237, 237)

    def detect(self, tile_path: Path, tile: Tile) -> list[Region]:
        image = cv2.imread(str(tile_path))
        if image is None:
            raise ValueError(f"unable to read tile image: {tile_path}")
        if self.theme != "wechat-light":
            raise ValueError(f"unsupported theme: {self.theme}")

        scale = self.reference_width / image.shape[1] if self.auto_scale else 1.0
        if abs(scale - 1.0) > 0.01:
            normalized = cv2.resize(
                image,
                None,
                fx=scale,
                fy=scale,
                interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC,
            )
            normalized_tile = Tile(
                tile_id=tile.tile_id,
                source_path=tile.source_path,
                source_bbox=BBox(
                    0,
                    0,
                    normalized.shape[1],
                    normalized.shape[0],
                ),
                overlap_before=round(tile.overlap_before * scale),
                overlap_after=round(tile.overlap_after * scale),
            )
            detector = replace(
                self,
                auto_scale=False,
                background_color=self._estimate_background(normalized),
            )
            regions = detector._detect_normalized(normalized, normalized_tile)
            return [self._restore_region(region, tile, scale) for region in regions]

        detector = replace(
            self,
            auto_scale=False,
            background_color=self._estimate_background(image),
        )
        return detector._detect_normalized(image, tile)

    def _detect_normalized(self, image: np.ndarray, tile: Tile) -> list[Region]:
        avatars = self._detect_avatars(image, tile)
        if len(avatars) >= 2:
            return self._detect_avatar_rows(image, tile, avatars)
        return self._detect_theme_bubbles(image, tile)

    def _estimate_background(self, image: np.ndarray) -> tuple[int, int, int]:
        if not self.auto_background:
            return self.background_color
        sample = image[::8, ::8].reshape(-1, 3)
        spread = sample.max(axis=1).astype(np.int16) - sample.min(axis=1).astype(np.int16)
        light_neutral = sample[(spread <= 12) & (sample.mean(axis=1) >= 180)]
        if len(light_neutral) < max(100, len(sample) // 20):
            return self.background_color
        quantized = (light_neutral // 4) * 4
        colors, counts = np.unique(quantized, axis=0, return_counts=True)
        color = colors[int(np.argmax(counts))] + 2
        return (int(color[0]), int(color[1]), int(color[2]))

    def _restore_region(self, region: Region, tile: Tile, scale: float) -> Region:
        box = region.tile_bbox
        width = tile.source_bbox.width
        height = tile.source_bbox.height
        restored = BBox(
            max(0, round(box.x1 / scale)),
            max(0, round(box.y1 / scale)),
            min(width, max(1, round(box.x2 / scale))),
            min(height, max(1, round(box.y2 / scale))),
        )
        return Region(
            region_id=region.region_id,
            tile_id=tile.tile_id,
            tile_bbox=restored,
            source_bbox=tile.to_source_bbox(restored),
            side=region.side,
            layout_role=region.layout_role,
            detector=region.detector,
            confidence=region.confidence,
        )

    def _detect_avatars(self, image: np.ndarray, tile: Tile) -> list[_Avatar]:
        height, width = image.shape[:2]
        _, content_bottom = self._content_bounds(height, tile)
        content_top = min(
            self.avatar_top_exclusion,
            self.top_exclusion,
            height,
        ) if tile.source_bbox.y1 == 0 else 0
        edge_width = max(
            self.avatar_max_width + 40,
            int(width * self.avatar_edge_ratio),
        )
        background = np.array(self.background_color, dtype=np.int16)
        avatars: list[_Avatar] = []

        for side, x1, x2 in (
            ("left", 0, edge_width),
            ("right", width - edge_width, width),
        ):
            band = image[content_top:content_bottom, x1:x2]
            difference = np.max(
                np.abs(band.astype(np.int16) - background),
                axis=2,
            )
            mask = (difference > 30).astype(np.uint8) * 255
            mask = cv2.morphologyEx(
                mask,
                cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)),
            )
            _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
            for x, y, candidate_width, candidate_height, area in stats[1:]:
                candidate_width = int(candidate_width)
                candidate_height = int(candidate_height)
                if not (
                    45 <= candidate_width <= self.avatar_max_width
                    and 45 <= candidate_height <= self.avatar_max_height
                ):
                    continue
                if abs(candidate_width - candidate_height) > min(
                    candidate_width, candidate_height
                ) * 0.2:
                    continue
                fill_ratio = int(area) / (candidate_width * candidate_height)
                if fill_ratio < 0.45:
                    continue
                absolute_x = x1 + int(x)
                absolute_y = content_top + int(y)
                if side == "left" and absolute_x > width * 0.12:
                    continue
                if side == "right" and absolute_x < width * 0.85:
                    continue
                avatars.append(
                    _Avatar(
                        bbox=BBox(
                            absolute_x,
                            absolute_y,
                            absolute_x + candidate_width,
                            absolute_y + candidate_height,
                        ),
                        side=side,
                    )
                )

        avatars.sort(key=lambda avatar: (avatar.bbox.y1, avatar.bbox.x1))
        return avatars

    def _detect_avatar_rows(
        self,
        image: np.ndarray,
        tile: Tile,
        avatars: list[_Avatar],
    ) -> list[Region]:
        height, width = image.shape[:2]
        _, content_bottom = self._content_bounds(height, tile)
        time_boxes = [
            bbox
            for bbox in self._detect_time_rows(image, tile)
            if not any(
                bbox.y1 < avatar.bbox.y2 and bbox.y2 > avatar.bbox.y1
                for avatar in avatars
            )
        ]
        regions: list[Region] = []

        for index, avatar in enumerate(avatars):
            row_top = avatar.bbox.y1
            row_bottom = (
                avatars[index + 1].bbox.y1 if index + 1 < len(avatars) else content_bottom
            )
            next_time_top = next(
                (bbox.y1 for bbox in time_boxes if row_top < bbox.y1 < row_bottom),
                None,
            )
            if next_time_top is not None:
                row_bottom = next_time_top
            if row_bottom <= row_top:
                continue

            if avatar.side == "left":
                search_x1 = min(width, avatar.bbox.x2 + 10)
                search_x2 = min(
                    width,
                    int(width * (1 - self.message_inner_margin_ratio)),
                )
            else:
                search_x1 = max(0, int(width * self.message_inner_margin_ratio))
                search_x2 = max(0, avatar.bbox.x1 - 10)
            if search_x2 <= search_x1:
                continue

            row = image[row_top:row_bottom, search_x1:search_x2]
            if avatar.side == "right":
                tail_search_x2 = max(search_x2, avatar.bbox.x1 - 2)
                tail_row = image[row_top:row_bottom, search_x1:tail_search_x2]
            else:
                tail_row = row
            tailed_white_bbox = self._tailed_white_bbox(
                tail_row,
                search_x1,
                row_top,
                avatar.side,
            )
            theme_bbox, theme_side = self._theme_bbox(row, search_x1, row_top)
            theme_is_anchored = self._theme_touches_avatar_side(
                theme_bbox,
                avatar.side,
                search_x1,
                search_x2,
            )
            foreground_bbox = self._foreground_bbox(row, search_x1, row_top)
            theme_is_inside_media = theme_side == "left" and self._theme_is_inside_media(
                row,
                theme_bbox,
                foreground_bbox,
                search_x1,
                row_top,
            )
            media_quote_bbox: BBox | None = None
            if tailed_white_bbox is not None:
                bbox = tailed_white_bbox
                region_type = "primary"
                confidence = 0.95
            elif not (
                theme_bbox is not None
                and theme_side == avatar.side
                and theme_is_anchored
                and not theme_is_inside_media
            ):
                full_foreground = foreground_bbox
                media_quote_bbox = self._media_quote_bbox(
                    row,
                    search_x1,
                    row_top,
                    avatar.side,
                    width,
                )
                if (
                    media_quote_bbox is not None
                    and media_quote_bbox.y1 - row_top
                    >= avatar.bbox.height * self.media_quote_primary_height_ratio
                ):
                    media_bottom = media_quote_bbox.y1 - row_top
                    media_row = row[:media_bottom]
                    bbox = self._foreground_bbox(media_row, search_x1, row_top)
                    if bbox is None:
                        media_quote_bbox = None
                        bbox = full_foreground
                else:
                    media_quote_bbox = None
                    bbox = full_foreground
                region_type = "media"
                confidence = 0.8
            else:
                bbox = theme_bbox
                region_type = "primary"
                confidence = 1.0
            if bbox is None:
                continue
            if region_type == "primary" and bbox.height < avatar.bbox.height:
                primary_y1 = min(bbox.y1, avatar.bbox.y1)
                primary_y2 = min(row_bottom, primary_y1 + avatar.bbox.height)
                bbox = BBox(bbox.x1, primary_y1, bbox.x2, primary_y2)

            regions.append(
                self._region(tile, len(regions), bbox, avatar.side, region_type, confidence)
            )
            if region_type == "primary":
                quote_bbox = self._quote_bbox(
                    row,
                    search_x1,
                    row_top,
                    bbox,
                    avatar.side,
                    width,
                )
            else:
                quote_bbox = media_quote_bbox
            if quote_bbox is not None:
                regions.append(
                    self._region(
                        tile,
                        len(regions),
                        quote_bbox,
                        avatar.side,
                        "quote",
                        0.9,
                    )
                )

        message_boxes = [region.tile_bbox for region in regions]
        for bbox in time_boxes:
            if any(self._boxes_overlap(bbox, message_bbox) for message_bbox in message_boxes):
                continue
            regions.append(
                self._region(tile, len(regions), bbox, "system", "time", 0.95)
            )
        regions.sort(key=lambda region: (region.tile_bbox.y1, region.tile_bbox.x1))
        return [
            self._region(
                tile,
                index,
                region.tile_bbox,
                region.side,
                region.layout_role,
                region.confidence or 0.0,
            )
            for index, region in enumerate(regions)
        ]

    @staticmethod
    def _boxes_overlap(first: BBox, second: BBox) -> bool:
        return (
            first.x1 < second.x2
            and first.x2 > second.x1
            and first.y1 < second.y2
            and first.y2 > second.y1
        )

    def _detect_time_rows(self, image: np.ndarray, tile: Tile) -> list[BBox]:
        height, width = image.shape[:2]
        content_top, content_bottom = self._content_bounds(height, tile)
        center_x1 = int(width * 0.25)
        center_x2 = int(width * 0.75)
        center = image[content_top:content_bottom, center_x1:center_x2]
        channel_spread = center.max(axis=2).astype(np.int16) - center.min(axis=2).astype(
            np.int16
        )
        intensity = center.mean(axis=2)
        background_intensity = float(np.mean(self.background_color))
        mask = (
            (channel_spread <= 10)
            & (intensity >= 130)
            & (intensity <= 210)
            & (np.abs(intensity - background_intensity) >= 12)
        ).astype(np.uint8) * 255
        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (19, 3)),
        )
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        boxes: list[BBox] = []
        for x, y, candidate_width, candidate_height, area in stats[1:]:
            absolute_x1 = center_x1 + int(x)
            absolute_x2 = absolute_x1 + int(candidate_width)
            candidate_center = (absolute_x1 + absolute_x2) / 2
            if abs(candidate_center - width / 2) > (
                width * self.time_center_tolerance_ratio
            ):
                continue
            width_ratio = candidate_width / width
            if not (
                (
                    0.065 <= width_ratio <= 0.085
                    or 0.12 <= width_ratio <= 0.15
                    or 0.155 <= width_ratio <= 0.205
                )
                and 22 <= candidate_height <= 31
                and area >= 40
            ):
                continue
            absolute_y1 = content_top + int(y)
            absolute_y2 = absolute_y1 + int(candidate_height)
            side_padding = max(8, round(width * 0.022))
            side_pixels = np.concatenate(
                (
                    image[
                        absolute_y1:absolute_y2,
                        max(0, absolute_x1 - side_padding):absolute_x1,
                    ].reshape(-1, 3),
                    image[
                        absolute_y1:absolute_y2,
                        absolute_x2:min(width, absolute_x2 + side_padding),
                    ].reshape(-1, 3),
                )
            )
            if side_pixels.size == 0:
                continue
            background = np.array(self.background_color, dtype=np.int16)
            side_difference = np.max(
                np.abs(side_pixels.astype(np.int16) - background),
                axis=1,
            )
            if float(np.mean(side_difference <= 8)) < 0.9:
                continue
            boxes.append(
                BBox(
                    absolute_x1,
                    absolute_y1,
                    absolute_x2,
                    absolute_y2,
                )
            )
        return sorted(boxes, key=lambda bbox: bbox.y1)

    def _region(
        self,
        tile: Tile,
        index: int,
        bbox: BBox,
        side: str,
        region_type: str,
        confidence: float,
    ) -> Region:
        return Region(
            region_id=f"{tile.tile_id}:region-{index:04d}",
            tile_id=tile.tile_id,
            tile_bbox=bbox,
            source_bbox=tile.to_source_bbox(bbox),
            side=side,
            layout_role=region_type,
            detector="opencv-wechat-avatar-v2",
            confidence=confidence,
        )

    def _media_quote_bbox(
        self,
        row: np.ndarray,
        offset_x: int,
        offset_y: int,
        side: str,
        image_width: int,
    ) -> BBox | None:
        channel_spread = row.max(axis=2).astype(np.int16) - row.min(axis=2).astype(
            np.int16
        )
        intensity = row.mean(axis=2)
        background_intensity = float(np.mean(self.background_color))
        mask = (
            (channel_spread <= 12)
            & (intensity >= 175)
            & (intensity <= 225)
            & (np.abs(intensity - background_intensity) >= 12)
        ).astype(np.uint8) * 255
        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (11, 7)),
        )
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        candidates: list[tuple[int, BBox]] = []
        min_width = row.shape[1] * 0.35
        for x, y, candidate_width, candidate_height, area in stats[1:]:
            if candidate_width < min_width or candidate_height < self.min_height:
                continue
            if y < self.min_height:
                continue
            if y + candidate_height < row.shape[0] * 0.7:
                continue
            separation_top = max(0, int(y) - 10)
            if separation_top < int(y):
                gap = row[
                    separation_top:int(y),
                    int(x):int(x + candidate_width),
                ]
                background = np.array(self.background_color, dtype=np.int16)
                difference = np.max(
                    np.abs(gap.astype(np.int16) - background),
                    axis=2,
                )
                if float(np.mean(difference <= 18)) < 0.7:
                    continue
            absolute_x1 = offset_x + int(x)
            absolute_x2 = absolute_x1 + int(candidate_width)
            if side == "left" and absolute_x1 >= image_width * 0.65:
                continue
            if side == "right" and absolute_x2 <= image_width * 0.35:
                continue
            bbox = BBox(
                absolute_x1,
                offset_y + int(y),
                absolute_x2,
                offset_y + int(y + candidate_height),
            )
            candidates.append((int(area), bbox))
        return max(candidates, key=lambda candidate: candidate[0])[1] if candidates else None

    def _quote_bbox(
        self,
        row: np.ndarray,
        offset_x: int,
        offset_y: int,
        primary_bbox: BBox,
        side: str,
        image_width: int,
    ) -> BBox | None:
        local_start = max(0, primary_bbox.y2 - offset_y + 4)
        if local_start >= row.shape[0]:
            return None
        below = row[local_start:]
        channel_spread = below.max(axis=2).astype(np.int16) - below.min(axis=2).astype(
            np.int16
        )
        intensity = below.mean(axis=2)
        background_intensity = float(np.mean(self.background_color))
        mask = (
            (channel_spread <= 12)
            & (intensity >= 175)
            & (intensity <= 225)
            & (np.abs(intensity - background_intensity) >= 12)
        ).astype(np.uint8) * 255
        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (11, 7)),
        )
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        candidates: list[tuple[int, BBox]] = []
        for x, y, candidate_width, candidate_height, area in stats[1:]:
            if candidate_width < self.min_width or candidate_height < self.min_height:
                continue
            absolute_x1 = offset_x + int(x)
            absolute_x2 = absolute_x1 + int(candidate_width)
            if side == "left" and absolute_x1 >= image_width * 0.65:
                continue
            if side == "right" and absolute_x2 <= image_width * 0.35:
                continue
            bbox = BBox(
                absolute_x1,
                offset_y + local_start + int(y),
                absolute_x2,
                offset_y + local_start + int(y + candidate_height),
            )
            candidates.append((int(area), bbox))
        return max(candidates, key=lambda candidate: candidate[0])[1] if candidates else None

    def _theme_touches_avatar_side(
        self,
        bbox: BBox | None,
        side: str,
        search_x1: int,
        search_x2: int,
    ) -> bool:
        if bbox is None:
            return False
        max_gap = 24
        if side == "left":
            return bbox.x1 - search_x1 <= max_gap
        return search_x2 - bbox.x2 <= max_gap

    def _theme_bbox(
        self,
        row: np.ndarray,
        offset_x: int,
        offset_y: int,
    ) -> tuple[BBox | None, str | None]:
        candidates: list[tuple[int, BBox, str]] = []
        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (self.close_width, self.close_height),
        )
        for side, color, tolerance in (
            ("left", (255, 255, 255), self.white_tolerance),
            ("right", (105, 236, 149), self.color_tolerance),
        ):
            target = np.array(color, dtype=np.int16)
            lower = np.clip(target - tolerance, 0, 255).astype(np.uint8)
            upper = np.clip(target + tolerance, 0, 255).astype(np.uint8)
            mask = cv2.inRange(row, lower, upper)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            if side == "right":
                mask = cv2.dilate(mask, np.ones((3, 3), dtype=np.uint8))
            _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
            for x, y, candidate_width, candidate_height, area in stats[1:]:
                if candidate_width < self.min_width or candidate_height < self.min_height:
                    continue
                bbox = BBox(
                    offset_x + int(x),
                    offset_y + int(y),
                    offset_x + int(x + candidate_width),
                    offset_y + int(y + candidate_height),
                )
                candidates.append((int(area), bbox, side))
        if not candidates:
            return None, None
        _, bbox, side = max(candidates, key=lambda candidate: candidate[0])
        return bbox, side

    def _tailed_white_bbox(
        self,
        row: np.ndarray,
        offset_x: int,
        offset_y: int,
        side: str,
    ) -> BBox | None:
        if side != "right" or row.size == 0:
            return None
        mask = cv2.inRange(
            row,
            np.array((247, 247, 247), dtype=np.uint8),
            np.array((255, 255, 255), dtype=np.uint8),
        )
        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (9, 5)),
        )
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        candidates: list[tuple[int, BBox]] = []
        for label, (x, y, width, height, area) in enumerate(stats[1:], start=1):
            if width < self.min_width or height < self.min_height * 2:
                continue
            component = labels == label
            right_edges: list[int] = []
            for component_row in component:
                columns = np.flatnonzero(component_row)
                if columns.size:
                    right_edges.append(int(columns[-1]))
            if not right_edges:
                continue
            typical_edge = float(np.median(right_edges))
            tip_edge = max(right_edges)
            tip_rows = sum(edge >= typical_edge + 5 for edge in right_edges)
            if tip_edge - typical_edge < 5 or tip_rows > max(24, height * 0.35):
                continue
            if row.shape[1] - (x + width) > 24:
                continue
            bbox = BBox(
                offset_x + int(x),
                offset_y + int(y),
                offset_x + int(x + width),
                offset_y + int(y + height),
            )
            candidates.append((int(area), bbox))
        return max(candidates, key=lambda candidate: candidate[0])[1] if candidates else None

    def _theme_is_inside_media(
        self,
        row: np.ndarray,
        theme_bbox: BBox | None,
        media_bbox: BBox | None,
        offset_x: int,
        offset_y: int,
    ) -> bool:
        if theme_bbox is None or media_bbox is None:
            return False
        height_ratio = media_bbox.height / max(1, theme_bbox.height)
        if (
            media_bbox.x1 > theme_bbox.x1 + 12
            or media_bbox.x2 < theme_bbox.x2 - 12
            or height_ratio < 1.45
            or media_bbox.y2 - theme_bbox.y2 < 24
        ):
            return False

        local_y = theme_bbox.y2 - offset_y
        local_x1 = max(0, theme_bbox.x1 - offset_x)
        local_x2 = min(row.shape[1], theme_bbox.x2 - offset_x)
        probe = row[local_y:min(row.shape[0], local_y + 12), local_x1:local_x2]
        if probe.size == 0:
            return False
        background = np.array(self.background_color, dtype=np.int16)
        difference = np.max(np.abs(probe.astype(np.int16) - background), axis=2)
        return float(np.mean(difference > 18)) >= 0.55

    def _foreground_bbox(
        self,
        row: np.ndarray,
        offset_x: int,
        offset_y: int,
    ) -> BBox | None:
        background = np.array(self.background_color, dtype=np.int16)
        difference = np.max(np.abs(row.astype(np.int16) - background), axis=2)
        color_mask = (difference > 18).astype(np.uint8) * 255
        gray = cv2.cvtColor(row, cv2.COLOR_BGR2GRAY)
        edge_mask = cv2.Canny(gray, 10, 35)
        edge_mask = cv2.dilate(
            edge_mask,
            cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
        )
        mask = cv2.bitwise_or(color_mask, edge_mask)
        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)),
        )
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        boxes = []
        for x, y, candidate_width, candidate_height, area in stats[1:]:
            if area < 120 or candidate_width < 12 or candidate_height < 12:
                continue
            boxes.append((int(x), int(y), int(candidate_width), int(candidate_height)))
        if not boxes:
            return None
        x1 = min(box[0] for box in boxes)
        y1 = min(box[1] for box in boxes)
        x2 = max(box[0] + box[2] for box in boxes)
        y2 = max(box[1] + box[3] for box in boxes)
        return BBox(offset_x + x1, offset_y + y1, offset_x + x2, offset_y + y2)

    def _detect_theme_bubbles(self, image: np.ndarray, tile: Tile) -> list[Region]:
        height, _ = image.shape[:2]
        content_top, content_bottom = self._content_bounds(height, tile)
        bbox, _ = self._theme_bbox(image[content_top:content_bottom], 0, content_top)
        if bbox is None:
            return []

        # Preserve the original component-level behavior for inputs without
        # a reliable avatar sequence.
        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (self.close_width, self.close_height),
        )
        candidates: list[tuple[int, int, BBox, str, float]] = []
        for side, color, tolerance in (
            ("left", (255, 255, 255), self.white_tolerance),
            ("right", (105, 236, 149), self.color_tolerance),
        ):
            target = np.array(color, dtype=np.int16)
            lower = np.clip(target - tolerance, 0, 255).astype(np.uint8)
            upper = np.clip(target + tolerance, 0, 255).astype(np.uint8)
            mask = cv2.inRange(image, lower, upper)
            mask[:content_top, :] = 0
            mask[content_bottom:, :] = 0
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            if side == "right":
                mask = cv2.dilate(mask, np.ones((3, 3), dtype=np.uint8))
            _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
            for x, y, candidate_width, candidate_height, area in stats[1:]:
                if candidate_width < self.min_width or candidate_height < self.min_height:
                    continue
                if (
                    candidate_width <= self.avatar_max_width
                    and candidate_height <= self.avatar_max_height
                    and abs(candidate_width - candidate_height)
                    <= min(candidate_width, candidate_height) * 0.2
                ):
                    continue
                candidate_bbox = BBox(
                    int(x),
                    int(y),
                    int(x + candidate_width),
                    int(y + candidate_height),
                )
                fill_ratio = int(area) / (candidate_width * candidate_height)
                candidates.append((int(y), int(x), candidate_bbox, side, fill_ratio))

        candidates.sort(key=lambda candidate: (candidate[0], candidate[1]))
        return [
            Region(
                region_id=f"{tile.tile_id}:region-{index:04d}",
                tile_id=tile.tile_id,
                tile_bbox=candidate[2],
                source_bbox=tile.to_source_bbox(candidate[2]),
                side=candidate[3],
                layout_role="primary",
                detector="opencv-wechat-theme-v1",
                confidence=candidate[4],
            )
            for index, candidate in enumerate(candidates)
        ]

    def _content_bounds(self, height: int, tile: Tile) -> tuple[int, int]:
        content_top = min(
            self.top_exclusion if tile.source_bbox.y1 == 0 else 0,
            height,
        )
        content_bottom = max(content_top, height - self.bottom_exclusion)
        return content_top, content_bottom
