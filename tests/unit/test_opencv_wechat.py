from pathlib import Path

import cv2
import numpy as np

from chat_parser.domain.models import BBox, Tile
from chat_parser.layout.opencv_wechat import OpenCvWeChatDetector


def test_detector_default_excludes_top_notification_banner(tmp_path):
    image = np.full((700, 300, 3), (237, 237, 237), dtype=np.uint8)
    cv2.rectangle(image, (20, 160), (280, 300), (255, 255, 255), -1)
    cv2.rectangle(image, (35, 400), (175, 465), (255, 255, 255), -1)
    path = tmp_path / "tile.jpg"
    cv2.imwrite(str(path), image)
    tile = Tile(
        tile_id="chat.jpg:y0-700",
        source_path="chat.jpg",
        source_bbox=BBox(0, 0, 300, 700),
        overlap_before=0,
        overlap_after=0,
    )

    regions = OpenCvWeChatDetector(auto_scale=False).detect(path, tile)

    assert [region.tile_bbox.y1 for region in regions] == [400]


def test_detector_finds_theme_bubbles_and_excludes_avatar_and_input_bar(tmp_path):
    image = np.full((400, 300, 3), (237, 237, 237), dtype=np.uint8)
    # OpenCV uses BGR. These are white left and WeChat-green right bubbles.
    cv2.rectangle(image, (35, 60), (175, 125), (255, 255, 255), -1)
    cv2.rectangle(image, (115, 170), (270, 245), (105, 236, 149), -1)
    # Simulate text holes that should be closed into their parent bubbles.
    cv2.rectangle(image, (65, 80), (145, 86), (26, 26, 26), -1)
    cv2.rectangle(image, (145, 195), (240, 202), (26, 26, 26), -1)
    # Avatar-sized white square and bottom input bar must not become messages.
    cv2.rectangle(image, (5, 280), (45, 320), (255, 255, 255), -1)
    cv2.rectangle(image, (20, 350), (280, 390), (255, 255, 255), -1)
    path = tmp_path / "tile.jpg"
    cv2.imwrite(str(path), image)
    tile = Tile(
        tile_id="chat.jpg:y1000-1400",
        source_path="chat.jpg",
        source_bbox=BBox(0, 1000, 300, 1400),
        overlap_before=20,
        overlap_after=20,
    )

    regions = OpenCvWeChatDetector(
        top_exclusion=0,
        bottom_exclusion=60,
        min_width=60,
        min_height=25,
        avatar_max_width=50,
        avatar_max_height=50,
        auto_scale=False,
    ).detect(path, tile)

    assert [(region.side, region.layout_role) for region in regions] == [
        ("left", "primary"),
        ("right", "primary"),
    ]
    assert regions[0].source_bbox.y1 == 1060
    assert regions[1].source_bbox.y1 == 1170
    assert all(region.detector == "opencv-wechat-theme-v1" for region in regions)


def test_detector_uses_avatar_rows_to_find_bubbles_and_standalone_media(tmp_path):
    image = np.full((620, 600, 3), (237, 237, 237), dtype=np.uint8)
    # Patterned edge squares model avatars without depending on their exact artwork.
    cv2.rectangle(image, (18, 70), (72, 124), (40, 80, 180), -1)
    cv2.circle(image, (45, 97), 16, (220, 180, 80), -1)
    cv2.rectangle(image, (528, 200), (582, 254), (80, 40, 160), -1)
    cv2.circle(image, (555, 227), 16, (40, 180, 220), -1)
    cv2.rectangle(image, (18, 350), (72, 404), (40, 80, 180), -1)
    cv2.circle(image, (45, 377), 16, (220, 180, 80), -1)

    # Left text bubble, right standalone media, then a left sticker without a bubble.
    cv2.rectangle(image, (92, 70), (310, 132), (255, 255, 255), -1)
    cv2.rectangle(image, (330, 200), (508, 330), (30, 120, 210), -1)
    cv2.circle(image, (145, 385), 42, (30, 30, 30), -1)
    cv2.circle(image, (145, 385), 22, (90, 210, 240), -1)
    # A centered timestamp row is emitted separately and splits message rows.
    cv2.rectangle(image, (259, 150), (341, 173), (170, 170, 170), -1)

    path = tmp_path / "tile.jpg"
    cv2.imwrite(str(path), image)
    tile = Tile(
        tile_id="chat.jpg:y0-620",
        source_path="chat.jpg",
        source_bbox=BBox(0, 0, 600, 620),
        overlap_before=0,
        overlap_after=0,
    )

    regions = OpenCvWeChatDetector(
        top_exclusion=0,
        bottom_exclusion=0,
        min_width=20,
        min_height=20,
        auto_scale=False,
    ).detect(path, tile)

    assert [(region.side, region.layout_role) for region in regions] == [
        ("left", "primary"),
        ("system", "time"),
        ("right", "media"),
        ("left", "media"),
    ]
    assert regions[0].tile_bbox.x1 <= 92
    assert regions[0].tile_bbox.x2 >= 311
    assert regions[0].tile_bbox.y1 <= 70
    assert regions[0].tile_bbox.y2 >= 133
    assert regions[1].tile_bbox == BBox(259, 150, 342, 174)
    assert regions[2].tile_bbox.x1 <= 330
    assert regions[2].tile_bbox.x2 >= 509
    assert regions[2].tile_bbox.y1 <= 200
    assert regions[2].tile_bbox.y2 >= 331
    assert regions[3].tile_bbox.x1 <= 103
    assert regions[3].tile_bbox.x2 >= 188
    assert all(region.detector == "opencv-wechat-avatar-v2" for region in regions)


def test_detector_does_not_treat_theme_colored_patch_inside_sticker_as_bubble(tmp_path):
    image = np.full((420, 600, 3), (237, 237, 237), dtype=np.uint8)
    for top in (50, 300):
        cv2.rectangle(image, (18, top), (72, top + 54), (40, 80, 180), -1)
        cv2.circle(image, (45, top + 27), 16, (220, 180, 80), -1)

    # Standalone sticker: colored backing with a large white patch inside it.
    cv2.rectangle(image, (92, 50), (360, 270), (190, 225, 190), -1)
    cv2.ellipse(image, (250, 130), (70, 55), 0, 0, 360, (255, 255, 255), -1)
    cv2.rectangle(image, (92, 300), (260, 362), (255, 255, 255), -1)

    path = tmp_path / "sticker-tile.jpg"
    cv2.imwrite(str(path), image)
    tile = Tile(
        tile_id="chat.jpg:y0-420",
        source_path="chat.jpg",
        source_bbox=BBox(0, 0, 600, 420),
        overlap_before=0,
        overlap_after=0,
    )

    regions = OpenCvWeChatDetector(
        top_exclusion=0,
        bottom_exclusion=0,
        min_width=20,
        min_height=20,
        auto_scale=False,
    ).detect(path, tile)

    assert [(region.side, region.layout_role) for region in regions] == [
        ("left", "media"),
        ("left", "primary"),
    ]
    assert regions[0].tile_bbox.x1 <= 92
    assert regions[0].tile_bbox.x2 >= 361
    assert regions[0].tile_bbox.y2 >= 271


def test_detector_splits_media_and_gray_quote_in_one_avatar_row(tmp_path):
    image = np.full((460, 600, 3), (237, 237, 237), dtype=np.uint8)
    for top in (50, 350):
        cv2.rectangle(image, (18, top), (72, top + 54), (40, 80, 180), -1)
        cv2.circle(image, (45, top + 27), 16, (220, 180, 80), -1)

    cv2.rectangle(image, (92, 50), (300, 250), (190, 225, 190), -1)
    cv2.circle(image, (195, 140), 60, (250, 245, 235), -1)
    cv2.rectangle(image, (92, 270), (430, 330), (210, 210, 210), -1)
    cv2.rectangle(image, (110, 288), (390, 298), (80, 80, 80), -1)
    cv2.rectangle(image, (92, 350), (260, 412), (255, 255, 255), -1)

    path = tmp_path / "media-quote-tile.jpg"
    cv2.imwrite(str(path), image)
    tile = Tile(
        tile_id="chat.jpg:y0-460",
        source_path="chat.jpg",
        source_bbox=BBox(0, 0, 600, 460),
        overlap_before=0,
        overlap_after=0,
    )

    regions = OpenCvWeChatDetector(
        top_exclusion=0,
        bottom_exclusion=0,
        min_width=20,
        min_height=20,
        auto_scale=False,
    ).detect(path, tile)

    assert [(region.side, region.layout_role) for region in regions] == [
        ("left", "media"),
        ("left", "quote"),
        ("left", "primary"),
    ]
    assert regions[0].tile_bbox.y2 < regions[1].tile_bbox.y1
    assert regions[1].tile_bbox.y1 <= 270
    assert regions[1].tile_bbox.y2 >= 331


def test_detector_splits_primary_bubble_and_gray_quote_in_one_avatar_row(tmp_path):
    image = np.full((360, 600, 3), (237, 237, 237), dtype=np.uint8)
    # Two avatar rows are required to establish row boundaries.
    for top in (50, 260):
        cv2.rectangle(image, (528, top), (582, top + 54), (80, 40, 160), -1)
        cv2.circle(image, (555, top + 27), 16, (40, 180, 220), -1)

    # Main outgoing green bubble and its lower gray quoted-reply bubble.
    cv2.rectangle(image, (300, 50), (508, 112), (105, 236, 149), -1)
    cv2.rectangle(image, (330, 124), (508, 196), (210, 210, 210), -1)
    cv2.rectangle(image, (345, 140), (490, 147), (90, 90, 90), -1)
    # Next row provides the boundary and a normal green bubble.
    cv2.rectangle(image, (350, 260), (508, 322), (105, 236, 149), -1)

    path = tmp_path / "tile.jpg"
    cv2.imwrite(str(path), image)
    tile = Tile(
        tile_id="chat.jpg:y0-360",
        source_path="chat.jpg",
        source_bbox=BBox(0, 0, 600, 360),
        overlap_before=0,
        overlap_after=0,
    )

    regions = OpenCvWeChatDetector(
        top_exclusion=0,
        bottom_exclusion=0,
        min_width=20,
        min_height=20,
    ).detect(path, tile)

    assert [(region.side, region.layout_role) for region in regions] == [
        ("right", "primary"),
        ("right", "quote"),
        ("right", "primary"),
    ]
    assert regions[0].tile_bbox.y2 <= regions[1].tile_bbox.y1
    assert regions[1].tile_bbox.y1 <= 124
    assert regions[1].tile_bbox.y2 >= 197


def test_avatar_row_cannot_contain_a_time_separator(tmp_path):
    image = np.full((360, 600, 3), (237, 237, 237), dtype=np.uint8)
    for top in (50, 260):
        cv2.rectangle(image, (18, top), (72, top + 54), (40, 80, 180), -1)
        cv2.circle(image, (45, top + 27), 16, (220, 180, 80), -1)

    cv2.rectangle(image, (92, 50), (430, 220), (255, 255, 255), -1)
    # This looks like centered gray time text by color and geometry. It is below
    # the avatar bottom but still inside the avatar-owned message bubble.
    cv2.rectangle(image, (260, 140), (340, 148), (170, 170, 170), -1)
    cv2.rectangle(image, (92, 260), (260, 322), (255, 255, 255), -1)

    path = tmp_path / "avatar-row-with-gray-content.jpg"
    cv2.imwrite(str(path), image)
    tile = Tile("chat.jpg:y0-360", "chat.jpg", BBox(0, 0, 600, 360), 0, 0)

    regions = OpenCvWeChatDetector(
        top_exclusion=0,
        bottom_exclusion=0,
        min_width=20,
        min_height=20,
        auto_scale=False,
    ).detect(path, tile)

    assert [(region.side, region.layout_role) for region in regions] == [
        ("left", "primary"),
        ("left", "primary"),
    ]
    assert regions[0].tile_bbox.y2 >= 221


def test_primary_bbox_is_never_shorter_than_its_avatar(tmp_path):
    image = np.full((260, 600, 3), (237, 237, 237), dtype=np.uint8)
    for top in (50, 180):
        cv2.rectangle(image, (18, top), (72, top + 54), (40, 80, 180), -1)
        cv2.circle(image, (45, top + 27), 16, (220, 180, 80), -1)

    # The visible bubble is one pixel shorter than the avatar at both edges.
    cv2.rectangle(image, (92, 51), (310, 103), (255, 255, 255), -1)
    cv2.rectangle(image, (92, 180), (260, 242), (255, 255, 255), -1)

    path = tmp_path / "short-bubble.jpg"
    cv2.imwrite(str(path), image)
    tile = Tile("chat.jpg:y0-260", "chat.jpg", BBox(0, 0, 600, 260), 0, 0)

    regions = OpenCvWeChatDetector(
        top_exclusion=0,
        bottom_exclusion=0,
        min_width=20,
        min_height=20,
        auto_scale=False,
    ).detect(path, tile)

    assert regions[0].layout_role == "primary"
    assert regions[0].tile_bbox.height >= 55
    assert regions[0].tile_bbox.y1 <= 50


def test_detector_auto_scales_and_estimates_light_background(tmp_path):
    image = np.full((620, 600, 3), (210, 210, 210), dtype=np.uint8)
    cv2.rectangle(image, (18, 70), (72, 124), (40, 80, 180), -1)
    cv2.circle(image, (45, 97), 16, (220, 180, 80), -1)
    cv2.rectangle(image, (528, 200), (582, 254), (80, 40, 160), -1)
    cv2.circle(image, (555, 227), 16, (40, 180, 220), -1)
    cv2.rectangle(image, (18, 350), (72, 404), (40, 80, 180), -1)
    cv2.circle(image, (45, 377), 16, (220, 180, 80), -1)
    cv2.rectangle(image, (92, 70), (310, 132), (255, 255, 255), -1)
    cv2.rectangle(image, (330, 200), (508, 330), (30, 120, 210), -1)
    cv2.circle(image, (145, 385), 42, (30, 30, 30), -1)
    cv2.circle(image, (145, 385), 22, (90, 210, 240), -1)
    cv2.rectangle(image, (259, 150), (341, 173), (170, 170, 170), -1)
    image = cv2.resize(image, (300, 310), interpolation=cv2.INTER_AREA)

    path = tmp_path / "scaled-tile.jpg"
    cv2.imwrite(str(path), image)
    tile = Tile(
        tile_id="chat.jpg:y0-310",
        source_path="chat.jpg",
        source_bbox=BBox(0, 0, 300, 310),
        overlap_before=0,
        overlap_after=0,
    )

    regions = OpenCvWeChatDetector(
        top_exclusion=0,
        bottom_exclusion=0,
        reference_width=600,
        auto_scale=True,
        auto_background=True,
    ).detect(path, tile)

    assert [(region.side, region.layout_role) for region in regions] == [
        ("left", "primary"),
        ("system", "time"),
        ("right", "media"),
        ("left", "media"),
    ]
    assert regions[2].tile_bbox.width < 110


def test_detector_uses_edges_to_keep_low_contrast_media_envelope(tmp_path):
    image = np.full((420, 600, 3), (237, 237, 237), dtype=np.uint8)
    for top in (50, 300):
        cv2.rectangle(image, (18, top), (72, top + 54), (40, 80, 180), -1)
        cv2.circle(image, (45, top + 27), 16, (220, 180, 80), -1)

    # The media backing differs from chat gray by less than the old threshold.
    cv2.rectangle(image, (92, 50), (330, 250), (225, 225, 225), -1)
    cv2.circle(image, (210, 145), 30, (90, 90, 90), 5)
    cv2.rectangle(image, (92, 300), (260, 362), (255, 255, 255), -1)

    path = tmp_path / "low-contrast-media.jpg"
    cv2.imwrite(str(path), image)
    tile = Tile("chat.jpg:y0-420", "chat.jpg", BBox(0, 0, 600, 420), 0, 0)

    regions = OpenCvWeChatDetector(
        top_exclusion=0,
        bottom_exclusion=0,
        min_width=20,
        min_height=20,
        auto_scale=False,
    ).detect(path, tile)

    assert regions[0].layout_role == "media"
    assert regions[0].tile_bbox.x1 <= 94
    assert regions[0].tile_bbox.x2 >= 329
    assert regions[0].tile_bbox.y2 >= 249


def test_detector_keeps_gray_sticker_when_quote_has_no_primary_above(tmp_path):
    image = np.full((440, 600, 3), (237, 237, 237), dtype=np.uint8)
    for top in (50, 340):
        cv2.rectangle(image, (18, top), (72, top + 54), (40, 80, 180), -1)
        cv2.circle(image, (45, top + 27), 16, (220, 180, 80), -1)

    # A low-saturation sticker resembles a quote candidate, but starts too close
    # to the avatar top to have a valid primary message above it.
    cv2.ellipse(image, (220, 190), (125, 105), 0, 0, 360, (210, 210, 210), -1)
    cv2.circle(image, (180, 170), 12, (70, 70, 70), -1)
    cv2.circle(image, (260, 170), 12, (70, 70, 70), -1)
    cv2.rectangle(image, (175, 230), (265, 239), (90, 90, 90), -1)
    cv2.rectangle(image, (92, 340), (260, 402), (255, 255, 255), -1)

    path = tmp_path / "gray-sticker.jpg"
    cv2.imwrite(str(path), image)
    tile = Tile("chat.jpg:y0-440", "chat.jpg", BBox(0, 0, 600, 440), 0, 0)

    regions = OpenCvWeChatDetector(
        top_exclusion=0,
        bottom_exclusion=0,
        min_width=20,
        min_height=20,
        auto_scale=False,
    ).detect(path, tile)

    first_row = [region for region in regions if region.tile_bbox.y1 < 330]
    assert [(region.side, region.layout_role) for region in first_row] == [
        ("left", "media")
    ]
    assert first_row[0].tile_bbox.height >= 200


def test_detector_keeps_image_with_internal_white_and_gray_panels_as_media(tmp_path):
    image = np.full((500, 600, 3), (237, 237, 237), dtype=np.uint8)
    for top in (50, 410):
        cv2.rectangle(image, (18, top), (72, top + 54), (40, 80, 180), -1)
        cv2.circle(image, (45, top + 27), 16, (220, 180, 80), -1)

    # One image whose internal UI resembles a white bubble plus a gray quote.
    cv2.rectangle(image, (92, 50), (470, 380), (70, 130, 190), -1)
    cv2.rectangle(image, (92, 50), (470, 125), (255, 255, 255), -1)
    cv2.rectangle(image, (92, 300), (470, 380), (210, 210, 210), -1)
    cv2.circle(image, (280, 215), 60, (30, 90, 160), -1)
    cv2.rectangle(image, (92, 410), (260, 472), (255, 255, 255), -1)

    path = tmp_path / "image-with-panels.jpg"
    cv2.imwrite(str(path), image)
    tile = Tile("chat.jpg:y0-500", "chat.jpg", BBox(0, 0, 600, 500), 0, 0)

    regions = OpenCvWeChatDetector(
        top_exclusion=0,
        bottom_exclusion=0,
        min_width=20,
        min_height=20,
        auto_scale=False,
    ).detect(path, tile)

    first_row = [region for region in regions if region.tile_bbox.y1 < 400]
    assert [(region.side, region.layout_role) for region in first_row] == [
        ("left", "media")
    ]
    assert first_row[0].tile_bbox.x1 <= 92
    assert first_row[0].tile_bbox.x2 >= 471
    assert first_row[0].tile_bbox.y2 >= 381


def test_detector_keeps_right_tailed_share_card_as_one_text_region(tmp_path):
    image = np.full((480, 600, 3), (237, 237, 237), dtype=np.uint8)
    for top in (50, 390):
        cv2.rectangle(image, (528, top), (582, top + 54), (80, 40, 160), -1)
        cv2.circle(image, (555, top + 27), 16, (40, 180, 220), -1)

    # Large white share card with a right-facing tail and internal gray metadata.
    card = np.array(
        [[180, 50], [508, 50], [508, 68], [522, 78], [508, 88], [508, 330], [180, 330]],
        np.int32,
    )
    cv2.fillPoly(image, [card], (255, 255, 255))
    cv2.rectangle(image, (205, 250), (480, 310), (205, 205, 205), -1)
    cv2.rectangle(image, (230, 270), (450, 278), (145, 145, 145), -1)
    cv2.rectangle(image, (350, 390), (508, 452), (105, 236, 149), -1)

    path = tmp_path / "right-share-card.jpg"
    cv2.imwrite(str(path), image)
    tile = Tile("chat.jpg:y0-480", "chat.jpg", BBox(0, 0, 600, 480), 0, 0)

    regions = OpenCvWeChatDetector(
        top_exclusion=0,
        bottom_exclusion=0,
        min_width=20,
        min_height=20,
        auto_scale=False,
    ).detect(path, tile)

    first_row = [region for region in regions if region.tile_bbox.y1 < 380]
    assert [(region.side, region.layout_role) for region in first_row] == [
        ("right", "primary")
    ]
    assert first_row[0].tile_bbox.x1 <= 180
    assert first_row[0].tile_bbox.x2 >= 521
    assert first_row[0].tile_bbox.y2 >= 330
