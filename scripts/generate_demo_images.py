"""Generate the deterministic, offline demo images (design spec section 8.1/9.1).

The assets are hand-drawn with Pillow primitives only -- no network, no external
fonts, no third-party assets.  Every run produces byte-identical PNGs and the
same ``manifest.json`` so the committed demo images can be reproduced with::

    .venv/Scripts/python.exe scripts/generate_demo_images.py

The generator writes 18 item images (one per curated found item in
``data/demo_seed.json``) plus 4 frontend upload-test images (2 matching and 2
mismatching queries).  Text rendered into the images is ASCII because Pillow's
built-in Aileron font has no CJK glyphs; the Chinese attributes stay in the
manifest and in ``demo_seed.json``.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from itertools import cycle
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEMO_SEED_PATH = PROJECT_ROOT / "data" / "demo_seed.json"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "demo_images"
MANIFEST_NAME = "manifest.json"

SEED = 20261130
IMAGE_SIZE = (640, 480)
IMAGE_WIDTH, IMAGE_HEIGHT = IMAGE_SIZE
CAPTION_TOP = 416

# The curated 18 found items: (uuid, visual silhouette, marking kind).  The
# ordering is the source of the stable ``item_01.png`` ... ``item_18.png`` names.
DEMO_IMAGE_ITEMS: tuple[tuple[str, str, str], ...] = (
    ("9acb55a9-8055-5430-a999-e46e328a3e78", "backpack", "doll"),
    ("62fd58bc-e57a-5a61-9838-fc90f47cbabf", "backpack", "red-cord"),
    ("5261b37a-8c86-5098-87fa-0b41258df1df", "hoodie", "note"),
    ("61d69d7c-46de-5152-b746-a3340c3b03fc", "cap", "badge"),
    ("0faf1991-db4c-5fde-a1e4-ed69f3d87d16", "hoodie", "hole"),
    ("2bc8e0da-5212-59ff-8dfb-7f650399de6b", "cable", "plug-sticker"),
    ("f7a19602-b5f4-51e9-be09-6404c9424f2a", "mouse", "star"),
    ("13051de6-2310-52ef-a1e5-7b5dfee0f8c4", "cable", "plug-sticker"),
    ("7eec8457-7516-5ff1-ab73-82b2ac8f1f3b", "mouse", "star"),
    ("2b69c209-7549-5fd5-9d8a-6c4d55eb404e", "usb", "initials"),
    ("87004686-5ea3-59d9-b6f1-f0f741a95e7e", "book", "cat"),
    ("5221409a-a0d1-50f9-be9c-9b23b7f5ede6", "book", "bookmark"),
    ("19a94cdb-78f9-5401-912b-650c919f6fb2", "usb", "initials"),
    ("30209d42-d4ec-59dc-bfbf-6648d61be3dd", "umbrella", "number"),
    ("d9627aad-84e0-5938-91b0-c985c67f2269", "glasses", "letters"),
    ("5e03e967-78a9-5641-9643-93c3bd9ae17c", "thermos", "cat"),
    ("e175db33-d9e1-5af4-a380-91ee5eaa6a9d", "keys", "badge"),
    ("c33550bf-7131-5357-a593-cd53ac829c90", "card", "star"),
)

# The 4 frontend upload-test images.  ``related`` points at the curated item a
# backend match/no-match run is expected to find (or explicitly reject).
QUERY_IMAGE_SPECS: tuple[dict[str, Any], ...] = (
    {
        "query_id": "query_match_01",
        "filename": "query_match_01.png",
        "kind": "query_match",
        "related_item_index": 7,  # item_07: black Logitech M185 + gold star
        "color_override": None,
        "marking_override": None,
        "sticker_override": None,
        "difference": None,
    },
    {
        "query_id": "query_match_02",
        "filename": "query_match_02.png",
        "kind": "query_match",
        "related_item_index": 11,  # item_11: green textbook + cat doodle
        "color_override": None,
        "marking_override": None,
        "sticker_override": None,
        "difference": None,
    },
    {
        "query_id": "query_mismatch_01",
        "filename": "query_mismatch_01.png",
        "kind": "query_mismatch",
        "related_item_index": 7,
        "color_override": "白色",
        "marking_override": "x-sticker",
        "sticker_override": "RED X STICKER BY WHEEL",
        "difference": (
            "白色机身 + 红色 X 贴纸，区别于 item_07 的黑色机身 + 金色星星贴纸"
        ),
    },
    {
        "query_id": "query_mismatch_02",
        "filename": "query_mismatch_02.png",
        "kind": "query_mismatch",
        "related_item_index": 8,  # item_08: white UGREEN Type-C + small sticker
        "color_override": "白色",
        "marking_override": "stripe-sticker",
        "sticker_override": "RED STRIPE STICKER ON PLUG",
        "difference": "红色斜条纹贴纸，区别于 item_08 的黄色小圆贴纸",
    },
)

FEATURE_CAPTIONS: dict[str, str] = {
    "肩带上挂着小玩偶": "DOLL CHARM ON STRAP",
    "拉链头系着红绳": "RED CORD ON ZIPPER",
    "口袋里有一张手写便条": "HANDWRITTEN NOTE IN POCKET",
    "帽后别着一枚小徽章": "BADGE PINNED ON BACK",
    "袖口有一处小破洞": "SMALL HOLE AT CUFF",
    "接头处贴着小贴纸": "SMALL YELLOW STICKER ON PLUG",
    "滚轮旁贴着一颗小星星": "GOLD STAR STICKER BY WHEEL",
    "外壳上刻着名字缩写": "INITIALS ENGRAVED ON CASE",
    "扉页画着一只简笔画小猫": "CAT DOODLE ON FLYLEAF",
    "书页里夹着一张书签": "BOOKMARK BETWEEN PAGES",
    "伞骨内侧写着数字": "NUMBER WRITTEN INSIDE RIB",
    "镜腿内侧刻着两个字母": "TWO LETTERS ENGRAVED ON TEMPLE",
    "杯身印着一只小猫": "CAT PRINT ON BODY",
    "钥匙扣上挂着一枚旧校徽": "OLD SCHOOL BADGE ON KEYRING",
    "卡套上贴着一张星星贴纸": "STAR STICKER ON CARD HOLDER",
}

BRAND_LABELS = {
    "绿联": "UGREEN",
    "罗技": "Logitech",
    "闪迪": "SanDisk",
    "倍思": "Baseus",
    "卡西欧": "Casio",
    "尤尼克斯": "Yonex",
    "索尼": "SONY",
    "AirPods": "AirPods",
    "iPad": "iPad",
    "MacBook": "MacBook",
}

TYPE_LABELS = {
    "backpack": "BACKPACK",
    "hoodie": "HOODIE",
    "cap": "CAP",
    "mouse": "MOUSE",
    "cable": "TYPE-C CABLE",
    "usb": "USB DRIVE",
    "book": "TEXTBOOK",
    "umbrella": "UMBRELLA",
    "glasses": "GLASSES",
    "thermos": "THERMOS",
    "keys": "KEYRING",
    "card": "CAMPUS CARD",
}

COLOR_LABELS = {
    "黑色": "BLACK",
    "白色": "WHITE",
    "灰色": "GRAY",
    "银色": "SILVER",
    "蓝色": "BLUE",
    "绿色": "GREEN",
    "红色": "RED",
}

COLOR_RGB = {
    "黑色": (42, 44, 50),
    "白色": (246, 246, 242),
    "灰色": (155, 158, 166),
    "银色": (196, 201, 210),
    "蓝色": (52, 101, 182),
    "绿色": (47, 137, 87),
    "红色": (188, 58, 58),
}

CATEGORY_LABELS = {
    "电子数码": "ELECTRONICS",
    "数码配件": "DIGITAL ACCESSORY",
    "证件卡片": "CARD & ID",
    "学习用品": "STUDY SUPPLY",
    "服饰箱包": "BAGS & APPAREL",
    "生活用品": "DAILY ITEM",
    "运动器材": "SPORTS GEAR",
    "其他": "OTHER",
}

CATEGORY_BG = {
    "电子数码": (226, 236, 250),
    "数码配件": (228, 241, 236),
    "证件卡片": (235, 237, 249),
    "学习用品": (238, 246, 230),
    "服饰箱包": (249, 238, 227),
    "生活用品": (247, 232, 240),
    "运动器材": (232, 244, 238),
    "其他": (241, 241, 239),
}

CATEGORY_ACCENT = {
    "电子数码": (73, 116, 190),
    "数码配件": (47, 143, 117),
    "证件卡片": (101, 96, 178),
    "学习用品": (98, 155, 70),
    "服饰箱包": (193, 118, 74),
    "生活用品": (185, 82, 132),
    "运动器材": (60, 145, 112),
    "其他": (130, 130, 128),
}

INK = (38, 41, 48)
MUTED = (112, 117, 127)
CARD = (250, 250, 248)
GOLD = (246, 190, 55)
RED = (207, 56, 56)
GREEN = (53, 154, 102)

_FONT_CACHE: dict[int, ImageFont.ImageFont] = {}


def _font(size: int) -> ImageFont.ImageFont:
    if size not in _FONT_CACHE:
        _FONT_CACHE[size] = ImageFont.load_default(size=size)
    return _FONT_CACHE[size]


def _clamp(value: float) -> int:
    return max(0, min(255, int(round(value))))


def _shade(rgb: tuple[int, int, int], delta: int) -> tuple[int, int, int]:
    return tuple(_clamp(channel + delta) for channel in rgb)  # type: ignore[return-value]


def _contrast_text(rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    luminance = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
    return (34, 37, 44) if luminance > 150 else (250, 250, 247)


def _text_width(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> int:
    return int(round(draw.textlength(text, font=font)))


def _draw_fitted(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    max_width: int,
    sizes: tuple[int, ...],
    fill: tuple[int, int, int],
) -> ImageFont.ImageFont:
    """Draw the largest font that fits; truncate with ``...`` as a last resort."""
    font = _font(sizes[-1])
    for size in sizes:
        candidate = _font(size)
        if _text_width(draw, text, candidate) <= max_width:
            font = candidate
            break
    else:
        while len(text) > 3 and _text_width(draw, text + "...", font) > max_width:
            text = text[:-1]
        text = text.rstrip() + "..."
    draw.text(xy, text, font=font, fill=fill)
    return font


def _wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont,
    max_width: int,
    max_lines: int = 3,
) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = word if not current else f"{current} {word}"
        if _text_width(draw, candidate, font) <= max_width:
            current = candidate
            continue
        if current:
            lines.append(current)
        current = word
        if len(lines) == max_lines:
            break
    if current and len(lines) < max_lines:
        lines.append(current)
    if not lines:
        lines = [text]
    return lines


def _draw_wrapped(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    max_width: int,
    max_height: int,
    sizes: tuple[int, ...],
    fill: tuple[int, int, int],
) -> None:
    """Draw wrapped text, shrinking the font until it fits height."""
    chosen: tuple[ImageFont.ImageFont, list[str], int] | None = None
    for size in sizes:
        font = _font(size)
        lines = _wrap_text(draw, text, font, max_width, max_lines=4)
        line_height = int(size * 1.35)
        if all(_text_width(draw, line, font) <= max_width for line in lines):
            if len(lines) * line_height <= max_height:
                chosen = (font, lines, line_height)
                break
    if chosen is None:
        font = _font(sizes[-1])
        lines = _wrap_text(draw, text, font, max_width, max_lines=4)
        line_height = int(sizes[-1] * 1.35)
        chosen = (font, lines, line_height)
    font, lines, line_height = chosen
    y = xy[1]
    for line in lines:
        if y + line_height > xy[1] + max_height + 2:
            break
        draw.text((xy[0], y), line, font=font, fill=fill)
        y += line_height


def _draw_star(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    radius: float,
    fill: tuple[int, int, int],
    outline: tuple[int, int, int] = INK,
) -> None:
    points: list[tuple[float, float]] = []
    for index in range(10):
        angle = -math.pi / 2 + index * math.pi / 5
        r = radius if index % 2 == 0 else radius * 0.46
        points.append((cx + r * math.cos(angle), cy + r * math.sin(angle)))
    draw.polygon(points, fill=fill, outline=outline, width=2)


def _draw_cat(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    radius: float,
    color: tuple[int, int, int],
) -> None:
    draw.ellipse(
        (cx - radius, cy - radius * 0.85, cx + radius, cy + radius * 0.95),
        outline=color,
        width=4,
    )
    draw.polygon(
        [
            (cx - radius, cy - radius * 0.5),
            (cx - radius * 0.72, cy - radius * 1.18),
            (cx - radius * 0.4, cy - radius * 0.72),
        ],
        fill=color,
    )
    draw.polygon(
        [
            (cx + radius, cy - radius * 0.5),
            (cx + radius * 0.72, cy - radius * 1.18),
            (cx + radius * 0.4, cy - radius * 0.72),
        ],
        fill=color,
    )
    eye_r = max(2, int(radius * 0.12))
    draw.ellipse(
        (cx - radius * 0.42 - eye_r, cy - radius * 0.1 - eye_r,
         cx - radius * 0.42 + eye_r, cy - radius * 0.1 + eye_r),
        fill=color,
    )
    draw.ellipse(
        (cx + radius * 0.42 - eye_r, cy - radius * 0.1 - eye_r,
         cx + radius * 0.42 + eye_r, cy - radius * 0.1 + eye_r),
        fill=color,
    )
    draw.line((cx - radius * 0.7, cy + radius * 0.2, cx - radius * 1.05,
               cy + radius * 0.1), fill=color, width=2)
    draw.line((cx - radius * 0.7, cy + radius * 0.35, cx - radius * 1.05,
               cy + radius * 0.4), fill=color, width=2)
    draw.line((cx + radius * 0.7, cy + radius * 0.2, cx + radius * 1.05,
               cy + radius * 0.1), fill=color, width=2)
    draw.line((cx + radius * 0.7, cy + radius * 0.35, cx + radius * 1.05,
               cy + radius * 0.4), fill=color, width=2)


def _draw_doll(draw: ImageDraw.ImageDraw) -> None:
    draw.line((292, 188, 298, 214), fill=(120, 86, 55), width=2)
    draw.ellipse((288, 205, 308, 225), fill=GOLD, outline=INK, width=2)
    draw.polygon([(283, 225), (313, 225), (305, 252), (291, 252)],
                 fill=RED, outline=INK)
    draw.line((291, 252, 287, 263), fill=INK, width=3)
    draw.line((305, 252, 309, 263), fill=INK, width=3)
    draw.line((283, 232, 275, 244), fill=INK, width=3)
    draw.line((313, 232, 321, 244), fill=INK, width=3)


def _draw_badge(draw: ImageDraw.ImageDraw, cx: float, cy: float, scale: float = 1.0) -> None:
    draw.polygon(
        [
            (cx - 16 * scale, cy - 20 * scale),
            (cx + 16 * scale, cy - 20 * scale),
            (cx + 19 * scale, cy + 5 * scale),
            (cx, cy + 24 * scale),
            (cx - 19 * scale, cy + 5 * scale),
        ],
        fill=GOLD,
        outline=INK,
        width=2,
    )
    _draw_star(draw, cx, cy - 2 * scale, 9 * scale, (255, 248, 220), INK)


def _draw_note(draw: ImageDraw.ImageDraw, x: int, y: int, angle_lines: bool = True) -> None:
    draw.rectangle((x, y, x + 58, y + 44), fill=CARD, outline=INK, width=2)
    draw.polygon(
        [(x + 58, y), (x + 44, y), (x + 58, y + 14)],
        fill=(225, 223, 212),
        outline=INK,
    )
    for offset in (10, 18, 26):
        draw.line((x + 9, y + offset, x + 49, y + offset), fill=(112, 112, 118), width=2)


def _draw_x_sticker(draw: ImageDraw.ImageDraw, cx: float, cy: float) -> None:
    draw.ellipse((cx - 17, cy - 17, cx + 17, cy + 17), fill=RED, outline=INK, width=2)
    draw.line((cx - 8, cy - 8, cx + 8, cy + 8), fill=(255, 255, 255), width=4)
    draw.line((cx - 8, cy + 8, cx + 8, cy - 8), fill=(255, 255, 255), width=4)


def _draw_stripe_sticker(draw: ImageDraw.ImageDraw, x: int, y: int) -> None:
    draw.rectangle((x, y, x + 30, y + 22), fill=RED, outline=INK, width=2)
    for offset in (0, 8, 16, 24):
        draw.line((x + offset, y + 22, x + offset + 8, y), fill=(255, 255, 255), width=2)


def _draw_small_sticker(draw: ImageDraw.ImageDraw, cx: float, cy: float) -> None:
    draw.ellipse((cx - 14, cy - 14, cx + 14, cy + 14),
                 fill=GOLD, outline=INK, width=2)
    _draw_star(draw, cx, cy, 7, (255, 250, 225), INK)


def _draw_marking(
    draw: ImageDraw.ImageDraw,
    visual_kind: str,
    marking: str,
    fill: tuple[int, int, int],
    background: tuple[int, int, int],
) -> None:
    if marking == "doll":
        _draw_doll(draw)
    elif marking == "red-cord":
        draw.line((232, 162, 240, 184, 230, 205), fill=RED, width=5)
        draw.ellipse((238, 176, 246, 184), fill=RED, outline=INK)
        draw.line((230, 205, 224, 218), fill=RED, width=4)
        draw.line((230, 205, 237, 218), fill=RED, width=4)
    elif marking == "note":
        _draw_note(draw, 214, 292)
    elif marking == "hole":
        draw.ellipse((110, 300, 138, 322), fill=background, outline=INK, width=4)
        draw.line((116, 303, 130, 318), fill=(120, 120, 126), width=2)
    elif marking == "badge":
        if visual_kind == "keys":
            _draw_badge(draw, 282, 280, scale=1.05)
        else:
            _draw_badge(draw, 286, 210, scale=0.85)
    elif marking == "plug-sticker":
        _draw_small_sticker(draw, 306, 236)
    elif marking == "star":
        if visual_kind == "card":
            _draw_star(draw, 298, 208, 17, GOLD, INK)
        else:
            _draw_star(draw, 266, 238, 18, GOLD, INK)
    elif marking == "initials":
        draw.text((192, 244), "XY", font=_font(30),
                  fill=_contrast_text(fill))
        draw.line((188, 282, 258, 282), fill=_contrast_text(fill), width=2)
    elif marking == "cat":
        if visual_kind == "book":
            _draw_cat(draw, 232, 255, 34, (205, 122, 55))
        else:
            _draw_cat(draw, 245, 276, 42, (228, 115, 151))
    elif marking == "bookmark":
        draw.rectangle((286, 158, 306, 238), fill=GOLD, outline=INK, width=2)
        draw.polygon([(286, 238), (296, 250), (306, 238)], fill=GOLD, outline=INK)
    elif marking == "number":
        draw.rectangle((178, 232, 238, 266), fill=CARD, outline=INK, width=2)
        draw.text((188, 238), "NO.7", font=_font(18), fill=INK)
    elif marking == "letters":
        draw.text((320, 246), "AB", font=_font(24), fill=(232, 236, 242))
        draw.line((320, 274, 362, 246), fill=INK, width=4)
    elif marking == "x-sticker":
        _draw_x_sticker(draw, 266, 238)
    elif marking == "stripe-sticker":
        _draw_stripe_sticker(draw, 296, 222)
    else:  # pragma: no cover - a typo in the curated table is a bug, not data
        raise ValueError(f"unknown marking kind: {marking}")


def _draw_backpack(draw: ImageDraw.ImageDraw, fill: tuple[int, int, int],
                   outline: tuple[int, int, int]) -> None:
    dark = _shade(fill, -18)
    draw.line((174, 178, 158, 128, 205, 116), fill=outline, width=8)
    draw.line((266, 178, 282, 128, 235, 116), fill=outline, width=8)
    draw.rounded_rectangle((140, 158, 300, 372), radius=28, fill=fill,
                           outline=outline, width=4)
    draw.rounded_rectangle((146, 146, 294, 238), radius=20, fill=dark,
                           outline=outline, width=4)
    draw.rounded_rectangle((164, 268, 276, 352), radius=14, fill=_shade(fill, -8),
                           outline=outline, width=3)
    draw.line((180, 238, 260, 238), fill=outline, width=4)
    draw.ellipse((212, 232, 228, 244), fill=GOLD, outline=outline, width=2)
    draw.line((160, 172, 152, 356), fill=outline, width=4)
    draw.line((280, 172, 288, 356), fill=outline, width=4)


def _draw_hoodie(draw: ImageDraw.ImageDraw, fill: tuple[int, int, int],
                 outline: tuple[int, int, int]) -> None:
    dark = _shade(fill, -16)
    draw.ellipse((182, 108, 280, 216), fill=dark, outline=outline, width=4)
    draw.polygon([(154, 194), (106, 302), (144, 320), (172, 240)],
                 fill=dark, outline=outline)
    draw.polygon([(306, 194), (354, 302), (316, 320), (288, 240)],
                 fill=dark, outline=outline)
    draw.rounded_rectangle((152, 190, 308, 370), radius=22, fill=fill,
                           outline=outline, width=4)
    draw.ellipse((198, 112, 262, 180), fill=fill, outline=outline, width=4)
    draw.line((186, 222, 274, 222), fill=outline, width=3)
    draw.line((186, 218, 186, 305), fill=outline, width=3)
    draw.line((274, 218, 274, 305), fill=outline, width=3)
    draw.rounded_rectangle((200, 290, 260, 344), radius=8, fill=dark,
                           outline=outline, width=3)
    draw.line((232, 232, 232, 288), fill=outline, width=3)


def _draw_cap(draw: ImageDraw.ImageDraw, fill: tuple[int, int, int],
             outline: tuple[int, int, int]) -> None:
    draw.pieslice((130, 150, 310, 350), start=180, end=360, fill=fill,
                  outline=outline, width=4)
    draw.rounded_rectangle((150, 248, 310, 272), radius=10, fill=fill,
                           outline=outline, width=4)
    draw.ellipse((218, 238, 366, 300), fill=_shade(fill, -15),
                 outline=outline, width=4)
    draw.line((150, 250, 310, 250), fill=outline, width=3)
    draw.line((262, 156, 262, 246), fill=outline, width=2)
    draw.line((198, 174, 240, 174), fill=outline, width=2)


def _draw_mouse(draw: ImageDraw.ImageDraw, fill: tuple[int, int, int],
                outline: tuple[int, int, int]) -> None:
    draw.ellipse((150, 178, 310, 352), fill=fill, outline=outline, width=4)
    draw.line((230, 194, 230, 250), fill=outline, width=3)
    draw.line((166, 218, 224, 218), fill=outline, width=2)
    draw.line((236, 218, 292, 218), fill=outline, width=2)
    draw.rounded_rectangle((218, 214, 242, 254), radius=8, fill=_shade(fill, -30),
                           outline=outline, width=3)
    draw.line((160, 250, 222, 250), fill=outline, width=2)
    draw.line((238, 250, 300, 250), fill=outline, width=2)


def _draw_cable(draw: ImageDraw.ImageDraw, fill: tuple[int, int, int],
                outline: tuple[int, int, int]) -> None:
    path = [(88, 252), (155, 188), (232, 270), (300, 204)]
    draw.line(path, fill=outline, width=26, joint="curve")
    draw.line(path, fill=fill, width=16, joint="curve")
    for x, y in path:
        draw.ellipse((x - 13, y - 13, x + 13, y + 13), fill=fill, outline=outline,
                     width=3)
    draw.rounded_rectangle((62, 238, 104, 272), radius=7, fill=(191, 196, 206),
                           outline=outline, width=3)
    draw.rounded_rectangle((300, 188, 338, 220), radius=9, fill=(191, 196, 206),
                           outline=outline, width=3)
    draw.line((72, 246, 72, 264), fill=outline, width=2)
    draw.line((94, 246, 94, 264), fill=outline, width=2)


def _draw_usb(draw: ImageDraw.ImageDraw, fill: tuple[int, int, int],
              outline: tuple[int, int, int]) -> None:
    draw.rounded_rectangle((148, 216, 300, 326), radius=15, fill=fill,
                           outline=outline, width=4)
    draw.rounded_rectangle((294, 238, 346, 286), radius=5, fill=(191, 196, 206),
                           outline=outline, width=4)
    draw.line((300, 250, 338, 250), fill=outline, width=2)
    draw.line((300, 264, 338, 264), fill=outline, width=2)
    draw.line((178, 292, 252, 292), fill=_contrast_text(fill), width=2)


def _draw_book(draw: ImageDraw.ImageDraw, fill: tuple[int, int, int],
               outline: tuple[int, int, int]) -> None:
    draw.rounded_rectangle((154, 160, 326, 368), radius=6, fill=CARD,
                           outline=outline, width=3)
    draw.rounded_rectangle((132, 150, 312, 354), radius=8, fill=fill,
                           outline=outline, width=4)
    draw.rounded_rectangle((132, 150, 158, 354), radius=8, fill=_shade(fill, -22),
                           outline=outline, width=3)
    draw.line((174, 176, 288, 176), fill=_contrast_text(fill), width=2)
    draw.line((174, 196, 254, 196), fill=_contrast_text(fill), width=2)


def _draw_umbrella(draw: ImageDraw.ImageDraw, fill: tuple[int, int, int],
                   outline: tuple[int, int, int]) -> None:
    draw.pieslice((104, 146, 336, 346), start=180, end=360, fill=fill,
                  outline=outline, width=5)
    draw.arc((104, 146, 336, 346), start=180, end=360, fill=outline, width=4)
    for x in (164, 220, 276):
        draw.line((x, 180, x, 246), fill=outline, width=3)
    draw.line((220, 246, 220, 386), fill=_shade(fill, -28), width=10)
    draw.arc((190, 358, 250, 414), start=0, end=180, fill=outline, width=9)
    draw.ellipse((214, 148, 226, 160), fill=GOLD, outline=outline, width=2)
    draw.arc((122, 166, 318, 326), start=200, end=340, fill=(255, 255, 255),
             width=3)


def _draw_glasses(draw: ImageDraw.ImageDraw, fill: tuple[int, int, int],
                  outline: tuple[int, int, int]) -> None:
    lens_fill = _shade(fill, 150) if sum(fill) < 350 else (236, 239, 244)
    draw.rounded_rectangle((120, 204, 224, 304), radius=30, fill=lens_fill,
                           outline=outline, width=7)
    draw.rounded_rectangle((246, 204, 350, 304), radius=30, fill=lens_fill,
                           outline=outline, width=7)
    draw.line((224, 242, 246, 242), fill=outline, width=7)
    draw.line((120, 238, 82, 214), fill=outline, width=6)
    draw.line((350, 238, 380, 214), fill=outline, width=6)
    draw.arc((150, 230, 194, 280), start=200, end=320, fill=(255, 255, 255),
             width=3)
    draw.arc((276, 230, 320, 280), start=200, end=320, fill=(255, 255, 255),
             width=3)


def _draw_thermos(draw: ImageDraw.ImageDraw, fill: tuple[int, int, int],
                  outline: tuple[int, int, int]) -> None:
    draw.rounded_rectangle((178, 170, 302, 386), radius=26, fill=fill,
                           outline=outline, width=4)
    draw.rounded_rectangle((186, 142, 294, 184), radius=10, fill=_shade(fill, -24),
                           outline=outline, width=4)
    draw.line((190, 198, 290, 198), fill=outline, width=3)
    draw.line((198, 216, 206, 216), fill=_contrast_text(fill), width=2)
    draw.arc((202, 198, 292, 300), start=200, end=340, fill=(255, 255, 255),
             width=3)


def _draw_keys(draw: ImageDraw.ImageDraw, fill: tuple[int, int, int],
               outline: tuple[int, int, int]) -> None:
    draw.ellipse((202, 148, 294, 236), outline=outline, width=10)
    draw.ellipse((212, 158, 284, 226), outline=_shade(fill, 18), width=4)
    for index, offset in enumerate((-38, 0, 38)):
        x = 244 + offset
        draw.ellipse((x - 14, 228, x + 14, 256), fill=fill, outline=outline, width=3)
        draw.line((x, 252, x, 338), fill=fill, width=10)
        draw.line((x - 1, 330, x + 20, 330), fill=outline, width=6)
        draw.line((x - 1, 342, x + 15, 342), fill=outline, width=6)
    draw.line((244, 242, 244, 228), fill=outline, width=4)
    draw.line((282, 242, 282, 228), fill=outline, width=4)


def _draw_card(draw: ImageDraw.ImageDraw, fill: tuple[int, int, int],
               outline: tuple[int, int, int]) -> None:
    draw.rounded_rectangle((132, 166, 330, 354), radius=20, fill=fill,
                           outline=outline, width=4)
    draw.rounded_rectangle((176, 214, 220, 248), radius=6, fill=GOLD,
                           outline=outline, width=2)
    draw.line((160, 276, 250, 276), fill=_contrast_text(fill), width=3)
    draw.line((160, 296, 224, 296), fill=_contrast_text(fill), width=2)
    draw.text((160, 318), "CAMPUS", font=_font(18),
              fill=_contrast_text(fill))
    draw.ellipse((138, 168, 168, 186), fill=_shade(fill, -28), outline=outline)


SHAPE_DRAWERS = {
    "backpack": _draw_backpack,
    "hoodie": _draw_hoodie,
    "cap": _draw_cap,
    "mouse": _draw_mouse,
    "cable": _draw_cable,
    "usb": _draw_usb,
    "book": _draw_book,
    "umbrella": _draw_umbrella,
    "glasses": _draw_glasses,
    "thermos": _draw_thermos,
    "keys": _draw_keys,
    "card": _draw_card,
}


def _caption_for(category: str, color: str, visual_kind: str, sticker: str) -> str:
    return (
        f"{CATEGORY_LABELS[category]} / {COLOR_LABELS[color]} "
        f"{TYPE_LABELS[visual_kind]} / {sticker}"
    )


def _render_asset(
    output_path: Path,
    *,
    category: str,
    brand_label: str,
    model_label: str,
    color_label: str,
    color_rgb: tuple[int, int, int],
    visual_kind: str,
    marking: str,
    sticker: str,
    top_label: str,
    top_subline: str,
    badge: str,
    badge_color: tuple[int, int, int],
    footer_prefix: str,
    footer_filename: str,
    identity: str,
    query_corners: bool = False,
) -> None:
    category_bg = CATEGORY_BG[category]
    rng = random.Random(f"{SEED}:{identity}")
    shift = rng.randint(-5, 5)
    background = _shade(category_bg, shift)
    accent = CATEGORY_ACCENT[category]
    image = Image.new("RGB", IMAGE_SIZE, background)
    draw = ImageDraw.Draw(image)

    # A soft oversized circle gives the flat background a little depth without
    # ever competing with the item silhouette.
    draw.ellipse((92, 92, 396, 408), fill=_shade(background, -6))
    draw.rectangle((0, 0, IMAGE_WIDTH - 1, IMAGE_HEIGHT - 1), outline=(212, 208, 201), width=2)
    draw.rectangle((0, 0, IMAGE_WIDTH, 5), fill=accent)
    draw.line((384, 72, 384, 402), fill=(213, 208, 201), width=2)

    draw.text((28, 20), top_label, font=_font(20), fill=INK)
    draw.text((28, 48), top_subline, font=_font(13), fill=MUTED)

    badge_width = max(88, _text_width(draw, badge, _font(16)) + 30)
    draw.rounded_rectangle(
        (IMAGE_WIDTH - 24 - badge_width, 18, IMAGE_WIDTH - 24, 50),
        radius=12,
        fill=badge_color,
    )
    draw.text(
        (IMAGE_WIDTH - 24 - badge_width / 2, 24),
        badge,
        font=_font(16),
        fill=(255, 255, 255),
        anchor="ma",
    )

    if query_corners:
        for left, top, dx, dy in (
            (30, 78, 22, 22),
            (368, 78, -22, 22),
            (30, 402, 22, -22),
            (368, 402, -22, -22),
        ):
            draw.line((left, top, left + dx, top), fill=accent, width=3)
            draw.line((left, top, left, top + dy), fill=accent, width=3)

    fill = color_rgb
    outline = INK
    SHAPE_DRAWERS[visual_kind](draw, fill, outline)
    _draw_marking(draw, visual_kind, marking, fill, background)

    # Right-hand attribute panel: deliberately large brand/model text.
    draw.text((400, 74), "BRAND", font=_font(12), fill=MUTED)
    _draw_fitted(draw, (398, 90), brand_label, 212, (42, 38, 34, 30, 26),
                 INK)
    draw.text((400, 148), "MODEL", font=_font(12), fill=MUTED)
    _draw_fitted(draw, (398, 164), model_label, 212, (34, 30, 26, 22, 18),
                 INK)
    draw.rounded_rectangle((398, 230, 430, 262), radius=6, fill=color_rgb,
                           outline=INK, width=2)
    draw.text((438, 240), color_label, font=_font(20), fill=INK)
    draw.text((400, 278), "MARKING", font=_font(12), fill=MUTED)
    _draw_wrapped(draw, (398, 294), sticker, 212, 102, (18, 17, 16, 15, 14),
                  INK)

    # Small caption bar along the bottom.
    draw.rectangle((0, CAPTION_TOP, IMAGE_WIDTH, IMAGE_HEIGHT), fill=(30, 33, 40))
    caption = (
        f"{footer_prefix} / {CATEGORY_LABELS[category]} / "
        f"{color_label} {TYPE_LABELS[visual_kind]}"
    )
    _draw_fitted(draw, (24, CAPTION_TOP + 14), caption, 500, (18, 17, 16, 15, 14),
                 (247, 247, 244))
    _draw_fitted(draw, (24, CAPTION_TOP + 40), sticker, 500, (14, 13, 12, 11),
                 (197, 201, 209))
    draw.text((IMAGE_WIDTH - 24, CAPTION_TOP + 46), footer_filename,
              font=_font(11), fill=(151, 156, 164), anchor="ra")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path, format="PNG", optimize=True)


def _load_demo_items() -> list[dict[str, Any]]:
    payload = json.loads(DEMO_SEED_PATH.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or len(payload) != 60:
        raise RuntimeError("data/demo_seed.json must contain exactly 60 items")
    return payload


def _item_specs() -> list[dict[str, Any]]:
    items_by_id = {item["id"]: item for item in _load_demo_items()}
    specs: list[dict[str, Any]] = []
    for sequence, (item_id, visual_kind, marking) in enumerate(DEMO_IMAGE_ITEMS, start=1):
        item = items_by_id.get(item_id)
        if item is None:
            raise RuntimeError(f"curated demo image item is missing: {item_id}")
        if item["post_type"] != "found":
            raise RuntimeError(f"curated demo image item is not a found post: {item_id}")
        attrs = item["structured_attrs"]
        feature = attrs["distinctive_features"]
        if feature not in FEATURE_CAPTIONS:
            raise RuntimeError(f"missing image caption for feature: {feature!r}")
        specs.append(
            {
                "filename": f"item_{sequence:02d}.png",
                "kind": "item",
                "item_id": item_id,
                "post_type": item["post_type"],
                "category": attrs["category"],
                "brand": attrs["brand"],
                "model": attrs["model"],
                "color": attrs["color"],
                "sticker_caption": FEATURE_CAPTIONS[feature],
                "visual_kind": visual_kind,
                "marking": marking,
                "brand_label": BRAND_LABELS.get(attrs["brand"] or "", "GENERIC"),
                "model_label": attrs["model"] or TYPE_LABELS[visual_kind],
            }
        )
    return specs


def _query_specs(item_specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for query in QUERY_IMAGE_SPECS:
        related = item_specs[query["related_item_index"] - 1]
        color = query["color_override"] or related["color"]
        marking = query["marking_override"] or related["marking"]
        sticker = query["sticker_override"] or related["sticker_caption"]
        specs.append(
            {
                "filename": query["filename"],
                "query_id": query["query_id"],
                "kind": query["kind"],
                "related_item_id": related["item_id"],
                "related_filename": related["filename"],
                "relation": "match" if query["kind"] == "query_match" else "mismatch",
                "category": related["category"],
                "brand": related["brand"],
                "model": related["model"],
                "color": color,
                "sticker_caption": sticker,
                "visual_kind": related["visual_kind"],
                "marking": marking,
                "difference": query["difference"],
                "brand_label": related["brand_label"],
                "model_label": related["model_label"],
            }
        )
    return specs


def _manifest_item_entry(spec: dict[str, Any], post_type: str) -> dict[str, Any]:
    return {
        "filename": spec["filename"],
        "kind": spec["kind"],
        "item_id": spec["item_id"],
        "post_type": post_type,
        "category": spec["category"],
        "brand": spec["brand"],
        "model": spec["model"],
        "color": spec["color"],
        "sticker_caption": spec["sticker_caption"],
        "visual_kind": spec["visual_kind"],
    }


def _manifest_query_entry(spec: dict[str, Any]) -> dict[str, Any]:
    return {
        "filename": spec["filename"],
        "kind": spec["kind"],
        "query_id": spec["query_id"],
        "related_item_id": spec["related_item_id"],
        "related_filename": spec["related_filename"],
        "relation": spec["relation"],
        "category": spec["category"],
        "brand": spec["brand"],
        "model": spec["model"],
        "color": spec["color"],
        "sticker_caption": spec["sticker_caption"],
        "visual_kind": spec["visual_kind"],
        "difference": spec["difference"],
    }


def _write_manifest(output_dir: Path, manifest: dict[str, Any]) -> None:
    text = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    (output_dir / MANIFEST_NAME).write_text(text, encoding="utf-8", newline="\n")


def generate_images(output_dir: Path | str | None = None) -> dict[str, Any]:
    """Generate every demo image plus ``manifest.json``; return the manifest."""
    target = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT_DIR
    target.mkdir(parents=True, exist_ok=True)

    item_specs = _item_specs()
    query_specs = _query_specs(item_specs)
    total_items = len(item_specs)

    item_entries: list[dict[str, Any]] = []
    for sequence, spec in enumerate(item_specs, start=1):
        color_rgb = COLOR_RGB[spec["color"]]
        _render_asset(
            target / spec["filename"],
            category=spec["category"],
            brand_label=spec["brand_label"],
            model_label=spec["model_label"],
            color_label=COLOR_LABELS[spec["color"]],
            color_rgb=color_rgb,
            visual_kind=spec["visual_kind"],
            marking=spec["marking"],
            sticker=spec["sticker_caption"],
            top_label=f"DEMO ITEM {sequence:02d}/{total_items}",
            top_subline=CATEGORY_LABELS[spec["category"]],
            badge="FOUND",
            badge_color=(52, 66, 82),
            footer_prefix="FOUND",
            footer_filename=spec["filename"],
            identity=spec["item_id"],
        )
        item_entries.append(_manifest_item_entry(spec, "found"))

    query_entries: list[dict[str, Any]] = []
    match_index = 0
    mismatch_index = 0
    for spec in query_specs:
        related_filename = spec["related_filename"]
        is_match = spec["relation"] == "match"
        if is_match:
            match_index += 1
            sequence = match_index
        else:
            mismatch_index += 1
            sequence = mismatch_index
        prefix = "MATCH" if is_match else "MISMATCH"
        badge_color = GREEN if is_match else RED
        if is_match:
            subline = f"PAIR: {related_filename} (same item)"
        else:
            subline = f"RELATED: {related_filename} (different item)"
        _render_asset(
            target / spec["filename"],
            category=spec["category"],
            brand_label=spec["brand_label"],
            model_label=spec["model_label"],
            color_label=COLOR_LABELS[spec["color"]],
            color_rgb=COLOR_RGB[spec["color"]],
            visual_kind=spec["visual_kind"],
            marking=spec["marking"],
            sticker=spec["sticker_caption"],
            top_label=f"QUERY {prefix} {sequence:02d}",
            top_subline=subline,
            badge=prefix,
            badge_color=badge_color,
            footer_prefix=f"QUERY {prefix}",
            footer_filename=spec["filename"],
            identity=spec["query_id"],
            query_corners=True,
        )
        query_entries.append(_manifest_query_entry(spec))

    manifest = {
        "schema_version": 1,
        "generator": "scripts/generate_demo_images.py",
        "seed": SEED,
        "image_size": {"width": IMAGE_WIDTH, "height": IMAGE_HEIGHT},
        "counts": {
            "item": len(item_entries),
            "query_match": sum(1 for entry in query_entries if entry["kind"] == "query_match"),
            "query_mismatch": sum(
                1 for entry in query_entries if entry["kind"] == "query_mismatch"
            ),
            "total": len(item_entries) + len(query_entries),
        },
        "items": item_entries,
        "queries": query_entries,
    }
    _write_manifest(target, manifest)
    return manifest


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate deterministic demo images.")
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="directory receiving the PNGs and manifest.json",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    manifest = generate_images(args.output_dir)
    counts = manifest["counts"]
    print(
        f"generated {counts['total']} images "
        f"({counts['item']} items + {counts['query_match']} match + "
        f"{counts['query_mismatch']} mismatch) in {args.output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
