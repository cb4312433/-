"""Deterministic synthetic datasets for the M1-M5 demo and evaluation.

Design reference: spec §9.1.  Two *independent* generation rounds keep the
evaluation corpus honest:

1. **Item round** — objective found/招领 style descriptions built from
   ``_ITEM_TEMPLATES`` + structured attributes.  Item texts never double as
   query texts.
2. **Query round** — colloquial lost/寻物 style queries built from
   ``_QUERY_TEMPLATES`` + campus aliases (``data/campus.json``) and deliberately
   missing fields.  A query is never derived from an item's raw text.

On top of the templates there are explicit hand-written anchor items/queries
(>= 20% of all queries).  Everything is seeded (``seed=42``) and ids are UUID5,
so ``main()`` writes byte-for-byte reproducible JSON files.  Demo and eval
templates are disjoint by construction, which also prevents leakage.

Run::

    .venv/Scripts/python.exe scripts/synth_eval_data.py
    .venv/Scripts/python.exe scripts/synth_eval_data.py --seed 42
"""
from __future__ import annotations

import argparse
import json
import random
import unicodedata
import uuid
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
CAMPUS_PATH = DATA_DIR / "campus.json"
DEMO_SEED_PATH = DATA_DIR / "demo_seed.json"
EVAL_DATASET_PATH = DATA_DIR / "eval_dataset.json"

DEMO_NAMESPACE = uuid.uuid5(
    uuid.NAMESPACE_URL, "campus-lost-found-agent/demo"
)
EVAL_NAMESPACE = uuid.uuid5(
    uuid.NAMESPACE_URL, "campus-lost-found-agent/eval"
)

DEMO_ITEM_COUNT = 60
EVAL_ITEM_COUNT = 280
EVAL_QUERY_COUNT = 70
QUERY_TYPE_COUNTS = {"exact": 21, "synonym": 28, "missing": 14, "no_match": 7}
DISCLAIMER = "合成+手写混合，仅组间对比，不代表线上真实召回率"

# ---------------------------------------------------------------------------
# Demo corpus (60 items, separate product/location pools from the eval corpus)
# ---------------------------------------------------------------------------

_DEMO_PRODUCTS: tuple[dict[str, Any], ...] = (
    {
        "category": "生活用品",
        "name": "保温杯",
        "brand": None,
        "model": None,
        "colors": ("黑色", "白色", "粉色"),
        "features": ("杯盖边缘有一处磕碰", "杯身印着一只小猫"),
    },
    {
        "category": "生活用品",
        "name": "折叠雨伞",
        "brand": None,
        "model": None,
        "colors": ("黑色", "蓝色", "透明"),
        "features": ("伞柄上系着一条红绳", "伞骨内侧写着数字"),
    },
    {
        "category": "生活用品",
        "name": "钥匙串",
        "brand": None,
        "model": None,
        "colors": ("银色",),
        "features": ("钥匙扣上挂着一枚旧校徽", "串着一个小挂件"),
    },
    {
        "category": "生活用品",
        "name": "眼镜",
        "brand": None,
        "model": None,
        "colors": ("黑色", "金色"),
        "features": ("镜腿内侧刻着两个字母", "镜盒里塞着一张便签"),
    },
    {
        "category": "电子数码",
        "name": "蓝牙耳机",
        "brand": "漫步者",
        "model": "LolliPods",
        "colors": ("白色", "黑色"),
        "features": ("充电盒背面贴着一张星星贴纸", "耳机线缠着红绳"),
    },
    {
        "category": "电子数码",
        "name": "充电宝",
        "brand": "小米",
        "model": "移动电源3",
        "colors": ("白色", "黑色"),
        "features": ("接口旁贴着一张小标签", "外壳上有一道划痕"),
    },
    {
        "category": "数码配件",
        "name": "数据线",
        "brand": "绿联",
        "model": "Type-C",
        "colors": ("白色", "黑色"),
        "features": ("线身缠着黄色标识绳", "接头处贴着小贴纸"),
    },
    {
        "category": "数码配件",
        "name": "鼠标",
        "brand": "罗技",
        "model": "M185",
        "colors": ("黑色", "白色"),
        "features": ("滚轮旁贴着一颗小星星", "底部写着名字缩写"),
    },
    {
        "category": "学习用品",
        "name": "U盘",
        "brand": "闪迪",
        "model": "64G",
        "colors": ("银色", "蓝色"),
        "features": ("外壳上刻着名字缩写", "挂绳上系着一个小牌"),
    },
    {
        "category": "学习用品",
        "name": "计算器",
        "brand": "卡西欧",
        "model": "fx-991",
        "colors": ("黑色",),
        "features": ("背面贴着一张课程表贴纸", "按键上有一处磨损"),
    },
    {
        "category": "学习用品",
        "name": "课本",
        "brand": None,
        "model": None,
        "colors": ("蓝色", "绿色"),
        "features": ("扉页画着一只简笔画小猫", "书页里夹着一张书签"),
    },
    {
        "category": "服饰箱包",
        "name": "双肩包",
        "brand": None,
        "model": None,
        "colors": ("黑色", "灰色"),
        "features": ("肩带上挂着小玩偶", "拉链头系着红绳"),
    },
    {
        "category": "服饰箱包",
        "name": "连帽卫衣",
        "brand": None,
        "model": None,
        "colors": ("灰色", "白色", "黑色"),
        "features": ("口袋里有一张手写便条", "袖口有一处小破洞"),
    },
    {
        "category": "服饰箱包",
        "name": "棒球帽",
        "brand": None,
        "model": None,
        "colors": ("黑色", "白色"),
        "features": ("帽檐内侧写着两行字", "帽后别着一枚小徽章"),
    },
    {
        "category": "运动器材",
        "name": "羽毛球拍",
        "brand": "尤尼克斯",
        "model": "NF-800",
        "colors": ("黑色", "蓝色"),
        "features": ("拍柄缠着蓝色手胶", "拍框上有一处掉漆"),
    },
    {
        "category": "运动器材",
        "name": "篮球",
        "brand": "斯伯丁",
        "model": "74-602Y",
        "colors": ("橙色",),
        "features": ("球面用黑笔写着数字", "气嘴旁贴着一张星星贴纸"),
    },
    {
        "category": "证件卡片",
        "name": "校园一卡通",
        "brand": None,
        "model": None,
        "colors": ("蓝色",),
        "features": ("卡套上贴着一张星星贴纸", "背面用黑笔写着学号尾号"),
    },
)

_DEMO_LOCATIONS = (
    "图文信息中心",
    "教学楼A栋",
    "教学楼B栋",
    "教学楼C栋",
    "双创大厦",
    "实验实训中心",
    "学生公寓群楼",
    "第一食堂",
    "第二食堂",
    "运动场",
)

_DEMO_TIME_HINTS = ("今天上午", "昨天下午", "上周五", "今天中午", "昨天晚上")

_DEMO_OWNERS = ("student_a", "student_b", "student_c")

_DEMO_LOST_TEMPLATES = (
    "我的{desc}落在{location}了，{feature}，好心人看到请联系我。",
    "寻物启事：{location}附近不见了{desc}，{feature}，麻烦捡到的同学联系我。",
    "今天在{location}弄丢了{desc}，{feature}，有线索请留言。",
    "{location}附近有没有人看到{desc}？{feature}，找到了请告诉我。",
)

_DEMO_FOUND_TEMPLATES = (
    "招领：在{location}捡到{desc}，{feature}，请失主联系我。",
    "{location}服务台收到{desc}一件，{feature}，失主可来认领。",
    "失物招领：{location}拾获{desc}，{feature}，请说明特征后领取。",
    "在{location}捡到{desc}，{feature}，失主请留言联系。",
)

# Hidden clues per demo product; never re-used inside ``raw_text`` or public
# ``distinctive_features``.  Pairing by product keeps the verification ground
# truth coherent with the item (task review Important 1).  Phrasing deliberately
# avoids the repository's verification-question vocabulary so the seeded found
# items always obtain a public question.
_DEMO_PRODUCT_CLUES: dict[str, tuple[str, ...]] = {
    "保温杯": (
        "杯盖内侧用签字笔写着名字缩写",
        "杯底夹层里藏着一张食堂饭票",
    ),
    "折叠雨伞": (
        "伞骨内侧用铅笔标了一个小三角",
        "伞柄底部缠着一圈黄胶带",
    ),
    "钥匙串": (
        "钥匙扣背面刻着电话号码",
        "钥匙环上系着一颗塑料小珠",
    ),
    "眼镜": (
        "镜盒底部粘着一片银杏叶",
        "镜片边缘有一道细小裂纹",
    ),
    "蓝牙耳机": (
        "充电盒里少了一只左耳塞",
        "耳机线根部缠着一根橡皮筋",
    ),
    "充电宝": (
        "外壳内侧刻着名字缩写",
        "电池仓边缘有一道小划痕",
    ),
    "数据线": (
        "接头处包着一圈黄胶带",
        "线身中段印着一个小星星",
    ),
    "鼠标": (
        "电池仓里放着一张小纸条",
        "滚轮缝隙里卡着一小片纸屑",
    ),
    "U盘": (
        "外壳凹槽里夹着一小片纸屑",
        "挂绳尾端打了一个死结",
    ),
    "计算器": (
        "按键缝隙里卡着一片纸屑",
        "按键旁边贴着一张写有名字的小贴纸",
    ),
    "课本": (
        "书页第 12 页夹着两枚硬币",
        "扉页写着一行日期",
    ),
    "双肩包": (
        "内袋里有一张写错的旧车票",
        "肩带内侧缝着姓名标签",
        "拉链头挂着一颗塑料小珠",
    ),
    "连帽卫衣": (
        "口袋里放着半张电影票",
        "内衬缝着一枚姓名贴",
        "袖口内侧写着一个数字",
    ),
    "棒球帽": (
        "帽顶内侧缝着一枚姓名贴",
        "帽子内衬写着班级号",
        "帽檐夹层里塞着一张车票",
    ),
    "羽毛球拍": (
        "拍柄底盖刻着三位数字",
        "拍柄内侧缠着一小段红线",
        "拍框侧面贴着一张小贴纸",
    ),
    "篮球": (
        "气嘴内侧塞着一张小卡片",
        "球缝里夹着一小段线头",
    ),
    "校园一卡通": (
        "卡套里夹着一张旧照片",
        "卡面右下角贴着一小块透明胶",
        "夹层里夹着一张写有号码的纸片",
    ),
}


def _display_desc(product: dict[str, Any], color: str) -> str:
    """``黑色小米充电宝`` — ``display`` already contains the brand when set."""
    display = product.get("display")
    if display:
        return f"{color}{display}"
    brand = product.get("brand") or ""
    return f"{color}{brand}{product['name']}"


def _demo_specs() -> list[dict[str, Any]]:
    """30 unique (product, colour, location) specs shared by lost + found."""
    combos = [
        (product, color, location)
        for product in _DEMO_PRODUCTS
        for color in product["colors"]
        for location in _DEMO_LOCATIONS
    ]
    random.Random(42).shuffle(combos)

    specs: list[dict[str, Any]] = []
    for index, (product, color, location) in enumerate(combos[:30]):
        specs.append(
            {
                "product": product,
                "color": color,
                "location": location,
                "feature": product["features"][
                    index % len(product["features"])
                ],
            }
        )
    return specs


def _demo_item(
    index: int, post_type: str, spec: dict[str, Any], variant: int
) -> dict[str, Any]:
    templates = (
        _DEMO_LOST_TEMPLATES if post_type == "lost" else _DEMO_FOUND_TEMPLATES
    )
    raw_text = templates[variant % len(templates)].format(
        desc=_display_desc(spec["product"], spec["color"]),
        location=spec["location"],
        feature=spec["feature"],
    )

    attrs: dict[str, Any] = {
        "category": spec["product"]["category"],
        "brand": spec["product"]["brand"],
        "model": spec["product"]["model"],
        "color": spec["color"],
        "location_norm": spec["location"],
        "distinctive_features": spec["feature"],
        "time_hint": _DEMO_TIME_HINTS[index % len(_DEMO_TIME_HINTS)],
    }
    # Deliberately incomplete rows keep downstream "missing fields" handling
    # exercised without breaking the demo story.
    if index % 12 == 7:
        attrs["model"] = None
    if index % 10 == 4:
        attrs["time_hint"] = None

    secret_clue = None
    if post_type == "found" and variant < 25:
        product_name = spec["product"]["name"]
        clues = _DEMO_PRODUCT_CLUES[product_name]
        secret_clue = clues[variant % len(clues)]

    return {
        "id": str(uuid.uuid5(DEMO_NAMESPACE, f"demo-item-{index:03d}")),
        "owner_demo_id": _DEMO_OWNERS[index % len(_DEMO_OWNERS)],
        "post_type": post_type,
        "raw_text": raw_text,
        "contact_info": f"微信: campus_demo_{index + 1:02d}",
        "secret_clue": secret_clue,
        "image_path": None,
        "structured_attrs": attrs,
    }


def _assert_demo_privacy(items: list[dict[str, Any]]) -> None:
    """A hidden clue must never appear in a public demo field."""
    for item in items:
        clue = item.get("secret_clue")
        if not clue:
            continue
        public_values = [item["raw_text"]]
        public_values.extend(
            value
            for value in item["structured_attrs"].values()
            if isinstance(value, str)
        )
        for value in public_values:
            if clue in value:
                raise RuntimeError(
                    f"demo clue leaks into a public field: {clue!r} in {value!r}"
                )


def build_demo_seed() -> list[dict[str, Any]]:
    """Return the deterministic 60-item demo seed (30 lost + 30 found)."""
    specs = _demo_specs()
    items: list[dict[str, Any]] = []

    for index, spec in enumerate(specs):
        items.append(_demo_item(index, "lost", spec, index))
    for offset, spec in enumerate(specs):
        index = 30 + offset
        items.append(_demo_item(index, "found", spec, offset))

    if len(items) != DEMO_ITEM_COUNT:
        raise RuntimeError(f"demo seed must contain {DEMO_ITEM_COUNT} items")
    if len({item["id"] for item in items}) != DEMO_ITEM_COUNT:
        raise RuntimeError("demo seed contains duplicate ids")
    if len({item["raw_text"] for item in items}) != DEMO_ITEM_COUNT:
        raise RuntimeError("demo seed contains duplicate raw_text")
    _assert_demo_privacy(items)
    return items


# ---------------------------------------------------------------------------
# Eval corpus — 70 item groups x 4 variants = 280 items
# ---------------------------------------------------------------------------

_EVAL_PRODUCTS: tuple[dict[str, Any], ...] = (
    {
        "category": "电子数码",
        "name": "AirPods Pro",
        "display": "AirPods Pro",
        "brand": "AirPods",
        "model": "Pro 2",
        "alias_canonical": "AirPods",
        "colors": ("白色", "黑色"),
        "features": ("充电盒背面有一道浅划痕", "充电盒里少了一只左耳塞"),
    },
    {
        "category": "电子数码",
        "name": "iPad",
        "display": "iPad",
        "brand": "iPad",
        "model": "Air 5",
        "alias_canonical": "iPad",
        "colors": ("深空灰", "银色"),
        "features": ("保护壳背面贴着卡通贴纸", "屏幕边缘有一处小磕碰"),
    },
    {
        "category": "电子数码",
        "name": "MacBook Air",
        "display": "MacBook Air",
        "brand": "MacBook",
        "model": "M2",
        "alias_canonical": "MacBook",
        "colors": ("深空灰", "银色"),
        "features": ("键盘上有一张猫咪贴纸", "电源键旁贴着姓名缩写"),
    },
    {
        "category": "电子数码",
        "name": "头戴式耳机",
        "display": "索尼头戴式耳机",
        "brand": "索尼",
        "model": "WH-1000XM5",
        "alias_canonical": "索尼",
        "colors": ("黑色", "银色"),
        "features": ("耳罩内侧有一道浅划痕", "耳机线缠着红色绳结"),
    },
    {
        "category": "其他",
        "name": "电动车",
        "display": "电动车",
        "brand": None,
        "model": None,
        "alias_canonical": "电动车",
        "colors": ("黑色", "白色", "红色"),
        "features": ("车筐里有一张旧贴纸", "车锁旁系着一段红绳"),
    },
    {
        "category": "生活用品",
        "name": "保温杯",
        "display": "保温杯",
        "brand": None,
        "model": None,
        "alias_canonical": None,
        "colors": ("黑色", "白色", "粉色"),
        "features": (
            "杯盖内侧刻着姓名缩写",
            "杯底贴着一张蓝色小贴纸",
            "杯盖边缘有一处磕碰",
        ),
    },
    {
        "category": "生活用品",
        "name": "折叠雨伞",
        "display": "折叠雨伞",
        "brand": None,
        "model": None,
        "alias_canonical": None,
        "colors": ("黑色", "蓝色", "透明"),
        "features": ("伞柄上系着一条红绳", "伞骨内侧写着数字"),
    },
    {
        "category": "生活用品",
        "name": "眼镜",
        "display": "眼镜",
        "brand": None,
        "model": None,
        "alias_canonical": None,
        "colors": ("黑色", "金色"),
        "features": ("镜腿内侧刻着两个字母", "镜盒里塞着一张便签"),
    },
    {
        "category": "服饰箱包",
        "name": "双肩包",
        "display": "双肩包",
        "brand": None,
        "model": None,
        "alias_canonical": None,
        "colors": ("黑色", "灰色", "蓝色"),
        "features": ("肩带上挂着小玩偶", "拉链头系着红绳"),
    },
    {
        "category": "服饰箱包",
        "name": "连帽卫衣",
        "display": "连帽卫衣",
        "brand": None,
        "model": None,
        "alias_canonical": None,
        "colors": ("灰色", "白色"),
        "features": ("口袋里有张手写便条", "袖口有一处小破洞"),
    },
    {
        "category": "服饰箱包",
        "name": "棒球帽",
        "display": "棒球帽",
        "brand": None,
        "model": None,
        "alias_canonical": None,
        "colors": ("黑色", "白色"),
        "features": ("帽檐内侧写着两行字", "帽后别着一枚小徽章"),
    },
    {
        "category": "学习用品",
        "name": "教材",
        "display": "教材",
        "brand": None,
        "model": None,
        "alias_canonical": None,
        "colors": ("蓝色", "绿色"),
        "features": ("扉页写着姓名缩写", "书页里夹着一张书签"),
    },
    {
        "category": "学习用品",
        "name": "计算器",
        "display": "卡西欧计算器",
        "brand": "卡西欧",
        "model": "fx-991",
        "alias_canonical": None,
        "colors": ("黑色", "白色"),
        "features": ("背面贴着一张星星贴纸", "按键上有一处磨损"),
    },
    {
        "category": "学习用品",
        "name": "U盘",
        "display": "闪迪U盘",
        "brand": "闪迪",
        "model": "64G",
        "alias_canonical": None,
        "colors": ("银色", "蓝色"),
        "features": ("外壳上用记号笔写着名字缩写", "挂绳上系着一个小牌"),
    },
    {
        "category": "数码配件",
        "name": "充电器",
        "display": "倍思充电器",
        "brand": "倍思",
        "model": "65W",
        "alias_canonical": None,
        "colors": ("白色", "黑色"),
        "features": ("插脚旁贴着一张标签", "外壳上有一道划痕"),
    },
    {
        "category": "数码配件",
        "name": "数据线",
        "display": "绿联数据线",
        "brand": "绿联",
        "model": "Type-C",
        "alias_canonical": None,
        "colors": ("白色", "黑色"),
        "features": ("线身缠着黄色标识绳", "接头处贴着小贴纸"),
    },
    {
        "category": "运动器材",
        "name": "羽毛球拍",
        "display": "尤尼克斯羽毛球拍",
        "brand": "尤尼克斯",
        "model": "NF-800",
        "alias_canonical": None,
        "colors": ("黑色", "蓝色"),
        "features": ("拍柄缠着蓝色手胶", "拍框上有一处掉漆"),
    },
    {
        "category": "运动器材",
        "name": "篮球",
        "display": "斯伯丁篮球",
        "brand": "斯伯丁",
        "model": "74-602Y",
        "alias_canonical": None,
        "colors": ("橙色",),
        "features": ("球面用黑笔写着数字", "气嘴旁贴着一张贴纸"),
    },
    {
        "category": "证件卡片",
        "name": "学生证",
        "display": "学生证",
        "brand": None,
        "model": None,
        "alias_canonical": None,
        "colors": ("蓝色",),
        "features": ("夹层里夹着一张照片", "封底写着姓名缩写"),
    },
    {
        "category": "证件卡片",
        "name": "校园一卡通",
        "display": "校园一卡通",
        "brand": None,
        "model": None,
        "alias_canonical": None,
        "colors": ("蓝色", "白色"),
        "features": ("背面用黑笔写着学号尾号", "卡套上贴着一张星星贴纸"),
    },
)

_EVAL_LOCATIONS = (
    "图文信息中心-3楼-电子阅览室",
    "图文信息中心-2楼-期刊阅览室",
    "图文信息中心-1楼-休闲阅读区",
    "教学楼A栋-3楼-301教室",
    "教学楼B栋-2楼-202教室",
    "教学楼C栋-4楼-401教室",
    "双创大厦-8楼-路演厅",
    "双创大厦-5楼-办公区",
    "实验实训中心-2楼-机房A",
    "学生公寓群楼-打印店附近-快递点",
    "学生公寓群楼-1栋-一楼门厅",
    "第一食堂-2楼-座位区",
    "第二食堂-1楼-座位区",
    "运动场-篮球场-东侧场地",
)

# 14 hand-written anchor groups (occupied by the handwritten queries below).
_ANCHOR_GROUPS: tuple[tuple[str, str, str, str], ...] = (
    ("AirPods Pro", "白色", "图文信息中心-3楼-电子阅览室", "充电盒背面有一道浅划痕"),
    ("保温杯", "黑色", "教学楼B栋-2楼-202教室", "杯盖边缘有一处磕碰"),
    ("iPad", "银色", "双创大厦-8楼-路演厅", "保护壳背面贴着卡通贴纸"),
    ("双肩包", "黑色", "第一食堂-2楼-座位区", "肩带上挂着小玩偶"),
    ("头戴式耳机", "黑色", "教学楼C栋-4楼-401教室", "耳罩内侧有一道浅划痕"),
    ("AirPods Pro", "黑色", "教学楼A栋-3楼-301教室", "充电盒里少了一只左耳塞"),
    ("iPad", "深空灰", "图文信息中心-2楼-期刊阅览室", "屏幕边缘有一处小磕碰"),
    ("电动车", "红色", "学生公寓群楼-打印店附近-快递点", "车筐里有一张旧贴纸"),
    ("MacBook Air", "银色", "双创大厦-5楼-办公区", "键盘上有一张猫咪贴纸"),
    ("折叠雨伞", "黑色", "第二食堂-1楼-座位区", "伞柄上系着一条红绳"),
    ("保温杯", "白色", "实验实训中心-2楼-机房A", "杯盖边缘有一处磕碰"),
    ("充电器", "黑色", "图文信息中心-1楼-休闲阅读区", "插脚旁贴着一张标签"),
    ("学生证", "蓝色", "学生公寓群楼-1栋-一楼门厅", "夹层里夹着一张照片"),
    ("篮球", "橙色", "运动场-篮球场-东侧场地", "球面用黑笔写着数字"),
)

# One explicit hand-written item description per anchor group; the other three
# variants in each group come from the item round templates.
_ANCHOR_ITEM_TEXTS: tuple[str, ...] = (
    "拾获一副白色 AirPods Pro，放在图文信息中心三楼电子阅览室前台，充电盒背面有一道浅划痕。",
    "教学楼B栋202教室讲台上有一只黑色保温杯，杯盖边缘磕了一小块，请失主来认领。",
    "双创大厦8楼路演厅捡到一台银色 iPad，保护壳背面贴着卡通贴纸。",
    "第一食堂二楼座位区有个黑色双肩包，肩带上挂着小玩偶，已交到服务台。",
    "三教401教室捡到一副黑色索尼耳机，耳罩内侧有浅划痕，失主请说明细节。",
    "一教301教室课桌里有一副黑色 AirPods Pro，充电盒里少了一只左耳塞。",
    "图书馆二楼期刊阅览室拾获一台深空灰 iPad，屏幕边缘有一处小磕碰。",
    "宿舍区快递点旁一辆红色电动车，车筐里有一张旧贴纸，失主请联系。",
    "双创5楼办公区捡到一台银色 MacBook Air，键盘上贴着一张猫咪贴纸。",
    "二食堂一楼座位区有一把黑色折叠雨伞，伞柄系着红绳，请失主认领。",
    "实验实训中心二楼机房A拾获一只白色保温杯。",
    "图书馆一楼休闲阅读区捡到一个黑色倍思充电器，插脚旁贴着一张标签。",
    "学生公寓1栋一楼门厅捡到一张蓝色学生证，夹层里夹着一张小照片。",
    "运动场东侧篮球场有一个橙色斯伯丁篮球，球面用黑笔写着数字。",
)

# 14 hand-written anchor queries (>= 20% of the 70-query evaluation set).
_ANCHOR_QUERIES: tuple[tuple[str, int, str], ...] = (
    (
        "exact",
        0,
        "我的白色 AirPods Pro 在图文信息中心三楼电子阅览室丢了，充电盒背面有一道浅划痕，有人看到吗？",
    ),
    (
        "exact",
        1,
        "黑色保温杯落在教学楼B栋202教室了，杯盖边缘磕了一小块，捡到的同学请联系我。",
    ),
    (
        "exact",
        2,
        "银色 iPad 在双创大厦8楼路演厅不见了，保护壳背面贴着卡通贴纸，急寻。",
    ),
    (
        "exact",
        3,
        "第一食堂二楼座位区丢了一个黑色双肩包，肩带上挂着小玩偶，有人看到吗？",
    ),
    (
        "synonym",
        4,
        "三教401教室落了一副索尼耳机，耳罩内侧有浅划痕，谁收着了麻烦说一声。",
    ),
    (
        "synonym",
        5,
        "一教301教室课桌里可能留着我的果子耳机，充电盒少了一只左耳塞，求扩散。",
    ),
    (
        "synonym",
        6,
        "图书馆二楼期刊阅览室看到一台苹果平板，屏幕边缘有小磕碰，是我的吗？请留言。",
    ),
    (
        "synonym",
        7,
        "宿舍区快递点旁边的小电驴不见了，红色车身，车筐里有张旧贴纸，有线索吗？",
    ),
    (
        "synonym",
        8,
        "双创5楼办公区丢了苹果电脑，银色机身，键盘上贴着猫咪贴纸，麻烦帮忙留意。",
    ),
    (
        "synonym",
        9,
        "二食堂一楼座位区少了我的雨伞，黑色伞柄系着红绳，捡到请说一声。",
    ),
    (
        "missing",
        10,
        "白色保温杯不见了，应该是在实验实训中心附近，杯盖边缘有磕碰，有人看到吗？",
    ),
    (
        "missing",
        11,
        "我的倍思充电器找不到了，插脚旁贴着一张小标签，捡到的同学联系我。",
    ),
    (
        "missing",
        12,
        "蓝色学生证掉了，夹层里夹着照片，最近有谁看到？",
    ),
    (
        "missing",
        13,
        "橙色篮球找不到了，球面用黑笔写着数字，昨天下午还在东侧球场。",
    ),
)

_ITEM_TEMPLATES = (
    "招领：在{location}拾获{desc}，{feature}，请失主凭细节认领。",
    "{location}服务台收到一件{desc}，{feature}，失主请尽快联系。",
    "有同学在{location}捡到{desc}，{feature}，现寻找失主。",
    "{location}发现一件{desc}，{feature}，请失主核对信息后领取。",
)

_EXACT_QUERY_TEMPLATES = (
    "我在{location}丢了{desc}，{feature}，有人捡到吗？",
    "我的{desc}在{location}不见了，{feature}，请帮忙留意。",
    "{location}附近丢失{desc}，{feature}，捡到请联系我。",
    "遗失{desc}于{location}，{feature}，寻回必有重谢。",
)

_SYNONYM_QUERY_TEMPLATES = (
    "{location_alias}丢了我的{name_alias}，{feature}，谁看到麻烦说一声。",
    "在{location_alias}找不到{name_alias}了，{feature}，有捡到的吗？",
    "我的{name_alias}可能落在{location_alias}，{feature}，求扩散。",
    "{location_alias}附近有没有人捡到{name_alias}？{feature}，急寻。",
)

_MISSING_QUERY_TEMPLATES = (
    "我的{desc}{time_hint}不见了，{feature}，有人看到吗？",
    "丢了一件{desc}，{time_hint}还在学校，{feature}，捡到请联系我。",
    "{desc}{time_hint}找不到了，{feature}，麻烦大家帮忙留意。",
    "寻物：{desc}，{time_hint}发现不见，{feature}，谢谢。",
)

_MISSING_TIME_HINTS = (
    "今天上午",
    "昨天中午",
    "前天傍晚",
    "上周二",
    "上周五",
    "上周六",
    "大前天",
    "今天下午",
    "昨天傍晚",
    "上周日",
)

_NO_MATCH_NEEDLES = (
    ("银色单反相机", "相机包内侧有个夹层"),
    ("红色吉他", "琴头贴着两张贴纸"),
    ("黑色小提琴", "琴盒里塞着一块绒布"),
    ("蓝色滑板", "板面画着一只小恐龙"),
    ("白色望远镜", "镜筒上缠着一圈胶带"),
    ("绿色电饭煲", "内胆边缘有一道划痕"),
    ("黑色自行车", "车座上套着防晒垫"),
)

_NO_MATCH_TEMPLATES = (
    "有没有人捡到{desc}？{time_hint}在{location}附近见过一个，麻烦联系我。",
    "寻物：{desc}不见了，{feature}，有人看到吗？",
    "{location}附近有没有人看到{desc}？{feature}，急寻。",
)

_EVAL_TIME_HINTS = ("今天上午", "昨天下午", "前天中午", "上周三", "今天傍晚")


def _spec_from_catalog(
    name: str, color: str, location: str, feature: str
) -> dict[str, Any]:
    product = next(p for p in _EVAL_PRODUCTS if p["name"] == name)
    return {
        "product": product,
        "color": color,
        "location": location,
        "feature": feature,
    }


def _eval_specs(seed: int) -> list[dict[str, Any]]:
    """70 group specs: 14 hand-picked anchors + 56 shuffled catalog combos."""
    anchor_specs = [
        _spec_from_catalog(name, color, location, feature)
        for name, color, location, feature in _ANCHOR_GROUPS
    ]

    anchor_combos = {
        (spec["product"]["name"], spec["color"], spec["location"])
        for spec in anchor_specs
    }
    combos = [
        (product, color, location)
        for product in _EVAL_PRODUCTS
        for color in product["colors"]
        for location in _EVAL_LOCATIONS
    ]
    random.Random(seed).shuffle(combos)

    generated: list[dict[str, Any]] = []
    for product, color, location in combos:
        if len(generated) >= 56:
            break
        if (product["name"], color, location) in anchor_combos:
            continue
        generated.append(
            {
                "product": product,
                "color": color,
                "location": location,
                "feature": product["features"][
                    len(generated) % len(product["features"])
                ],
            }
        )

    specs = anchor_specs + generated
    for index, spec in enumerate(specs):
        spec["group"] = index
    return specs


def _eval_item(spec: dict[str, Any], variant: int) -> dict[str, Any]:
    group = spec["group"]
    if group < len(_ANCHOR_ITEM_TEXTS) and variant == 0:
        raw_text = _ANCHOR_ITEM_TEXTS[group]
    else:
        raw_text = _ITEM_TEMPLATES[variant].format(
            location=spec["location"],
            desc=_display_desc(spec["product"], spec["color"]),
            feature=spec["feature"],
        )

    attrs: dict[str, Any] = {
        "category": spec["product"]["category"],
        "brand": spec["product"]["brand"],
        "model": spec["product"]["model"],
        "color": spec["color"],
        "location_norm": spec["location"],
        "distinctive_features": spec["feature"],
        "time_hint": _EVAL_TIME_HINTS[group % len(_EVAL_TIME_HINTS)],
    }
    if group % 9 == 5:
        attrs["model"] = None
    if group % 8 == 3:
        attrs["time_hint"] = None

    return {
        "id": str(uuid.uuid5(EVAL_NAMESPACE, f"eval-item-{group:02d}-{variant}")),
        "post_type": "found",
        "raw_text": raw_text,
        "structured_attrs": attrs,
        "image_path": None,
    }


def _group_ids(group: int) -> list[str]:
    return [
        str(uuid.uuid5(EVAL_NAMESPACE, f"eval-item-{group:02d}-{variant}"))
        for variant in range(4)
    ]


def _alias_key(value: str) -> str:
    """Mirror ``backend.app.services.tokenizer._alias_key`` (NFKC + lower + alnum)."""
    text = unicodedata.normalize("NFKC", str(value)).lower()
    return "".join(ch for ch in text if ch.isalnum())


def _load_campus_alias_variants(
    path: str | Path = CAMPUS_PATH,
) -> dict[str, list[str]]:
    """Canonical key -> campus alias surfaces, in file order (first = preferred).

    ``data/campus.json`` stores variant -> canonical; the generator needs the
    reverse direction so synonym queries are derived from the single alias
    source instead of a second hardcoded mapping (task review Important 3).
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    aliases = data.get("aliases")
    if not isinstance(aliases, dict):
        raise ValueError(f"{path} has no aliases block")

    by_canonical: dict[str, list[str]] = {}
    for block in aliases.values():
        if not isinstance(block, dict):
            continue
        for variant, canonical in block.items():
            if not isinstance(variant, str) or not isinstance(canonical, str):
                continue
            canonical_key = _alias_key(canonical)
            surfaces = by_canonical.setdefault(canonical_key, [])
            if variant not in surfaces:
                surfaces.append(variant)
    return by_canonical


def _preferred_alias_surface(
    canonical: str, alias_variants: dict[str, list[str]]
) -> str | None:
    surfaces = alias_variants.get(_alias_key(canonical))
    return surfaces[0] if surfaces else None


def _alias_location(
    location: str, alias_variants: dict[str, list[str]]
) -> tuple[str, str | None]:
    head, _, tail = location.partition("-")
    surface = _preferred_alias_surface(head, alias_variants)
    if surface is not None:
        head = surface
    formatted = f"{head}{tail.replace('-', '')}" if tail else head
    return formatted, surface


def _name_alias(
    spec: dict[str, Any], alias_variants: dict[str, list[str]]
) -> tuple[str, str | None]:
    product = spec["product"]
    canonical = product.get("alias_canonical")
    surface = (
        _preferred_alias_surface(canonical, alias_variants)
        if canonical
        else None
    )
    colloquial = surface or product["display"]
    return f"{spec['color']}{colloquial}", surface


def _alias_surfaces_in(
    text: str, alias_variants: dict[str, list[str]]
) -> set[str]:
    return {
        surface
        for surfaces in alias_variants.values()
        for surface in surfaces
        if surface in text
    }


def _anchor_queries() -> list[dict[str, Any]]:
    """Assign stable per-type query ids to the hand-written anchors."""
    sequence = {"exact": 1, "synonym": 1, "missing": 1}
    queries: list[dict[str, Any]] = []
    for query_type, group, text in _ANCHOR_QUERIES:
        seq = sequence[query_type]
        sequence[query_type] = seq + 1
        queries.append(
            {
                "query_id": f"{query_type}-{seq:02d}",
                "query": text,
                "query_type": query_type,
                "expected_item_ids": _group_ids(group),
                "handwritten": True,
            }
        )
    return queries


def _generated_queries(
    specs: list[dict[str, Any]],
    alias_variants: dict[str, list[str]],
    used_alias_surfaces: set[str],
) -> list[dict[str, Any]]:
    """Template-generated queries for groups 14..62 + 7 no-match negatives."""
    queries: list[dict[str, Any]] = []

    # exact: 17 generated queries (ids exact-05 .. exact-21)
    for offset, group in enumerate(range(14, 31)):
        spec = specs[group]
        template = _EXACT_QUERY_TEMPLATES[offset % len(_EXACT_QUERY_TEMPLATES)]
        queries.append(
            {
                "query_id": f"exact-{offset + 5:02d}",
                "query": template.format(
                    location=spec["location"],
                    desc=_display_desc(spec["product"], spec["color"]),
                    feature=spec["feature"],
                ),
                "query_type": "exact",
                "expected_item_ids": _group_ids(group),
                "handwritten": False,
            }
        )

    # synonym: 22 generated queries (ids synonym-07 .. synonym-28)
    for offset, group in enumerate(range(31, 53)):
        spec = specs[group]
        template = _SYNONYM_QUERY_TEMPLATES[
            offset % len(_SYNONYM_QUERY_TEMPLATES)
        ]
        location_alias, location_surface = _alias_location(
            spec["location"], alias_variants
        )
        name_alias, name_surface = _name_alias(spec, alias_variants)
        if location_surface is not None:
            used_alias_surfaces.add(location_surface)
        if name_surface is not None:
            used_alias_surfaces.add(name_surface)
        queries.append(
            {
                "query_id": f"synonym-{offset + 7:02d}",
                "query": template.format(
                    location_alias=location_alias,
                    name_alias=name_alias,
                    feature=spec["feature"],
                ),
                "query_type": "synonym",
                "expected_item_ids": _group_ids(group),
                "handwritten": False,
            }
        )

    # missing: 10 generated queries (ids missing-05 .. missing-14)
    for offset, group in enumerate(range(53, 63)):
        spec = specs[group]
        template = _MISSING_QUERY_TEMPLATES[
            offset % len(_MISSING_QUERY_TEMPLATES)
        ]
        queries.append(
            {
                "query_id": f"missing-{offset + 5:02d}",
                "query": template.format(
                    desc=_display_desc(spec["product"], spec["color"]),
                    feature=spec["feature"],
                    time_hint=_MISSING_TIME_HINTS[offset],
                ),
                "query_type": "missing",
                "expected_item_ids": _group_ids(group),
                "handwritten": False,
            }
        )

    # no_match: 7 negative queries whose products are absent from the catalog.
    for offset, (desc, feature) in enumerate(_NO_MATCH_NEEDLES):
        template = _NO_MATCH_TEMPLATES[offset % len(_NO_MATCH_TEMPLATES)]
        queries.append(
            {
                "query_id": f"no_match-{offset + 1:02d}",
                "query": template.format(
                    desc=desc,
                    feature=feature,
                    time_hint=_MISSING_TIME_HINTS[offset],
                    location=_EVAL_LOCATIONS[offset % len(_EVAL_LOCATIONS)],
                ),
                "query_type": "no_match",
                "expected_item_ids": [],
                "handwritten": False,
            }
        )

    return queries


def build_eval_dataset(seed: int = 42) -> dict[str, Any]:
    """Return the deterministic 280-item / 70-query evaluation dataset."""
    alias_variants = _load_campus_alias_variants()
    specs = _eval_specs(seed)

    items = [_eval_item(spec, variant) for spec in specs for variant in range(4)]

    generated_alias_surfaces: set[str] = set()
    queries = _anchor_queries() + _generated_queries(
        specs, alias_variants, generated_alias_surfaces
    )
    anchor_alias_surfaces: set[str] = set()
    for query in queries:
        if query["query_type"] == "synonym" and query["handwritten"]:
            anchor_alias_surfaces |= _alias_surfaces_in(
                query["query"], alias_variants
            )
    synonym_alias_surfaces = sorted(
        generated_alias_surfaces | anchor_alias_surfaces
    )

    type_counts = {
        query_type: sum(
            1 for query in queries if query["query_type"] == query_type
        )
        for query_type in QUERY_TYPE_COUNTS
    }

    return {
        "meta": {
            "seed": seed,
            "generator": "scripts/synth_eval_data.py",
            "alias_source": "data/campus.json",
            "description": "校园失物招领分层评测集：280 条合成物品 + 70 条合成/手写查询",
            "counts": {
                "items": len(items),
                "queries": len(queries),
                "query_types": type_counts,
                "handwritten": sum(1 for query in queries if query["handwritten"]),
            },
            "item_groups": len(specs),
            "items_per_group": 4,
            "generated_synonym_alias_surfaces": sorted(generated_alias_surfaces),
            "synonym_alias_surfaces": synonym_alias_surfaces,
            "disclaimer": DISCLAIMER,
        },
        "items": items,
        "queries": queries,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # newline="\n" keeps the committed files LF even when generated on Windows.
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate the demo seed and eval dataset JSON files."
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir",
        default=str(DATA_DIR),
        help="directory receiving demo_seed.json and eval_dataset.json",
    )
    args = parser.parse_args(argv)
    output_dir = Path(args.output_dir)

    demo = build_demo_seed()
    eval_data = build_eval_dataset(seed=args.seed)
    _write_json(output_dir / DEMO_SEED_PATH.name, demo)
    _write_json(output_dir / EVAL_DATASET_PATH.name, eval_data)

    print(
        f"wrote {DEMO_SEED_PATH.name}: {len(demo)} items "
        f"(found={sum(1 for item in demo if item['post_type'] == 'found')})"
    )
    print(
        f"wrote {EVAL_DATASET_PATH.name}: {len(eval_data['items'])} items, "
        f"{len(eval_data['queries'])} queries "
        f"({eval_data['meta']['counts']['query_types']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
