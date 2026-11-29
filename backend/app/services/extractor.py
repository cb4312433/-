"""规则版抽取器（M0 baseline）

作用：不依赖任何大模型，先把"文本 → 结构化属性"这条路跑通。
以后接入大模型时，只换这个函数，接口契约不变 —— 这就是"可对比的两套实现"。

它干的事：
1. 品类：用关键词词典匹配
2. 颜色：颜色词表
3. 型号：正则（含数字的字母串，如 WH-1000XM5 / G304）
4. 品牌：品牌词表
5. 地点：拿校园地点词典做最长匹配（教学楼B栋-3楼 这种）
6. 独特特征：把去掉以上信息后的剩余描述留着
"""
import json
import re
from pathlib import Path

# 这个文件在 backend/app/services/ 下：
#   parents[0]=services  [1]=app  [2]=backend  [3]=campus-agent
DATA = Path(__file__).resolve().parents[3] / "data" / "campus.json"

COLORS = ["黑色", "白色", "红色", "蓝色", "绿色", "黄色", "灰色", "银色", "粉色", "透明", "金色", "紫色"]

BRANDS = ["索尼", "罗技", "小米", "华为", "苹果", "联想", "戴尔", "惠普", "荣耀", "OPPO", "vivo",
          "AirPods", "iPhone", "iPad", "Kindle", "三星", "雷蛇", "华硕", "机械师", "倍思", "绿联"]

# 品类关键词
CATEGORY_RULES = {
    "电子数码": ["耳机", "手机", "电脑", "笔记本(?!本子)", "平板", "iPad", "kindle", "手表", "手环", "键盘", "鼠标"],
    "数码配件": ["数据线", "充电器", "充电线", "手机壳", "钢化膜", "充电盒", "耳塞", "转接头"],
    "证件卡片": ["学生证", "身份证", "一卡通", "饭卡", "水卡", "银行卡", "证件", "校园卡"],
    "学习用品": ["教材", "课本", "U盘", "计算器", "笔", "笔记本子", "尺子", "草稿"],
    "服饰箱包": ["双肩包", "书包", "卫衣", "外套", "帽子", "围巾", "手套", "鞋", "袜子", "背包"],
    "生活用品": ["雨伞", "伞", "水杯", "保温杯", "钥匙", "眼镜", "饭盒", "纸巾", "口罩"],
    "运动器材": ["羽毛球", "球拍", "跳绳", "护腕", "水壶", "篮球", "足球"],
}

MODEL_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-]{0,}\d[A-Za-z0-9\-]*")


def load_campus():
    if DATA.exists():
        return json.loads(DATA.read_text(encoding="utf-8"))
    return {"regions": [], "categories": []}


def detect_category(text: str) -> str | None:
    for cat, words in CATEGORY_RULES.items():
        for w in words:
            if re.search(w, text, flags=re.I):
                return cat
    return None


def detect_color(text: str) -> str | None:
    for c in COLORS:
        if c in text:
            return c
    return None


def detect_model(text: str) -> str | None:
    for m in MODEL_RE.findall(text):
        norm = m.upper()
        if len(norm) >= 3:
            return m
    return None


def detect_brand(text: str) -> str | None:
    for b in BRANDS:
        if b.lower() in text.lower():
            return b
    return None


def detect_location(text: str, regions: list[dict]) -> str | None:
    """拿校园地点词典做最长匹配：先找具体区域，再找楼层，最后找楼"""
    best = None
    best_len = 0
    for r in regions:
        name = r["name"]
        short = None
        # "教学楼B栋-3楼-301教室" 这类名字里，取后半段作为可匹配词
        parts = name.split("-")
        candidates = [name] + parts[1:]
        for cand in candidates:
            if cand and cand in text and len(cand) > best_len:
                best, best_len = name, len(cand)
    return best


def extract(text: str) -> dict:
    campus = load_campus()
    regions = campus.get("regions", [])

    attrs = {
        "category": detect_category(text),
        "brand": detect_brand(text),
        "model": detect_model(text),
        "color": detect_color(text),
        "distinctive_features": None,
        "location_norm": detect_location(text, regions),
        "time_hint": None,
    }

    # 关键字段：缺了就进 missing_fields，M2 会据此追问
    missing = [k for k in ("category", "color", "location_norm") if not attrs.get(k)]

    # 特征：把品牌/型号/颜色/地点这些词从原文里剔掉，剩下的当"独特特征"
    feat = text
    for v in (attrs["brand"], attrs["model"], attrs["color"]):
        if v:
            feat = feat.replace(v, "")
    if attrs["location_norm"]:
        for part in attrs["location_norm"].split("-"):
            feat = feat.replace(part, "")
    feat = re.sub(r"[，。,\s]+", " ", feat).strip()
    attrs["distinctive_features"] = feat or None

    return {"attributes": attrs, "missing_fields": missing, "method": "rule", "raw_text": text}
