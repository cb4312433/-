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

from pydantic import ValidationError

from ..config import Settings
from ..schemas import ExtractResult, ItemAttributes
from .llm_client import LLMError, build_text_llm, build_vision_llm
from .vision import build_vision_analyzer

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


_CN_FLOOR_DIGITS = {
    "十": "10", "十一": "11", "十二": "12", "十三": "13", "十四": "14",
    "十五": "15", "十六": "16", "十七": "17", "十八": "18", "十九": "19",
    "二十": "20", "一": "1", "二": "2", "两": "2", "三": "3", "四": "4",
    "五": "5", "六": "6", "七": "7", "八": "8", "九": "9",
}
_CN_FLOOR_RE = re.compile(r"(二十|十[一二三四五六七八九]?|[一二两三四五六七八九])[楼层]")


def _normalize_location_text(text: str, location_aliases: dict[str, str] | None) -> str:
    """Normalize campus location aliases and Chinese floor numerals in one pass."""
    normalized = text
    if location_aliases:
        ordered = [s for s in sorted(location_aliases, key=len, reverse=True) if s and location_aliases[s]]
        if ordered:
            lookup = {s.lower(): location_aliases[s] for s in ordered}
            pattern = re.compile("|".join(re.escape(s) for s in ordered), flags=re.I)
            normalized = pattern.sub(lambda m: lookup[m.group(0).lower()], normalized)
    return _CN_FLOOR_RE.sub(lambda m: f"{_CN_FLOOR_DIGITS[m.group(1)]}楼", normalized)


def detect_location(
    text: str,
    regions: list[dict],
    *,
    location_aliases: dict[str, str] | None = None,
) -> str | None:
    """拿校园地点词典做最长匹配：先找具体区域，再找楼层，最后找楼"""
    normalized = _normalize_location_text(text, location_aliases)
    best = None
    best_len = 0
    for r in regions:
        name = r["name"]
        # "教学楼B栋-3楼-301教室" 这类名字里，取后半段作为可匹配词；同时兼容去掉连字符的别名拼写
        parts = name.split("-")
        candidates = [name, name.replace("-", "")] + parts[1:]
        for cand in candidates:
            if not cand:
                continue
            if (cand in text or cand in normalized) and len(cand) > best_len:
                best, best_len = name, len(cand)
    return best


def extract(text: str) -> dict:
    campus = load_campus()
    regions = campus.get("regions", [])
    location_aliases = (campus.get("aliases") or {}).get("locations") or {}

    attrs = {
        "category": detect_category(text),
        "brand": detect_brand(text),
        "model": detect_model(text),
        "color": detect_color(text),
        "distinctive_features": None,
        "location_norm": detect_location(text, regions, location_aliases=location_aliases),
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


# ---------------------------------------------------------------------------
# Hybrid extractor (Task 2): rule -> TEXT_LLM -> VISION_LLM, always degradable.
# The M0 ``extract(text)`` function above stays untouched; ``POST /agent/extract``
# keeps using it and remains rule-only.
# ---------------------------------------------------------------------------

_FIELD_NAMES = (
    "category",
    "brand",
    "model",
    "color",
    "distinctive_features",
    "location_norm",
    "time_hint",
)
_MISSING_KEY_FIELDS = ("category", "color", "location_norm")
# Only these public visual fields may be merged from the vision analyzer.
_VISION_MERGE_FIELDS = ("distinctive_features", "color", "category")
_VISUAL_CAPTION_FIELD = "visual_caption"
_RULE_EXTRACT = extract
_UNSET = object()


def _optional_caption(payload: object) -> str | None:
    """Extract a non-empty ``visual_caption`` string from an LLM JSON object."""
    if not isinstance(payload, dict):
        return None
    value = payload.get(_VISUAL_CAPTION_FIELD)
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned or None


def _merge_non_empty(target: ItemAttributes, source: ItemAttributes) -> None:
    """Overlay every non-empty source field onto target (LLM over rule)."""
    for field in _FIELD_NAMES:
        value = getattr(source, field)
        if value is not None and value.strip():
            setattr(target, field, value.strip())


def _llm_attributes(payload: object) -> ItemAttributes:
    """Validate an LLM JSON object against the strict public attribute schema."""
    if not isinstance(payload, dict):
        raise TypeError("LLM JSON payload was not an object")
    fields = {name: payload[name] for name in _FIELD_NAMES if name in payload}
    return ItemAttributes.model_validate(fields)


class Extractor:
    """Rule-first extractor that optionally augments with text/vision LLMs.

    Prompts only receive the campus category/region dictionary, the raw public
    description and already-known public attributes.  ``secret_clue`` and
    contact information are not even parameters here, so they can never leak
    into a prompt.
    """

    def __init__(
        self,
        text_llm=None,
        vision_analyzer=None,
        *,
        categories: list[str] | None = None,
        regions: list[dict] | None = None,
    ) -> None:
        self.text_llm = text_llm
        self.vision_analyzer = vision_analyzer

        campus = load_campus()
        self.categories = (
            list(categories) if categories is not None else list(campus.get("categories") or [])
        )
        region_entries = regions if regions is not None else campus.get("regions", [])
        self.region_names = [
            str(entry["name"])
            for entry in region_entries
            if isinstance(entry, dict) and entry.get("name")
        ]
        self.system_prompt = self._build_system_prompt()

    def _build_system_prompt(self) -> str:
        categories = "、".join(self.categories) or "其他"
        regions = "、".join(self.region_names) or "（无）"
        return (
            "你是校园失物招领系统的物品信息抽取器。"
            "只输出一个 JSON 对象，不要输出 Markdown 代码围栏、解释或多余文本。"
            f"字段固定为：{'、'.join(_FIELD_NAMES)}；无法判断的字段填 null。"
            "若输入包含图片或可客观概括的描述，可额外输出 visual_caption（一段客观的"
            "可见特征摘要，如材质、贴纸、挂件、划痕）；没有依据时填 null，严禁编造。"
            f"category 只能取以下校园品类之一：{categories}。"
            f"location_norm 优先从以下校园地点中选择最具体的一个：{regions}。"
            "只依据用户描述和已知公开属性，严禁编造，严禁输出任何隐私信息。"
        )

    @staticmethod
    def _user_prompt(raw_text: str, attrs: ItemAttributes) -> str:
        known = {
            name: getattr(attrs, name)
            for name in _FIELD_NAMES
            if getattr(attrs, name)
        }
        return (
            f"用户描述：{raw_text}\n"
            f"已知公开属性：{json.dumps(known, ensure_ascii=False)}"
        )

    async def extract(
        self,
        *,
        raw_text: str,
        image_path: str | None = None,
        existing: ItemAttributes | None = None,
    ) -> ExtractResult:
        warnings: list[str] = []
        method = "rule"
        visual_caption: str | None = None

        rule_payload = _RULE_EXTRACT(raw_text)
        attrs = ItemAttributes(**rule_payload["attributes"])

        if existing is not None:
            # Previous clarification answers fill gaps but never overwrite what
            # the current raw text already established.
            for field in _FIELD_NAMES:
                if getattr(attrs, field) is None:
                    previous = getattr(existing, field)
                    if previous:
                        setattr(attrs, field, previous)

        if self.text_llm is not None:
            llm_payload: object = None
            llm_failure: str | None = None
            try:
                llm_payload = await self.text_llm.chat_json(
                    system=self.system_prompt,
                    user=self._user_prompt(raw_text, attrs),
                )
            except LLMError as exc:
                llm_failure = "parse" if exc.kind == "parse" else "call"
            except Exception:
                # Any client/SDK failure degrades; extraction never crashes.
                llm_failure = "call"

            if llm_failure == "parse":
                warnings.append("llm_parse_failed")
                method = "llm_fallback"
            elif llm_failure == "call":
                warnings.append("llm_call_failed")
                method = "llm_fallback"
            else:
                try:
                    llm_attrs = _llm_attributes(llm_payload)
                except (ValidationError, TypeError, ValueError):
                    warnings.append("llm_invalid_output")
                    method = "llm_fallback"
                else:
                    _merge_non_empty(attrs, llm_attrs)
                    # A text-LLM caption is authoritative; the vision caption
                    # below only fills an empty one ("只补").
                    visual_caption = _optional_caption(llm_payload)
                    method = "llm"

        vision_used = False
        if image_path:
            image_file = Path(image_path)
            if not image_file.is_file():
                warnings.append("image_not_found")
            elif self.vision_analyzer is None:
                warnings.append("vision_skipped_no_key")
            else:
                features: object = None
                try:
                    features = await self.vision_analyzer.extract_features(str(image_path))
                except Exception:
                    # Vision is a bonus capability: never fail the extraction.
                    warnings.append("vision_call_failed")

                if isinstance(features, dict):
                    # The vision analyzer produced a usable result, so the
                    # extraction method reflects multimodal use even if every
                    # returned field was null.
                    vision_used = True
                    for field in _VISION_MERGE_FIELDS:
                        value = features.get(field)
                        current = getattr(attrs, field)
                        # "vision 只补": only fill fields that rule/text left empty.
                        if (
                            isinstance(value, str)
                            and value.strip()
                            and not (current or "").strip()
                        ):
                            setattr(attrs, field, value.strip())
                    caption = features.get(_VISUAL_CAPTION_FIELD)
                    if (
                        isinstance(caption, str)
                        and caption.strip()
                        and not (visual_caption or "").strip()
                    ):
                        # The vision caption is a fallback only: never overwrites
                        # a caption the text model already produced.
                        visual_caption = caption.strip()
                elif features is not None:
                    warnings.append("vision_invalid_output")

        if vision_used:
            method = "llm_vision"

        missing_fields = [
            field for field in _MISSING_KEY_FIELDS if not getattr(attrs, field)
        ]
        return ExtractResult(
            attributes=attrs,
            missing_fields=missing_fields,
            method=method,
            raw_text=raw_text,
            warnings=warnings,
            visual_caption=visual_caption,
        )


def build_extractor(
    settings: Settings,
    text_llm=_UNSET,
    vision_llm=_UNSET,
) -> Extractor:
    """Wire settings + already-built clients into an :class:`Extractor`.

    Explicitly passing ``None`` disables that adapter; omitting the argument
    builds it from settings when configured.
    """
    if text_llm is _UNSET:
        text_llm = build_text_llm(settings)
    if vision_llm is _UNSET:
        vision_llm = build_vision_llm(settings)

    return Extractor(
        text_llm=text_llm,
        vision_analyzer=build_vision_analyzer(vision_llm),
    )
