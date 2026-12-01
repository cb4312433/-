"""Multimodal helpers: image data URIs + vision feature extraction.

The vision LLM is optional (design §9.2): every function here is only called
when ``VISION_LLM_*`` is configured, and callers are expected to degrade to
text-only extraction.  No prompt ever receives ``secret_clue`` or contact
information.
"""
from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any

from .llm_client import LLMClient

_MAX_IMAGE_SIDE = 1024
_JPEG_QUALITY = 85
_RECOMPRESS_MIN_BYTES = 256 * 1024

_MIME_BY_SUFFIX = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
}
_DEFAULT_MIME = "application/octet-stream"
_FEATURE_KEYS = (
    "color",
    "category",
    "distinctive_features",
    "visible_text",
    "visual_caption",
)

_FALLBACK_CATEGORIES = [
    "电子数码",
    "数码配件",
    "证件卡片",
    "学习用品",
    "服饰箱包",
    "生活用品",
    "运动器材",
    "其他",
]


def encode_image_data_uri(
    path: str | Path,
    *,
    max_side: int = _MAX_IMAGE_SIDE,
    quality: int = _JPEG_QUALITY,
) -> str:
    """Return ``data:{mime};base64,{payload}``, shrinking oversized photos safely."""
    image_path = Path(path)
    raw_bytes = image_path.read_bytes()
    mime = _MIME_BY_SUFFIX.get(image_path.suffix.lower(), _DEFAULT_MIME)

    try:
        from PIL import Image, ImageOps

        with Image.open(io.BytesIO(raw_bytes)) as opened:
            if max(opened.size) > max_side or len(raw_bytes) > _RECOMPRESS_MIN_BYTES:
                img = ImageOps.exif_transpose(opened)
                if img.mode in {"RGBA", "LA"} or (
                    img.mode == "P" and "transparency" in img.info
                ):
                    rgba = img.convert("RGBA")
                    bg = Image.new("RGB", rgba.size, (255, 255, 255))
                    bg.paste(rgba, mask=rgba.split()[-1])
                    img = bg
                elif img.mode != "RGB":
                    img = img.convert("RGB")
                img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=quality, optimize=True)
                compressed = buf.getvalue()
                if len(compressed) < len(raw_bytes):
                    raw_bytes = compressed
                    mime = "image/jpeg"
    except Exception:  # noqa: BLE001 - keep raw bytes for fake test files or unsupported images
        pass

    payload = base64.b64encode(raw_bytes).decode("ascii")
    return f"data:{mime};base64,{payload}"


def _load_categories() -> list[str]:
    data_path = Path(__file__).resolve().parents[3] / "data" / "campus.json"
    try:
        data = json.loads(data_path.read_text(encoding="utf-8"))
        categories = data.get("categories") or []
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        categories = []
    values = [str(value) for value in categories if str(value).strip()]
    return values or list(_FALLBACK_CATEGORIES)


def _as_optional_text(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned or None


def _as_bool(value: Any, *, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "yes", "1", "是", "同一件", "same"}:
            return True
        if lowered in {"false", "no", "0", "否", "不同", "different"}:
            return False
    return default


def _as_confidence(value: Any) -> float:
    try:
        confidence = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, confidence))


class VisionAnalyzer:
    """Feature extraction / cross-check facade backed by a vision ``LLMClient``."""

    def __init__(self, llm: LLMClient, *, categories: list[str] | None = None) -> None:
        self.llm = llm
        self.categories = list(categories) if categories else _load_categories()

    def _system_prompt(self) -> str:
        joined = "、".join(self.categories)
        return (
            "你是校园失物招领系统的视觉特征抽取器。"
            "只输出一个 JSON 对象，不要输出 Markdown 代码围栏或解释。"
            "字段固定为 color、category、distinctive_features、visible_text、visual_caption。"
            f"category 只能取以下之一：{joined}。"
            "distinctive_features 描述可见的贴纸、划痕、挂件、图案等特征；"
            "visible_text 只记录图片中清晰可见的文字；"
            "visual_caption 必须输出一段客观的图片描述，覆盖材质、颜色、贴纸、挂件、"
            "划痕、屏幕上文字等可见信息，供检索摘要使用。"
            "无法判断的字段填 null，严禁猜测或编造。"
        )

    async def extract_features(self, image_path: str) -> dict[str, Any]:
        """Return ``color/category/distinctive_features/visible_text/visual_caption``."""
        data_uri = encode_image_data_uri(image_path)
        payload = await self.llm.chat_json(
            system=self._system_prompt(),
            user="请分析这张物品图片，按规定字段输出 JSON。",
            images=[data_uri],
        )
        features: dict[str, Any] = {}
        for key in _FEATURE_KEYS:
            value = payload.get(key)
            if key == "visible_text" and not isinstance(value, str):
                value = None
            features[key] = _as_optional_text(value)
        return features

    async def cross_check(self, query_image: str, candidate_image: str) -> dict[str, Any]:
        """Compare two images, returning ``same_item/confidence/reason``."""
        payload = await self.llm.chat_json(
            system=(
                "你是校园失物招领系统的多图核对器。只输出一个 JSON 对象："
                '{"same_item": true/false, "confidence": 0~1, "reason": "简短依据"}。'
                "不要输出 Markdown 代码围栏或解释。"
            ),
            user="这两张图里的是同一件物品吗？请给出 JSON 结论。",
            images=[
                encode_image_data_uri(query_image),
                encode_image_data_uri(candidate_image),
            ],
        )
        return {
            "same_item": _as_bool(payload.get("same_item")),
            "confidence": _as_confidence(payload.get("confidence")),
            "reason": _as_optional_text(payload.get("reason")) or "",
        }


def build_vision_analyzer(vision_llm: LLMClient | None) -> VisionAnalyzer | None:
    """Return ``None`` when no vision LLM is configured (text-only degradation)."""
    if vision_llm is None:
        return None
    return VisionAnalyzer(vision_llm)
