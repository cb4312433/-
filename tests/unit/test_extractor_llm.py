"""TDD tests for the hybrid (rule + text LLM + vision) extractor (Task 2).

The rule extractor (M0 ``extract``) must stay untouched and importable; the
async ``Extractor`` class extends it without ever raising on LLM/vision
failures.
"""
from __future__ import annotations

from backend.app.config import Settings
from backend.app.schemas import ItemAttributes
from backend.app.services.extractor import Extractor, build_extractor
from backend.app.services.extractor import extract as rule_extract
from backend.app.services.llm_client import LLMError


class FakeTextLLM:
    """Duck-typed stand-in for ``LLMClient.chat_json``."""

    def __init__(self, payload=None, error: Exception | None = None):
        self.payload = payload
        self.error = error
        self.calls: list[dict] = []

    async def chat_json(self, *, system: str, user: str, images=None):
        self.calls.append({"system": system, "user": user, "images": images})
        if self.error is not None:
            raise self.error
        return self.payload


class FakeVisionAnalyzer:
    """Duck-typed stand-in for ``VisionAnalyzer.extract_features``."""

    def __init__(self, features=None, error: Exception | None = None):
        self.features = features
        self.error = error
        self.calls: list[str] = []

    async def extract_features(self, image_path: str):
        self.calls.append(image_path)
        if self.error is not None:
            raise self.error
        return self.features


def _image(tmp_path) -> str:
    image = tmp_path / "photo.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    return str(image)


def test_m0_rule_extract_function_is_unchanged():
    payload = rule_extract("我的黑色耳机掉在教学楼B栋-3楼")

    assert set(payload) == {"attributes", "missing_fields", "method", "raw_text"}
    assert payload["method"] == "rule"
    assert payload["raw_text"] == "我的黑色耳机掉在教学楼B栋-3楼"
    assert payload["attributes"]["category"] == "电子数码"
    assert payload["attributes"]["color"] == "黑色"
    assert payload["attributes"]["location_norm"] == "教学楼B栋-3楼"


def test_rule_extract_resolves_campus_location_aliases_and_cn_floors():
    payload = rule_extract("昨天下午在图书馆三楼丢了一副黑色索尼耳机")

    assert payload["attributes"]["category"] == "电子数码"
    assert payload["attributes"]["brand"] == "索尼"
    assert payload["attributes"]["color"] == "黑色"
    assert payload["attributes"]["location_norm"] == "图文信息中心-3楼"
    assert payload["missing_fields"] == []


async def test_rule_only_extractor_returns_extract_result_contract():
    extractor = Extractor()
    result = await extractor.extract(raw_text="我的黑色耳机掉在教学楼B栋-3楼")

    assert result.method == "rule"
    assert result.raw_text == "我的黑色耳机掉在教学楼B栋-3楼"
    assert result.warnings == []
    assert result.attributes.category == "电子数码"
    assert result.attributes.color == "黑色"
    assert result.attributes.location_norm == "教学楼B栋-3楼"
    assert result.missing_fields == []


async def test_existing_attributes_fill_gaps_in_rule_result():
    extractor = Extractor()
    existing = ItemAttributes(
        category="电子数码",
        color=None,
        location_norm="图文信息中心-2楼",
    )
    result = await extractor.extract(raw_text="我捡到一个东西", existing=existing)

    assert result.method == "rule"
    assert result.attributes.category == "电子数码"
    assert result.attributes.location_norm == "图文信息中心-2楼"
    assert result.missing_fields == ["color"]


async def test_legal_llm_json_overrides_rule_and_recomputes_missing_fields():
    llm = FakeTextLLM(
        payload={
            "category": "电子数码",
            "brand": "索尼",
            "model": "WH-1000XM5",
            "color": "白色",
            "distinctive_features": "耳罩上贴了星星贴纸",
            "location_norm": "图文信息中心-2楼",
            "time_hint": "今天下午",
            "visual_caption": "白色头戴式耳机，耳罩上贴了星星贴纸",
        }
    )
    extractor = Extractor(text_llm=llm)
    result = await extractor.extract(raw_text="黑色耳机掉在图书馆")

    assert result.method == "llm"
    assert result.attributes.color == "白色"  # LLM non-null wins over rule
    assert result.attributes.brand == "索尼"
    assert result.attributes.location_norm == "图文信息中心-2楼"
    assert result.visual_caption == "白色头戴式耳机，耳罩上贴了星星贴纸"
    assert result.missing_fields == []
    assert len(llm.calls) == 1

    prompt = llm.calls[0]["system"] + "\n" + llm.calls[0]["user"]
    assert "电子数码" in prompt  # campus category dictionary present
    assert "图文信息中心" in prompt  # campus region dictionary present
    assert "secret_clue" not in prompt
    assert "contact_info" not in prompt
    assert "138" not in prompt


async def test_llm_parse_failure_falls_back_with_warning():
    llm = FakeTextLLM(error=LLMError("invalid json", kind="parse"))
    extractor = Extractor(text_llm=llm)
    result = await extractor.extract(raw_text="黑色耳机掉在教学楼B栋-3楼")

    assert result.method == "llm_fallback"
    assert "llm_parse_failed" in result.warnings
    assert result.attributes.color == "黑色"  # rule result preserved
    assert result.missing_fields == []


async def test_llm_transport_failure_falls_back_with_warning():
    llm = FakeTextLLM(error=LLMError("timeout"))
    extractor = Extractor(text_llm=llm)
    result = await extractor.extract(raw_text="黑色耳机掉在教学楼B栋-3楼")

    assert result.method == "llm_fallback"
    assert "llm_call_failed" in result.warnings
    assert result.attributes.category == "电子数码"


async def test_invalid_llm_output_falls_back_with_warning():
    llm = FakeTextLLM(payload={"color": {"nested": "黑色"}, "category": "电子数码"})
    extractor = Extractor(text_llm=llm)
    result = await extractor.extract(raw_text="黑色耳机掉在教学楼B栋-3楼")

    assert result.method == "llm_fallback"
    assert "llm_invalid_output" in result.warnings
    assert result.attributes.color == "黑色"


async def test_unexpected_llm_exception_never_reaches_caller():
    llm = FakeTextLLM(error=RuntimeError("sdk exploded"))
    extractor = Extractor(text_llm=llm)
    result = await extractor.extract(raw_text="黑色耳机掉在教学楼B栋-3楼")

    assert result.method == "llm_fallback"
    assert "llm_call_failed" in result.warnings
    assert result.attributes.location_norm == "教学楼B栋-3楼"


async def test_image_without_vision_client_warns_and_keeps_text_method(tmp_path):
    image = _image(tmp_path)
    extractor = Extractor()
    result = await extractor.extract(raw_text="黑色耳机掉在教学楼B栋-3楼", image_path=image)

    assert result.method == "rule"
    assert "vision_skipped_no_key" in result.warnings


async def test_vision_only_fills_fields_rule_left_empty(tmp_path):
    image = _image(tmp_path)
    vision = FakeVisionAnalyzer(
        features={
            "color": "白色",
            "category": "电子数码",
            "distinctive_features": "外壳有明显的划痕",
            "brand": "华为",
            "visible_text": "HUAWEI",
            "secret_clue": "金色贴纸",
            "contact_info": "13800001111",
        }
    )
    extractor = Extractor(vision_analyzer=vision)
    raw_text = "黑色AirPods Pro 掉在教学楼B栋-3楼"
    rule_attributes = rule_extract(raw_text)["attributes"]
    assert rule_attributes["category"] is None  # precondition: an empty field

    result = await extractor.extract(raw_text=raw_text, image_path=image)

    assert result.method == "llm_vision"
    # Only the empty field was filled; text-derived fields are preserved.
    assert result.attributes.category == "电子数码"
    assert result.attributes.color == rule_attributes["color"] == "黑色"
    assert result.attributes.distinctive_features == rule_attributes["distinctive_features"]
    assert result.attributes.brand == "AirPods"  # vision brand is never merged
    assert len(vision.calls) == 1
    assert vision.calls[0] == image


async def test_vision_never_overrides_existing_rule_fields(tmp_path):
    image = _image(tmp_path)
    vision = FakeVisionAnalyzer(
        features={
            "color": "白色",
            "category": "生活用品",
            "distinctive_features": "外壳有明显的划痕",
            "brand": "华为",
            "visible_text": "HUAWEI",
        }
    )
    extractor = Extractor(vision_analyzer=vision)
    raw_text = "黑色耳机掉在图书馆"
    rule_attributes = rule_extract(raw_text)["attributes"]

    result = await extractor.extract(raw_text=raw_text, image_path=image)

    assert result.method == "llm_vision"
    assert result.attributes.color == rule_attributes["color"] == "黑色"
    assert result.attributes.category == rule_attributes["category"] == "电子数码"
    assert result.attributes.distinctive_features == rule_attributes[
        "distinctive_features"
    ]
    assert result.attributes.brand is None  # not in the allowed vision merge set


async def test_vision_failure_degrades_with_warning(tmp_path):
    image = _image(tmp_path)
    vision = FakeVisionAnalyzer(error=LLMError("vision endpoint down"))
    extractor = Extractor(vision_analyzer=vision)
    result = await extractor.extract(raw_text="黑色耳机掉在教学楼B栋-3楼", image_path=image)

    assert result.method == "rule"
    assert "vision_call_failed" in result.warnings


async def test_vision_use_marks_method_even_when_features_are_empty(tmp_path):
    image = _image(tmp_path)
    vision = FakeVisionAnalyzer(features={})
    extractor = Extractor(vision_analyzer=vision)
    result = await extractor.extract(raw_text="黑色耳机掉在教学楼B栋-3楼", image_path=image)

    assert result.method == "llm_vision"
    assert result.missing_fields == []  # rule attributes remain intact


async def test_missing_image_file_warns_instead_of_calling_vision(tmp_path):
    vision = FakeVisionAnalyzer(features={"color": "白色"})
    extractor = Extractor(vision_analyzer=vision)
    result = await extractor.extract(
        raw_text="黑色耳机掉在教学楼B栋-3楼", image_path=str(tmp_path / "nope.png")
    )

    assert "image_not_found" in result.warnings
    assert vision.calls == []
    assert result.method == "rule"


async def test_vision_caption_is_returned_and_stored_only_when_text_left_it_empty(
    tmp_path,
):
    image = _image(tmp_path)
    vision = FakeVisionAnalyzer(
        features={
            "color": "白色",
            "category": "电子数码",
            "distinctive_features": "外壳有明显的划痕",
            "visible_text": "HUAWEI",
            "visual_caption": "白色耳机盒，盒盖边缘有一道浅划痕",
        }
    )
    extractor = Extractor(vision_analyzer=vision)

    result = await extractor.extract(
        raw_text="黑色耳机掉在教学楼B栋-3楼", image_path=image
    )

    assert result.visual_caption == "白色耳机盒，盒盖边缘有一道浅划痕"
    assert result.method == "llm_vision"


async def test_text_llm_caption_is_preferred_and_vision_only_fills_an_empty_caption(
    tmp_path,
):
    image = _image(tmp_path)
    text_llm = FakeTextLLM(
        payload={
            "category": "电子数码",
            "visual_caption": "文字描述概括：深色头戴式耳机",
        }
    )
    vision = FakeVisionAnalyzer(features={"visual_caption": "图片描述：白色耳机盒"})
    extractor = Extractor(text_llm=text_llm, vision_analyzer=vision)

    result = await extractor.extract(
        raw_text="黑色耳机掉在教学楼B栋-3楼", image_path=image
    )

    # LLM captions win; vision is a "只补" fallback and never overwrites.
    assert result.visual_caption == "文字描述概括：深色头戴式耳机"
    assert result.method == "llm_vision"


async def test_visual_caption_stays_none_when_neither_model_returns_one(tmp_path):
    image = _image(tmp_path)
    text_llm = FakeTextLLM(payload={"category": "电子数码"})
    vision = FakeVisionAnalyzer(features={"color": "白色"})
    extractor = Extractor(text_llm=text_llm, vision_analyzer=vision)

    result = await extractor.extract(
        raw_text="黑色耳机掉在教学楼B栋-3楼", image_path=image
    )

    assert result.visual_caption is None


async def test_visual_caption_is_none_for_text_only_rule_extraction():
    result = await Extractor().extract(raw_text="黑色耳机掉在教学楼B栋-3楼")

    assert result.visual_caption is None


def test_build_extractor_wires_clients_from_settings_only_when_enabled():
    disabled = build_extractor(Settings(), None, None)
    assert disabled.text_llm is None
    assert disabled.vision_analyzer is None

    text_llm = FakeTextLLM(payload={})
    vision_llm = object()
    enabled = build_extractor(Settings(), text_llm, vision_llm)
    assert enabled.text_llm is text_llm
    assert enabled.vision_analyzer is not None
