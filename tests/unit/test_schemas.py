"""Contract tests for backend/app/schemas.py (TDD)."""
from __future__ import annotations

import uuid

from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.schemas import (
    ClaimCreate,
    ClaimStatus,
    ExtractResult,
    ItemAttributes,
    ItemStatus,
    MatchResult,
    PostCreate,
    PostType,
    PublicItem,
    ResumeRequest,
    ThreadState,
    VerificationMethod,
)


def test_enums_have_exact_contract_values():
    assert {item.value for item in PostType} == {"lost", "found"}
    assert {item.value for item in ItemStatus} == {"open", "pending_claim", "resolved"}
    assert {item.value for item in ClaimStatus} == {"pending", "passed", "rejected"}
    assert {item.value for item in VerificationMethod} == {
        "exact",
        "keyword",
        "llm",
        "manual_demo",
    }


def test_item_attributes_field_names_are_unchanged_from_m0():
    attrs = ItemAttributes()

    assert list(attrs.model_dump().keys()) == [
        "category",
        "brand",
        "model",
        "color",
        "distinctive_features",
        "location_norm",
        "time_hint",
    ]


def test_extract_result_warnings_default_is_independent_list():
    first = ExtractResult(
        attributes=ItemAttributes(category="电子数码"),
        missing_fields=["color"],
        method="rule",
        raw_text="AirPods",
    )
    second = ExtractResult(attributes=ItemAttributes(), raw_text="x")

    assert first.warnings == []
    first.warnings.append("boom")
    assert second.warnings == []


def test_api_models_construct_with_documented_fields():
    target_id = str(uuid.uuid4())

    post = PostCreate(
        post_type=PostType.found,
        raw_text="捡到一副AirPods Pro",
        contact_info="13800001111",
        secret_clue="贴了蓝色贴纸",
    )
    claim = ClaimCreate(
        target_item_id=target_id,
        claimant_demo_id="student_a",
        source_item_id=None,
    )
    resume = ResumeRequest(answer="蓝色的")
    public = PublicItem(
        id=target_id,
        post_type=PostType.found,
        status=ItemStatus.open,
        raw_text="捡到一副AirPods Pro",
        structured_attrs=ItemAttributes(brand="苹果", model="AirPods Pro"),
        has_secret_clue=True,
    )
    match = MatchResult(item_id=target_id, score=88.5, reason="同品牌同型号")
    state = ThreadState(
        status="interrupted",
        node="wait_claim_confirmation",
        question="你的耳机有什么独特标记？",
        allowed_actions=["resume"],
    )

    assert post.secret_clue == "贴了蓝色贴纸"
    assert claim.match_score is None
    assert resume.manual_approve is False
    assert public.has_secret_clue is True
    assert match.score == 88.5
    assert state.status == "interrupted"


def test_m0_extract_endpoint_keeps_working():
    client = TestClient(app)

    response = client.post(
        "/agent/extract",
        json={"text": "我的黑色AirPods Pro 掉在教学楼B栋-3楼"},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["method"] == "rule"
    assert payload["raw_text"] == "我的黑色AirPods Pro 掉在教学楼B栋-3楼"
    assert payload["warnings"] == []
