"""统一的物品属性结构（M0 的核心契约）与 M1-M5 API 契约。

为什么先用一个严格的 Pydantic 模型？
- 后面无论用"规则抽取"还是"大模型抽取"，**输出格式必须一样**
- 这样你可以把两种实现对比（eval 里正好是一组对照实验）
- 字段缺失就落在 missing_fields 里，驱动 M2 的"追问"
"""
from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# M0 contract: keep the seven field names exactly as-is.
# ---------------------------------------------------------------------------


class ItemAttributes(BaseModel):
    """从一段口语描述里抽出来的结构化属性"""
    category: str | None = Field(default=None, description="品类，如 电子数码")
    brand: str | None = Field(default=None, description="品牌，如 索尼")
    model: str | None = Field(default=None, description="型号，如 WH-1000XM5")
    color: str | None = Field(default=None, description="颜色")
    distinctive_features: str | None = Field(default=None, description="独特特征")
    location_norm: str | None = Field(default=None, description="规范化地点，如 教学楼B栋-3楼")
    time_hint: str | None = Field(default=None, description="时间线索，原文保留")


class ExtractResult(BaseModel):
    """抽取接口的返回"""
    attributes: ItemAttributes
    missing_fields: list[str] = Field(default_factory=list)  # 缺哪些关键字段（M2 的追问依据）
    method: str = "rule"                                        # rule / llm / llm_fallback / llm_vision
    raw_text: str
    warnings: list[str] = Field(default_factory=list)           # 降级/跳过原因，不静默失败
    # Objective image description (design §5.3): a TEXT_LLM caption wins, the
    # vision model may only fill an empty one.  ``None`` when nothing objective
    # was produced; captions are never invented from the public description.
    visual_caption: str | None = None


# ---------------------------------------------------------------------------
# Lifecycle enums (spec §6.1 / §6.2).  str-based so JSON stays readable.
# ---------------------------------------------------------------------------


class PostType(StrEnum):
    lost = "lost"
    found = "found"


class ItemStatus(StrEnum):
    open = "open"
    pending_claim = "pending_claim"
    resolved = "resolved"


class ClaimStatus(StrEnum):
    pending = "pending"
    passed = "passed"
    rejected = "rejected"


class VerificationMethod(StrEnum):
    exact = "exact"
    keyword = "keyword"
    llm = "llm"
    manual_demo = "manual_demo"


# ---------------------------------------------------------------------------
# API request/response models (produced now so later tasks do not drift).
# None of these may ever carry secret_clue / contact_info in a public response.
# ---------------------------------------------------------------------------


class PostCreate(BaseModel):
    """POST /posts request body."""

    post_type: PostType = PostType.lost
    raw_text: str = Field(min_length=1, max_length=2000)
    contact_info: str = Field(min_length=1, max_length=500)
    secret_clue: str | None = Field(default=None, max_length=500)
    image_path: str | None = None
    demo_user_id: str = Field(default="demo", max_length=64)
    execution_mode: Literal["workflow", "agent"] = "workflow"


class ClaimCreate(BaseModel):
    """POST /claims request body (claiming a ``found`` post)."""

    target_item_id: str
    claimant_demo_id: str = Field(default="demo", max_length=64)
    source_item_id: str | None = None
    match_score: float | None = None
    match_reason: str | None = None


class ResumeRequest(BaseModel):
    """POST /threads/{thread_id}/resume request body."""

    answer: str = ""
    manual_approve: bool = False  # demo only; non-demo must return 403


class PublicItem(BaseModel):
    """Public item view: never includes secret_clue / contact_info_enc."""

    id: str
    post_type: PostType
    status: ItemStatus
    raw_text: str
    structured_attrs: ItemAttributes
    image_path: str | None = None
    owner_demo_id: str | None = None
    verification_question: str | None = None
    has_secret_clue: bool = False
    dataset_tag: str = "live"
    created_at: datetime | None = None


class MatchResult(BaseModel):
    """One candidate match returned to the client after fusion/rerank/compare."""

    item_id: str
    score: float = 0.0
    reason: str | None = None


class ThreadState(BaseModel):
    """GET /threads/{thread_id} response (refresh-safe interrupt recovery)."""

    status: Literal["interrupted", "running", "completed"]
    node: str | None = None
    question: str | None = None
    allowed_actions: list[str] = Field(default_factory=list)
    claim_id: str | None = None
    has_secret_clue: bool | None = None
