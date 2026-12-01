"""Shared graph contracts (Task 6 Graph A, reused by Task 7 Graph B).

``PostState`` is the single source of truth for what a graph checkpoint may
contain.  It deliberately has **no** ``contact_info`` / ``secret_clue`` /
ciphertext field: only the random ``pending_ref`` is checkpointer-visible, while
the API stages the two private values in
:class:`backend.app.services.unlock_cache.PendingSecretCache`.
"""
from __future__ import annotations

import operator
from dataclasses import dataclass
from typing import Annotated, Any, Protocol, TypedDict

from ..config import Settings
from ..services.embeddings import EmbeddingProvider
from ..services.extractor import Extractor
from ..services.llm_client import LLMClient
from ..services.reranker import Reranker
from ..services.tracing import Tracer
from ..services.unlock_cache import PendingSecretCache
from ..services.vision import VisionAnalyzer


class MCPToolClient(Protocol):
    """The slice of ``MCPClient`` the graphs depend on (Task 5 contract)."""

    async def call_tool(
        self, name: str, arguments: dict[str, Any]
    ) -> dict[str, Any] | list[Any]:
        """Execute one MCP tool and return its decoded JSON payload."""


def _last_update(current: str | None, update: str | None) -> str | None:
    """Last-write-wins reducer for the ``current_node`` progress marker.

    ``vector_search`` and ``keyword_search`` run in the *same* LangGraph
    superstep behind ``Send``; the default ``LastValue`` channel rejects two
    writes in one step (``InvalidUpdateError`` on langgraph 1.2.24), so the
    progress marker needs a reducer just like ``warnings``.  The value is only
    informational (SSE/progress display); a parallel branch can win the race.
    """
    return update


class PostState(TypedDict, total=False):
    """Graph A state.  Public/checkpoint-safe values only (design §5.1)."""

    # -- request input -----------------------------------------------------
    raw_text: str
    image_path: str | None
    post_type: str
    owner_demo_id: str
    pending_ref: str  # random API-generated key; never the secrets themselves

    # -- extraction / clarification ---------------------------------------
    extracted_attrs: dict[str, Any]
    # Objective image caption (design §5.3); kept out of ``extracted_attrs`` so
    # the seven-field ItemAttributes contract stays unchanged.
    visual_caption: str | None
    missing_fields: list[str]
    clarification_count: int
    clarification_answer: str | None
    pending_question: str | None

    # -- persistence / retrieval ------------------------------------------
    current_item_id: str | None
    query_vector: list[float]
    active_query: str
    tokens: str
    vector_results: list[dict[str, Any]]
    keyword_results: list[dict[str, Any]]
    fused_candidates: list[dict[str, Any]]
    rerank_candidates: list[dict[str, Any]]
    rerank_method: str
    matches: list[dict[str, Any]]
    top_score: float
    retrieval_attempts: int
    rewritten_query: str | None
    # Effective query used for the second recall round (design §5.3).  It is the
    # single source for the recomputed embedding and the keyword tokens.
    search_query_override: str | None

    # -- observability -----------------------------------------------------
    warnings: Annotated[list[str], operator.add]
    current_node: Annotated[str | None, _last_update]


@dataclass
class GraphDeps:
    """Everything a graph node may call, injected by the API/tests."""

    extractor: Extractor
    mcp: MCPToolClient
    embedder: EmbeddingProvider
    reranker: Reranker | None
    llm: LLMClient | None
    vision: VisionAnalyzer | None
    tracer: Tracer
    settings: Settings
    pending_secrets: PendingSecretCache


__all__ = ["GraphDeps", "MCPToolClient", "PostState"]
