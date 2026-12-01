"""TDD tests for Graph A (发帖匹配图) — Task 6.

Everything here runs without a database or network: the MCP client, extractor,
embedder, reranker, LLM, vision analyzer and tracer are deterministic fakes.
``MemorySaver`` keeps the interrupt/resume checkpoints in-process.

Security contract under test: the public contact/clue values never enter
``PostState`` or a checkpoint; they only live in ``PendingSecretCache`` and are
consumed exactly once by ``persist_item``.
"""
from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from backend.app.config import Settings
from backend.app.graphs.post_graph import (
    GraphDeps,
    build_clarification_question,
    build_post_graph,
)
from backend.app.schemas import ExtractResult, ItemAttributes
from backend.app.services import unlock_cache
from backend.app.services.tokenizer import tokens_str
from backend.app.services.unlock_cache import PendingSecretCache, UnlockCache
from backend.app.services.llm_client import LLMError

FAKE_CONTACT = "fake-contact-xyz-000"
FAKE_CLUE = "fake-clue-xyz-000"
_KEY_FIELDS = ("category", "color", "location_norm")
_QUESTION_BY_FIELD = {
    "category": "请问这是什么类型的物品？",
    "color": "请问它是什么颜色？",
    "location_norm": "请问在校园哪个位置？（如 教学楼B栋-3楼）",
}


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class FakeExtractor:
    """Deterministic stand-in for Task 2 ``Extractor.extract``."""

    def __init__(self, *, visual_caption: str | None = None) -> None:
        self.visual_caption = visual_caption
        self.calls: list[dict[str, Any]] = []

    async def extract(
        self,
        *,
        raw_text: str,
        image_path: str | None = None,
        existing: ItemAttributes | None = None,
    ) -> ExtractResult:
        self.calls.append(
            {"raw_text": raw_text, "image_path": image_path, "existing": existing}
        )
        values: dict[str, str | None] = {name: None for name in ItemAttributes.model_fields}
        if existing is not None:
            values.update(existing.model_dump())
        if "耳机" in raw_text:
            values["category"] = "电子数码"
        if "学生证" in raw_text:
            values["category"] = "证件卡片"
        if "黑色" in raw_text:
            values["color"] = "黑色"
        if "教学楼B栋" in raw_text:
            values["location_norm"] = "教学楼B栋-3楼"
        if "索尼" in raw_text:
            values["brand"] = "索尼"
        if "WH-1000XM5" in raw_text:
            values["model"] = "WH-1000XM5"
        if "贴纸" in raw_text:
            values["distinctive_features"] = "耳机壳贴纸"
        missing = [name for name in _KEY_FIELDS if not values.get(name)]
        return ExtractResult(
            attributes=ItemAttributes(**values),
            missing_fields=missing,
            method="rule",
            raw_text=raw_text,
            warnings=[],
            visual_caption=self.visual_caption,
        )


class FakeMCP:
    """Records every tool call; vector/keyword recall payloads are injectable."""

    def __init__(
        self,
        *,
        vector_results: list[dict[str, Any]] | None = None,
        keyword_results: list[dict[str, Any]] | None = None,
        errors: dict[str, Exception] | None = None,
        persist_payload: Any = None,
    ) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.vector_results = list(vector_results or [])
        self.keyword_results = list(keyword_results or [])
        self.errors = dict(errors or {})
        self.persist_payload = persist_payload

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        self.calls.append((name, dict(arguments)))
        exc = self.errors.get(name)
        if exc is not None:
            raise exc
        if name == "persist_item_post":
            if self.persist_payload is not None:
                return self.persist_payload
            return {
                "item_id": arguments["item_id"],
                "verification_question": None,
                "has_secret_clue": arguments.get("secret_clue") is not None,
                "search_summary": arguments.get("raw_text") or "",
            }
        if name == "vector_recall":
            return [dict(row) for row in self.vector_results]
        if name == "keyword_recall":
            return [dict(row) for row in self.keyword_results]
        raise AssertionError(f"unexpected MCP tool {name!r}")

    def names(self) -> list[str]:
        return [name for name, _args in self.calls]

    def args_for(self, name: str) -> list[dict[str, Any]]:
        return [dict(args) for called, args in self.calls if called == name]


class FakeEmbedder:
    dimension = 8

    def __init__(self) -> None:
        self.texts: list[str] = []
        self.vectors: list[list[float]] = []

    async def _vector(self, text: str) -> list[float]:
        return [float(len(text)), float(sum(ord(ch) for ch in text)), 1.0]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [await self._vector(text) for text in texts]

    async def embed_one(self, text: str) -> list[float]:
        self.texts.append(text)
        vector = await self._vector(text)
        self.vectors.append(vector)
        return vector


class FakeReranker:
    def __init__(self, *, rows: list[dict[str, Any]] | None = None, error: Exception | None = None) -> None:
        self.rows = rows
        self.error = error
        self.calls: list[dict[str, Any]] = []

    async def rerank(
        self, *, query: str, documents: list[str], top_n: int = 5
    ) -> list[dict[str, Any]]:
        self.calls.append({"query": query, "documents": list(documents), "top_n": top_n})
        if self.error is not None:
            raise self.error
        if self.rows is not None:
            return list(self.rows)
        return [
            {"index": index, "score": float(len(documents) - index)}
            for index in range(min(top_n, len(documents)))
        ]


class FakeLLM:
    def __init__(
        self,
        *,
        compare_payload: dict[str, Any] | None = None,
        compare_error: Exception | None = None,
        rewrite_text: str = "索尼 无线降噪耳机 教学区 b栋 三楼",
        rewrite_error: Exception | None = None,
    ) -> None:
        self.compare_payload = compare_payload
        self.compare_error = compare_error
        self.rewrite_text = rewrite_text
        self.rewrite_error = rewrite_error
        self.compare_calls: list[dict[str, Any]] = []
        self.rewrite_calls: list[dict[str, Any]] = []

    async def chat_json(self, *, system: str, user: str, images: list[str] | None = None) -> dict[str, Any]:
        self.compare_calls.append({"system": system, "user": user})
        if self.compare_error is not None:
            raise self.compare_error
        return dict(self.compare_payload or {"matches": []})

    async def chat_text(self, *, system: str, user: str) -> str:
        self.rewrite_calls.append({"system": system, "user": user})
        if self.rewrite_error is not None:
            raise self.rewrite_error
        return self.rewrite_text


class FakeVision:
    def __init__(self, verdict: dict[str, Any]) -> None:
        self.verdict = dict(verdict)
        self.calls: list[tuple[str, str]] = []

    async def cross_check(self, query_image: str, candidate_image: str) -> dict[str, Any]:
        self.calls.append((str(query_image), str(candidate_image)))
        return dict(self.verdict)


class _FakeSpan:
    def __init__(self, name: str, outputs: dict[str, Any]) -> None:
        self.name = name
        self.outputs = outputs

    def set_output(self, payload: dict[str, Any]) -> None:
        self.outputs[self.name] = payload

    async def __aenter__(self) -> "_FakeSpan":
        return self

    async def __aexit__(self, exc_type, exc, traceback) -> bool:
        return False


class FakeTracer:
    def __init__(self) -> None:
        self.spans: list[dict[str, Any]] = []
        self.outputs: dict[str, Any] = {}

    def span(self, name: str, *, metadata: dict[str, Any] | None = None) -> _FakeSpan:
        self.spans.append({"name": name, "metadata": dict(metadata or {})})
        return _FakeSpan(name, self.outputs)

    def names(self) -> list[str]:
        return [entry["name"] for entry in self.spans]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def vector_row(
    item_id: str,
    summary: str,
    *,
    attrs: dict[str, Any] | None = None,
    image_path: str | None = None,
    distance: float = 0.1,
) -> dict[str, Any]:
    return {
        "id": item_id,
        "distance": distance,
        "summary": summary,
        "attrs": dict(attrs or {}),
        "image_path": image_path,
    }


def keyword_row(
    item_id: str,
    summary: str,
    *,
    attrs: dict[str, Any] | None = None,
    image_path: str | None = None,
    rank: float = 0.5,
) -> dict[str, Any]:
    return {
        "id": item_id,
        "rank": rank,
        "summary": summary,
        "attrs": dict(attrs or {}),
        "image_path": image_path,
    }


def make_deps(
    *,
    mcp: FakeMCP | None = None,
    extractor: FakeExtractor | None = None,
    embedder: FakeEmbedder | None = None,
    reranker: FakeReranker | None = None,
    llm: FakeLLM | None = None,
    vision: FakeVision | None = None,
    tracer: FakeTracer | None = None,
    settings: Settings | None = None,
    cache: PendingSecretCache | None = None,
) -> GraphDeps:
    return GraphDeps(
        extractor=extractor or FakeExtractor(),
        mcp=mcp or FakeMCP(),
        embedder=embedder or FakeEmbedder(),
        reranker=reranker,
        llm=llm,
        vision=vision,
        tracer=tracer or FakeTracer(),
        settings=settings or Settings(),
        pending_secrets=cache if cache is not None else PendingSecretCache(),
    )


def initial_state(
    raw_text: str,
    *,
    pending_ref: str,
    post_type: str = "lost",
    image_path: str | None = None,
    **extra: Any,
) -> dict[str, Any]:
    state: dict[str, Any] = {
        "raw_text": raw_text,
        "image_path": image_path,
        "post_type": post_type,
        "owner_demo_id": "demo",
        "pending_ref": pending_ref,
    }
    state.update(extra)
    return state


def thread_config(thread_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread_id}}


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


async def _run(
    deps: GraphDeps,
    state: dict[str, Any],
    *,
    thread_id: str | None = None,
    saver: MemorySaver | None = None,
) -> tuple[str, dict[str, Any], Any]:
    checker = saver if saver is not None else MemorySaver()
    graph = build_post_graph(deps, checker)
    thread = thread_id or f"thread-{uuid.uuid4().hex}"
    config = thread_config(thread)
    result = await graph.ainvoke(state, config)
    return thread, result, graph


# ---------------------------------------------------------------------------
# Graph A behaviour
# ---------------------------------------------------------------------------


async def test_graph_a_interrupts_on_missing_color_then_resumes_without_leaking_secrets():
    ref = f"pending-{uuid.uuid4().hex}"
    cache = PendingSecretCache()
    cache.put(ref, FAKE_CONTACT, FAKE_CLUE)
    saver = MemorySaver()
    mcp = FakeMCP()
    extractor = FakeExtractor()
    deps = make_deps(mcp=mcp, extractor=extractor, cache=cache)
    graph = build_post_graph(deps, saver)
    thread = f"thread-{uuid.uuid4().hex}"
    config = thread_config(thread)

    first = await graph.ainvoke(
        initial_state("我的耳机丢在教学楼B栋-3楼了", pending_ref=ref), config
    )

    assert "__interrupt__" in first
    payload = first["__interrupt__"][0].value
    assert payload["question"] == _QUESTION_BY_FIELD["color"]
    assert payload["node"] == "ask_clarification"
    assert payload["allowed_actions"] == ["resume"]
    assert payload["missing_fields"] == ["color"]

    snapshot = await graph.aget_state(config)
    assert snapshot.next == ("ask_clarification",)
    assert snapshot.values.get("pending_question") == _QUESTION_BY_FIELD["color"]
    # GET /threads reports the paused node, so the marker must not stay on the
    # node that routed to the interrupt.
    assert snapshot.values.get("current_node") == "ask_clarification"
    # No secret/contact value may be checkpointed, not even in the interrupt.
    assert FAKE_CONTACT not in _dump(snapshot.values)
    assert FAKE_CLUE not in _dump(snapshot.values)
    assert FAKE_CONTACT not in _dump(payload)
    assert FAKE_CLUE not in _dump(payload)

    final = await graph.ainvoke(Command(resume="黑色"), config)

    # Resume must flow back through extract_attributes: the appended reply is
    # re-extracted once and the new attributes are what gets persisted.
    assert len(extractor.calls) == 2
    first_call, resumed_call = extractor.calls
    assert first_call["raw_text"] == "我的耳机丢在教学楼B栋-3楼了"
    assert resumed_call["raw_text"] == "我的耳机丢在教学楼B栋-3楼了；补充：黑色"
    assert isinstance(resumed_call["existing"], ItemAttributes)
    assert resumed_call["existing"].category == "电子数码"
    assert final.get("clarification_count") == 1
    assert final.get("missing_fields") == []
    assert final.get("pending_question") is None
    assert final.get("current_item_id"), "persist_item must have created the item"
    assert mcp.names()[0] == "persist_item_post"
    persist_args = mcp.args_for("persist_item_post")[0]
    assert persist_args["contact_info"] == FAKE_CONTACT
    assert persist_args["secret_clue"] == FAKE_CLUE
    assert persist_args["item_id"] == str(uuid.uuid5(uuid.NAMESPACE_URL, ref))
    assert persist_args["dataset_tag"] == "live"
    assert persist_args["post_type"] == "lost"
    # The re-extracted reply is the one persisted (not just the first pass).
    assert persist_args["attrs"]["color"] == "黑色"
    # The cache is consumed exactly once.
    assert cache.pop(ref) is None

    completed = await graph.aget_state(config)
    assert completed.values.get("clarification_count") == 1
    assert completed.values.get("current_item_id")
    assert FAKE_CONTACT not in _dump(completed.values)
    assert FAKE_CLUE not in _dump(completed.values)
    assert FAKE_CONTACT not in _dump([tup.checkpoint async for tup in saver.alist(config)])
    assert FAKE_CLUE not in _dump([tup.checkpoint async for tup in saver.alist(config)])


async def test_visual_caption_flows_from_extraction_into_the_persist_payload():
    ref = f"pending-{uuid.uuid4().hex}"
    cache = PendingSecretCache()
    cache.put(ref, FAKE_CONTACT, FAKE_CLUE)
    caption = "白色耳机盒，盒盖边缘有一道浅划痕"
    mcp = FakeMCP()
    deps = make_deps(mcp=mcp, extractor=FakeExtractor(visual_caption=caption), cache=cache)

    _thread, final, _graph = await _run(
        deps, initial_state("黑色耳机教学楼B栋-3楼", pending_ref=ref)
    )

    assert final["visual_caption"] == caption
    assert mcp.args_for("persist_item_post")[0]["visual_caption"] == caption
    # The caption is a separate state field, not one of the 7 ItemAttributes.
    assert "visual_caption" not in final["extracted_attrs"]


async def test_persist_happens_before_parallel_recall_and_both_recall_nodes_run():
    ref = f"pending-{uuid.uuid4().hex}"
    candidate_id = str(uuid.uuid4())
    cache = PendingSecretCache()
    cache.put(ref, FAKE_CONTACT, FAKE_CLUE)
    mcp = FakeMCP(
        vector_results=[vector_row(candidate_id, "黑色耳机教学楼B栋-3楼")],
        keyword_results=[keyword_row(candidate_id, "黑色耳机教学楼B栋-3楼")],
    )
    tracer = FakeTracer()
    deps = make_deps(mcp=mcp, tracer=tracer, cache=cache)

    _thread, final, _graph = await _run(
        deps, initial_state("黑色耳机教学楼B栋-3楼", pending_ref=ref)
    )

    names = mcp.names()
    assert names[0] == "persist_item_post", names
    persist_index = 0
    vector_index = names.index("vector_recall")
    keyword_index = names.index("keyword_recall")
    assert persist_index < vector_index
    assert persist_index < keyword_index
    assert names.count("vector_recall") == 1
    assert names.count("keyword_recall") == 1
    assert final.get("current_item_id")
    assert [row["id"] for row in final["vector_results"]] == [candidate_id]
    assert [row["id"] for row in final["keyword_results"]] == [candidate_id]
    # Both fan-out branches were entered through Send (their spans exist by name).
    assert "vector_search" in tracer.names()
    assert "keyword_search" in tracer.names()
    assert "persist_item" in tracer.names()


async def test_one_recall_failure_is_fail_soft_and_the_other_branch_still_matches():
    ref = f"pending-{uuid.uuid4().hex}"
    candidate_id = str(uuid.uuid4())
    cache = PendingSecretCache()
    cache.put(ref, FAKE_CONTACT, FAKE_CLUE)
    mcp = FakeMCP(
        vector_results=[],
        keyword_results=[keyword_row(candidate_id, "黑色耳机教学楼B栋-3楼")],
        errors={"vector_recall": RuntimeError("vector backend down")},
    )
    deps = make_deps(mcp=mcp, cache=cache)

    _thread, final, _graph = await _run(
        deps, initial_state("黑色耳机教学楼B栋-3楼", pending_ref=ref)
    )

    assert final["vector_results"] == []
    assert [row["id"] for row in final["keyword_results"]] == [candidate_id]
    assert any("vector_recall_failed" in warning for warning in final["warnings"]), final["warnings"]
    assert final["matches"], "keyword branch must still yield a match"
    assert final["matches"][0]["item_id"] == candidate_id
    assert final["top_score"] >= 0.55


async def test_rrf_prefers_the_document_ranked_high_by_both_branches_and_rerank_is_skipped():
    ref = f"pending-{uuid.uuid4().hex}"
    top_id = str(uuid.uuid4())
    mid_id = str(uuid.uuid4())
    low_id = str(uuid.uuid4())
    cache = PendingSecretCache()
    cache.put(ref, FAKE_CONTACT, FAKE_CLUE)
    mcp = FakeMCP(
        vector_results=[
            vector_row(top_id, "黑色耳机教学楼B栋-3楼"),
            vector_row(mid_id, "蓝色学生证食堂"),
        ],
        keyword_results=[
            keyword_row(top_id, "黑色耳机教学楼B栋-3楼"),
            keyword_row(low_id, "白色充电线图书馆"),
        ],
    )
    deps = make_deps(mcp=mcp, reranker=None, cache=cache)

    _thread, final, _graph = await _run(
        deps, initial_state("黑色耳机教学楼B栋-3楼", pending_ref=ref)
    )

    assert final["fused_candidates"][0]["item_id"] == top_id
    assert len(final["fused_candidates"]) <= 15
    assert final["rerank_method"] == "skipped"
    assert final["rerank_candidates"] == final["fused_candidates"][:5]
    assert final["top_score"] >= 0.55
    assert mcp.names().count("vector_recall") == 1


async def test_low_score_triggers_exactly_one_rewrite_and_a_second_fanout_with_the_new_query():
    ref = f"pending-{uuid.uuid4().hex}"
    cache = PendingSecretCache()
    cache.put(ref, FAKE_CONTACT, FAKE_CLUE)
    mcp = FakeMCP(
        vector_results=[vector_row(str(uuid.uuid4()), "蓝色学生证掉在食堂了")],
        keyword_results=[keyword_row(str(uuid.uuid4()), "白色充电线落在图书馆")],
    )
    embedder = FakeEmbedder()
    llm = FakeLLM(
        compare_error=LLMError("compare endpoint down"),
        rewrite_text="索尼 无线降噪耳机 教学区 b栋 三楼",
    )
    llm_embedder = embedder
    deps = make_deps(mcp=mcp, embedder=llm_embedder, llm=llm, cache=cache)

    _thread, final, _graph = await _run(
        deps, initial_state("黑色耳机教学楼B栋-3楼", pending_ref=ref)
    )

    vector_calls = mcp.args_for("vector_recall")
    keyword_calls = mcp.args_for("keyword_recall")
    assert len(vector_calls) == 2, mcp.names()
    assert len(keyword_calls) == 2, mcp.names()
    assert vector_calls[0]["exclude_id"] == final["current_item_id"]
    assert vector_calls[1]["exclude_id"] == final["current_item_id"]
    assert vector_calls[0]["query_vector"] != vector_calls[1]["query_vector"]
    assert vector_calls[1]["query_vector"] == embedder.vectors[-1]
    assert keyword_calls[0]["tokens_str"] != keyword_calls[1]["tokens_str"]
    assert embedder.texts[0] != embedder.texts[-1]
    assert embedder.texts[-1] == llm.rewrite_text
    # The override is the single source for both recall payloads; no stale
    # vector/token may be reused from the first round.
    assert final.get("search_query_override") == llm.rewrite_text
    assert final.get("active_query") == llm.rewrite_text
    assert keyword_calls[1]["tokens_str"] == tokens_str(llm.rewrite_text)
    assert all(call["dataset_tag"] == "live" for call in vector_calls)
    assert all(call["dataset_tag"] == "live" for call in keyword_calls)
    assert len(llm.rewrite_calls) == 1
    assert len(llm.compare_calls) == 2
    assert final.get("retrieval_attempts") == 1
    assert final.get("rewritten_query") == llm.rewrite_text
    assert any("llm_compare_failed" in warning for warning in final["warnings"]), final["warnings"]
    # Second compare still scores low, so the graph ends instead of looping.
    assert final["top_score"] < 0.60


async def test_rewrite_fallback_expands_attributes_and_campus_synonyms():
    ref = f"pending-{uuid.uuid4().hex}"
    cache = PendingSecretCache()
    cache.put(ref, FAKE_CONTACT, FAKE_CLUE)
    mcp = FakeMCP(
        vector_results=[vector_row(str(uuid.uuid4()), "蓝色学生证掉在食堂了")],
        keyword_results=[],
    )
    embedder = FakeEmbedder()
    llm = FakeLLM(
        compare_error=LLMError("compare endpoint down"),
        rewrite_error=RuntimeError("rewrite endpoint down"),
    )
    deps = make_deps(mcp=mcp, embedder=embedder, llm=llm, cache=cache)

    _thread, final, _graph = await _run(
        deps,
        initial_state("黑色耳机丢在教学楼B栋-3楼（二教）", pending_ref=ref),
    )

    override = final.get("search_query_override")
    assert override, final
    # Deterministic fallback still expands the original query + public attrs +
    # the campus canonical alias of the colloquial "二教".
    assert "黑色耳机" in override
    assert "电子数码" in override
    assert "黑色" in override
    assert "教学楼b栋" in override
    assert "rewrite_llm_failed" in final["warnings"]

    vector_calls = mcp.args_for("vector_recall")
    keyword_calls = mcp.args_for("keyword_recall")
    assert len(vector_calls) == 2 and len(keyword_calls) == 2
    assert vector_calls[1]["query_vector"] == embedder.vectors[-1]
    assert vector_calls[1]["query_vector"] != vector_calls[0]["query_vector"]
    assert keyword_calls[1]["tokens_str"] == tokens_str(override)
    assert all(call["dataset_tag"] == "live" for call in vector_calls)
    assert all(call["dataset_tag"] == "live" for call in keyword_calls)


async def test_score_at_or_above_sixty_percent_does_not_rewrite():
    ref = f"pending-{uuid.uuid4().hex}"
    candidate_id = str(uuid.uuid4())
    cache = PendingSecretCache()
    cache.put(ref, FAKE_CONTACT, FAKE_CLUE)
    mcp = FakeMCP(
        vector_results=[vector_row(candidate_id, "黑色耳机教学楼B栋-3楼")],
        keyword_results=[],
    )
    llm = FakeLLM(
        compare_payload={
            "matches": [{"item_id": candidate_id, "score": 0.60, "reason": "门槛上"}
                        ]
        }
    )
    deps = make_deps(mcp=mcp, llm=llm, cache=cache)

    _thread, final, _graph = await _run(
        deps, initial_state("黑色耳机教学楼B栋-3楼", pending_ref=ref)
    )

    assert final["top_score"] == pytest.approx(0.60)
    assert final["matches"][0]["score"] == pytest.approx(0.60)
    assert final.get("rewritten_query") is None
    assert final.get("retrieval_attempts") in (None, 0)
    assert mcp.names().count("vector_recall") == 1
    assert llm.rewrite_calls == []


async def test_score_just_below_sixty_percent_triggers_one_rewrite():
    ref = f"pending-{uuid.uuid4().hex}"
    candidate_id = str(uuid.uuid4())
    cache = PendingSecretCache()
    cache.put(ref, FAKE_CONTACT, FAKE_CLUE)
    mcp = FakeMCP(
        vector_results=[vector_row(candidate_id, "黑色耳机教学楼B栋-3楼")],
        keyword_results=[],
    )
    llm = FakeLLM(
        compare_payload={
            "matches": [{"item_id": candidate_id, "score": 0.599, "reason": "低分"}]
        }
    )
    deps = make_deps(mcp=mcp, llm=llm, cache=cache)

    _thread, final, _graph = await _run(
        deps, initial_state("黑色耳机教学楼B栋-3楼", pending_ref=ref)
    )

    assert final["top_score"] < 0.60
    assert final.get("retrieval_attempts") == 1
    assert len(llm.rewrite_calls) == 1
    # The rewritten attempt still scores low, so it ends after exactly one retry.
    assert mcp.names().count("vector_recall") == 2


async def test_no_candidates_ends_with_empty_matches_and_zero_score_without_raising():
    ref = f"pending-{uuid.uuid4().hex}"
    cache = PendingSecretCache()
    cache.put(ref, FAKE_CONTACT, FAKE_CLUE)
    mcp = FakeMCP(vector_results=[], keyword_results=[])
    deps = make_deps(mcp=mcp, cache=cache)

    _thread, final, _graph = await _run(
        deps, initial_state("黑色耳机教学楼B栋-3楼", pending_ref=ref)
    )

    assert final["matches"] == []
    assert final["top_score"] == 0
    assert final["fused_candidates"] == []
    assert final["rerank_candidates"] == []
    assert mcp.names().count("vector_recall") == 2
    assert final.get("current_item_id")
    assert final.get("retrieval_attempts") == 1


async def test_llm_compare_parses_matches_and_validates_item_ids():
    ref = f"pending-{uuid.uuid4().hex}"
    candidate_id = str(uuid.uuid4())
    ghost_id = str(uuid.uuid4())
    cache = PendingSecretCache()
    cache.put(ref, FAKE_CONTACT, FAKE_CLUE)
    mcp = FakeMCP(
        vector_results=[vector_row(candidate_id, "黑色耳机教学楼B栋")],
        keyword_results=[],
    )
    llm = FakeLLM(
        compare_payload={
            "matches": [
                {"item_id": candidate_id, "score": 0.82, "reason": "颜色与品类一致"},
                {"item_id": ghost_id, "score": 0.99, "reason": "not a candidate"},
            ]
        }
    )
    deps = make_deps(mcp=mcp, llm=llm, cache=cache)

    _thread, final, _graph = await _run(
        deps, initial_state("黑色耳机教学楼B栋-3楼", pending_ref=ref)
    )

    assert len(final["matches"]) == 1
    assert final["matches"][0]["item_id"] == candidate_id
    assert final["matches"][0]["score"] == pytest.approx(0.82)
    assert final["matches"][0]["reason"] == "颜色与品类一致"
    assert final["top_score"] == pytest.approx(0.82)
    assert mcp.names().count("vector_recall") == 1
    assert len(llm.rewrite_calls) == 0


async def test_vision_cross_check_veto_halves_the_score_and_records_the_reason(
    tmp_path: Path,
):
    ref = f"pending-{uuid.uuid4().hex}"
    candidate_id = str(uuid.uuid4())
    query_name = f"{uuid.uuid4().hex}.png"
    candidate_name = f"{uuid.uuid4().hex}.png"
    (tmp_path / query_name).write_bytes(b"\x89PNG query")
    (tmp_path / candidate_name).write_bytes(b"\x89PNG candidate")
    upload_dir = tmp_path.as_posix()
    query_image = f"{upload_dir}/{query_name}"
    candidate_image = f"{upload_dir}/{candidate_name}"

    cache = PendingSecretCache()
    cache.put(ref, FAKE_CONTACT, FAKE_CLUE)
    mcp = FakeMCP(
        vector_results=[
            vector_row(candidate_id, "黑色耳机教学楼B栋-3楼", image_path=candidate_image)
        ],
        keyword_results=[],
    )
    vision = FakeVision({"same_item": False, "confidence": 0.2, "reason": "颜色不同"})
    deps = make_deps(
        mcp=mcp,
        vision=vision,
        cache=cache,
        settings=Settings(upload_dir=upload_dir),
    )

    _thread, final, _graph = await _run(
        deps,
        initial_state(
            "黑色耳机教学楼B栋-3楼",
            pending_ref=ref,
            image_path=query_image,
            retrieval_attempts=1,
        ),
    )

    assert [Path(query).name for query, _candidate in vision.calls] == [query_name]
    assert [Path(candidate).name for _query, candidate in vision.calls] == [
        candidate_name
    ]
    assert len(final["matches"]) == 1
    assert final["matches"][0]["score"] == pytest.approx(0.4)
    assert "vision" in (final["matches"][0]["reason"] or "")
    assert final["top_score"] == pytest.approx(0.4)


async def test_vision_cross_check_accepts_a_trusted_demo_image(tmp_path: Path):
    ref = f"pending-{uuid.uuid4().hex}"
    candidate_id = str(uuid.uuid4())
    query_name = f"{uuid.uuid4().hex}.png"
    (tmp_path / query_name).write_bytes(b"\\x89PNG query")
    upload_dir = tmp_path.as_posix()
    query_image = f"{upload_dir}/{query_name}"
    demo_image = "data/demo_images/item_01.png"
    assert (Path(__file__).resolve().parents[2] / demo_image).is_file()

    cache = PendingSecretCache()
    cache.put(ref, FAKE_CONTACT, FAKE_CLUE)
    mcp = FakeMCP(
        vector_results=[
            vector_row(candidate_id, "黑色耳机教学楼B栋-3楼", image_path=demo_image)
        ],
        keyword_results=[],
    )
    vision = FakeVision({"same_item": False, "confidence": 0.2, "reason": "颜色不同"})
    deps = make_deps(
        mcp=mcp,
        vision=vision,
        cache=cache,
        settings=Settings(upload_dir=upload_dir),
    )

    _thread, final, _graph = await _run(
        deps,
        initial_state(
            "黑色耳机教学楼B栋-3楼",
            pending_ref=ref,
            image_path=query_image,
            retrieval_attempts=1,
        ),
    )

    assert len(vision.calls) == 1
    assert Path(vision.calls[0][1]).name == "item_01.png"
    assert final["matches"][0]["score"] == pytest.approx(0.4)
    assert "candidate_image_rejected" not in final["warnings"]


@pytest.mark.parametrize("malicious_suffix", ["absolute", "traversal", "other-name"])
async def test_vision_cross_check_skips_untrusted_candidate_paths(
    tmp_path: Path, malicious_suffix: str
):
    ref = f"pending-{uuid.uuid4().hex}"
    candidate_id = str(uuid.uuid4())
    query_name = f"{uuid.uuid4().hex}.png"
    (tmp_path / query_name).write_bytes(b"\x89PNG query")
    upload_dir = tmp_path.as_posix()
    query_image = f"{upload_dir}/{query_name}"

    secret = f"TOP-SECRET-{uuid.uuid4().hex}"
    outside = tmp_path / "outside-secret.png"
    outside.write_text(secret, encoding="utf-8")
    if malicious_suffix == "absolute":
        candidate_image = outside.as_posix()
    elif malicious_suffix == "traversal":
        candidate_image = f"{upload_dir}/../outside-secret.png"
    else:
        candidate_image = f"{upload_dir}/not-a-valid-upload-name.png"

    cache = PendingSecretCache()
    cache.put(ref, FAKE_CONTACT, FAKE_CLUE)
    mcp = FakeMCP(
        vector_results=[
            vector_row(candidate_id, "黑色耳机教学楼B栋-3楼", image_path=candidate_image)
        ],
        keyword_results=[],
    )
    vision = FakeVision({"same_item": False, "confidence": 0.2, "reason": secret})
    deps = make_deps(
        mcp=mcp,
        vision=vision,
        cache=cache,
        settings=Settings(upload_dir=upload_dir),
    )

    _thread, final, _graph = await _run(
        deps,
        initial_state(
            "黑色耳机教学楼B栋-3楼",
            pending_ref=ref,
            image_path=query_image,
            retrieval_attempts=1,
        ),
    )

    assert vision.calls == []
    assert any(
        "candidate_image_rejected" in warning for warning in final["warnings"]
    ), final["warnings"]
    assert secret not in _dump(final)
    assert len(final["matches"]) == 1
    assert "vision" not in (final["matches"][0]["reason"] or "")


async def test_reranker_uses_active_query_and_top_five_fused_candidates():
    ref = f"pending-{uuid.uuid4().hex}"
    ids = [str(uuid.uuid4()) for _ in range(3)]
    cache = PendingSecretCache()
    cache.put(ref, FAKE_CONTACT, FAKE_CLUE)
    mcp = FakeMCP(
        vector_results=[vector_row(item_id, f"候选 {index}") for index, item_id in enumerate(ids)],
        keyword_results=[],
    )
    reranker = FakeReranker(rows=[{"index": 2, "score": 0.9}, {"index": 0, "score": 0.4}])
    llm = FakeLLM(compare_payload={"matches": [{"item_id": ids[2], "score": 0.8, "reason": "rerank"}]})
    deps = make_deps(mcp=mcp, reranker=reranker, llm=llm, cache=cache)

    _thread, final, _graph = await _run(
        deps, initial_state("黑色耳机教学楼B栋-3楼", pending_ref=ref)
    )

    assert len(reranker.calls) == 1
    assert reranker.calls[0]["top_n"] == 5
    assert reranker.calls[0]["documents"] == ["候选 0", "候选 1", "候选 2"]
    assert reranker.calls[0]["query"]
    assert final["rerank_method"] == "rerank"
    assert [candidate["item_id"] for candidate in final["rerank_candidates"]] == [ids[2], ids[0]]
    assert final["rerank_candidates"][0]["rerank_score"] == pytest.approx(0.9)
    assert final["top_score"] == pytest.approx(0.8)


async def test_rerank_failure_falls_back_to_rrf_top_five_with_a_warning():
    ref = f"pending-{uuid.uuid4().hex}"
    ids = [str(uuid.uuid4()) for _ in range(2)]
    cache = PendingSecretCache()
    cache.put(ref, FAKE_CONTACT, FAKE_CLUE)
    mcp = FakeMCP(
        vector_results=[vector_row(item_id, "黑色耳机教学楼B栋-3楼") for item_id in ids],
        keyword_results=[],
    )
    reranker = FakeReranker(error=RuntimeError("rerank endpoint down"))
    deps = make_deps(mcp=mcp, reranker=reranker, cache=cache)

    _thread, final, _graph = await _run(
        deps, initial_state("黑色耳机教学楼B栋-3楼", pending_ref=ref)
    )

    assert final["rerank_method"] == "fallback"
    assert final["rerank_candidates"] == final["fused_candidates"][:5]
    assert any("rerank_failed" in warning for warning in final["warnings"]), final["warnings"]


async def test_persist_item_raises_when_pending_secret_cache_is_missing():
    ref = f"pending-{uuid.uuid4().hex}"
    cache = PendingSecretCache()  # intentionally empty
    deps = make_deps(cache=cache)

    with pytest.raises(unlock_cache.PendingPostExpired):
        await build_post_graph(deps, MemorySaver()).ainvoke(
            initial_state("黑色耳机教学楼B栋-3楼", pending_ref=ref),
            thread_config(f"thread-{uuid.uuid4().hex}"),
        )

    # No MCP persistence may be attempted for an expired pending post.
    assert deps.mcp.names() == []


async def test_persist_item_raises_when_pending_ref_was_already_consumed():
    ref = f"pending-{uuid.uuid4().hex}"
    cache = PendingSecretCache()
    cache.put(ref, FAKE_CONTACT, FAKE_CLUE)
    # Simulate a TTL expiry / double resume: the staged secrets are gone.
    assert cache.pop(ref) == (FAKE_CONTACT, FAKE_CLUE)
    deps = make_deps(cache=cache)

    with pytest.raises(unlock_cache.PendingPostExpired):
        await build_post_graph(deps, MemorySaver()).ainvoke(
            initial_state("黑色耳机教学楼B栋-3楼", pending_ref=ref),
            thread_config(f"thread-{uuid.uuid4().hex}"),
        )

    assert deps.mcp.names() == []


async def test_mcp_persist_failure_propagates_out_of_ainvoke():
    ref = f"pending-{uuid.uuid4().hex}"
    cache = PendingSecretCache()
    cache.put(ref, FAKE_CONTACT, FAKE_CLUE)
    mcp = FakeMCP(errors={"persist_item_post": RuntimeError("write failed")})
    deps = make_deps(mcp=mcp, cache=cache)

    with pytest.raises(RuntimeError, match="write failed"):
        await build_post_graph(deps, MemorySaver()).ainvoke(
            initial_state("黑色耳机教学楼B栋-3楼", pending_ref=ref),
            thread_config(f"thread-{uuid.uuid4().hex}"),
        )

    # Persistence was attempted once (API turns this into an SSE error) and the
    # one-shot secret cache stays consumed.
    assert mcp.names().count("persist_item_post") == 1
    assert cache.pop(ref) is None


async def test_mcp_persist_payload_without_item_id_raises_runtime_error():
    ref = f"pending-{uuid.uuid4().hex}"
    cache = PendingSecretCache()
    cache.put(ref, FAKE_CONTACT, FAKE_CLUE)
    mcp = FakeMCP(persist_payload={})
    deps = make_deps(mcp=mcp, cache=cache)

    with pytest.raises(RuntimeError, match="unusable payload"):
        await build_post_graph(deps, MemorySaver()).ainvoke(
            initial_state("黑色耳机教学楼B栋-3楼", pending_ref=ref),
            thread_config(f"thread-{uuid.uuid4().hex}"),
        )

    assert cache.pop(ref) is None


async def test_resume_accepts_a_dict_answer_and_keeps_secrets_out_of_state():
    ref = f"pending-{uuid.uuid4().hex}"
    cache = PendingSecretCache()
    cache.put(ref, FAKE_CONTACT, FAKE_CLUE)
    mcp = FakeMCP()
    deps = make_deps(mcp=mcp, cache=cache)
    graph = build_post_graph(deps, MemorySaver())
    config = thread_config(f"thread-{uuid.uuid4().hex}")

    first = await graph.ainvoke(
        initial_state("我的耳机丢在教学楼B栋-3楼了", pending_ref=ref), config
    )
    assert "__interrupt__" in first

    final = await graph.ainvoke(Command(resume={"answer": "黑色"}), config)

    assert final["clarification_answer"] == "黑色"
    assert final["clarification_count"] == 1
    assert final["missing_fields"] == []
    assert final["current_item_id"]
    assert FAKE_CONTACT not in _dump(final)
    assert FAKE_CLUE not in _dump(final)


async def test_empty_clarification_answer_proceeds_once_with_a_warning():
    ref = f"pending-{uuid.uuid4().hex}"
    cache = PendingSecretCache()
    cache.put(ref, FAKE_CONTACT, FAKE_CLUE)
    mcp = FakeMCP()
    deps = make_deps(mcp=mcp, cache=cache)
    graph = build_post_graph(deps, MemorySaver())
    config = thread_config(f"thread-{uuid.uuid4().hex}")

    first = await graph.ainvoke(
        initial_state("我的耳机丢在教学楼B栋-3楼了", pending_ref=ref), config
    )
    assert "__interrupt__" in first

    final = await graph.ainvoke(Command(resume=""), config)

    assert final["clarification_answer"] == ""
    assert final["clarification_count"] == 1
    assert "clarification_answer_empty" in final["warnings"]
    assert "__interrupt__" not in final
    # The graph proceeded exactly once instead of looping on clarification.
    assert final["current_item_id"]
    assert mcp.names().count("persist_item_post") == 1


async def test_llm_fallback_setting_skips_the_external_reranker():
    ref = f"pending-{uuid.uuid4().hex}"
    candidate_id = str(uuid.uuid4())
    cache = PendingSecretCache()
    cache.put(ref, FAKE_CONTACT, FAKE_CLUE)
    mcp = FakeMCP(
        vector_results=[vector_row(candidate_id, "黑色耳机教学楼B栋-3楼")],
        keyword_results=[],
    )
    reranker = FakeReranker()
    deps = make_deps(
        mcp=mcp,
        reranker=reranker,
        settings=Settings(rerank_provider="llm_fallback"),
        cache=cache,
    )

    _thread, final, _graph = await _run(
        deps, initial_state("黑色耳机教学楼B栋-3楼", pending_ref=ref)
    )

    assert reranker.calls == []
    assert final["rerank_method"] == "llm_fallback"
    assert final["rerank_candidates"] == final["fused_candidates"][:5]


def test_build_clarification_question_joins_all_missing_fields():
    question = build_clarification_question(["category", "color", "location_norm"])
    assert question == (
        "请问这是什么类型的物品？；请问它是什么颜色？；"
        "请问在校园哪个位置？（如 教学楼B栋-3楼）"
    )
    assert build_clarification_question(["unknown"]) == "请补充物品的关键信息。"


# ---------------------------------------------------------------------------
# In-process secret caches
# ---------------------------------------------------------------------------


def test_pending_secret_cache_pops_once_and_expires(monkeypatch):
    clock = {"now": 1000.0}
    monkeypatch.setattr(unlock_cache, "monotonic", lambda: clock["now"])
    cache = PendingSecretCache(ttl_seconds=10)

    cache.put("ref-a", "contact-a", "clue-a")
    assert cache.pop("ref-a") == ("contact-a", "clue-a")
    assert cache.pop("ref-a") is None

    cache.put("ref-b", "contact-b", None)
    clock["now"] += 10.5
    assert cache.pop("ref-b") is None
    assert cache.pop("never-put") is None

    cache.put("ref-c", "contact-c", "clue-c")
    cache.clear()
    assert cache.pop("ref-c") is None


def test_unlock_cache_pops_once_and_expires(monkeypatch):
    clock = {"now": 2000.0}
    monkeypatch.setattr(unlock_cache, "monotonic", lambda: clock["now"])
    cache = UnlockCache(ttl_seconds=120)

    cache.put("claim-a", "contact-a")
    assert cache.pop("claim-a") == "contact-a"
    assert cache.pop("claim-a") is None

    cache.put("claim-b", "contact-b")
    clock["now"] += 121.0
    assert cache.pop("claim-b") is None
    assert cache.pop("missing") is None

    cache.put("claim-c", "contact-c")
    cache.clear()
    assert cache.pop("claim-c") is None
