"""Integration test for Graph A checkpointing (Task 6, plan Step 4).

Uses a real PostgreSQL server (``database_url`` fixture, pgserver) and a real
``AsyncPostgresSaver`` on an autocommit pool.  The graph is interrupted, the
published interrupt is read back from the checkpoint, then the graph is rebuilt
(a fresh ``CompiledStateGraph`` bound to the same saver, standing in for a
new process) and resumed with ``Command(resume=...)`` to completion.

Privacy assertion: every persisted checkpoint value (and the interrupt payload)
must be free of the plaintext contact/clue values, which never enter state.
"""
from __future__ import annotations

import json
import uuid

import pytest
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.types import Command
from psycopg_pool import AsyncConnectionPool

from backend.app.config import Settings
from backend.app.graphs.post_graph import GraphDeps, build_post_graph
from backend.app.schemas import ExtractResult, ItemAttributes
from backend.app.services.unlock_cache import PendingSecretCache

CONTACT = "integration-contact-xyz-000"
CLUE = "integration-clue-xyz-000"


class _Extractor:
    """Minimal deterministic extractor: color is only present once answered."""

    async def extract(
        self,
        *,
        raw_text: str,
        image_path: str | None = None,
        existing: ItemAttributes | None = None,
    ) -> ExtractResult:
        values = {name: None for name in ItemAttributes.model_fields}
        if existing is not None:
            values.update(existing.model_dump())
        if "耳机" in raw_text:
            values["category"] = "电子数码"
        if "教学楼B栋" in raw_text:
            values["location_norm"] = "教学楼B栋-3楼"
        if "黑色" in raw_text:
            values["color"] = "黑色"
        missing = [
            field
            for field in ("category", "color", "location_norm")
            if not values.get(field)
        ]
        return ExtractResult(
            attributes=ItemAttributes(**values),
            missing_fields=missing,
            method="rule",
            raw_text=raw_text,
            warnings=[],
        )


class _MCP:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    async def call_tool(self, name: str, arguments: dict):
        self.calls.append((name, dict(arguments)))
        if name == "persist_item_post":
            return {"item_id": arguments["item_id"], "has_secret_clue": True}
        if name in ("vector_recall", "keyword_recall"):
            return []
        raise AssertionError(f"unexpected MCP tool {name!r}")


class _Embedder:
    dimension = 8

    async def embed(self, texts: list[str]):
        return [[float(len(text))] for text in texts]

    async def embed_one(self, text: str):
        return [float(len(text))]


class _Tracer:
    class _Span:
        def set_output(self, payload: dict) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, traceback) -> bool:
            return False

    def span(self, name: str, *, metadata: dict | None = None):
        return self._Span()


def _deps(mcp: _MCP, cache: PendingSecretCache) -> GraphDeps:
    return GraphDeps(
        extractor=_Extractor(),
        mcp=mcp,
        embedder=_Embedder(),
        reranker=None,
        llm=None,
        vision=None,
        tracer=_Tracer(),
        settings=Settings(),
        pending_secrets=cache,
    )


def _dump(value) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


async def test_interrupt_checkpoint_is_persisted_and_resumed_by_a_rebuilt_graph(
    database_url: str,
):
    thread_id = f"graph-a-integration-{uuid.uuid4().hex}"
    config = {"configurable": {"thread_id": thread_id}}
    pending_ref = f"pending-{uuid.uuid4().hex}"

    cache = PendingSecretCache()
    cache.put(pending_ref, CONTACT, CLUE)
    mcp = _MCP()
    deps = _deps(mcp, cache)

    pool = AsyncConnectionPool(
        database_url,
        min_size=1,
        max_size=4,
        kwargs={"autocommit": True},
        open=False,
    )
    await pool.open(wait=True, timeout=30)
    saver = AsyncPostgresSaver(pool)
    try:
        await saver.setup()

        graph = build_post_graph(deps, saver)
        first = await graph.ainvoke(
            {
                "raw_text": "我的耳机丢在教学楼B栋-3楼了",
                "image_path": None,
                "post_type": "lost",
                "owner_demo_id": "demo",
                "pending_ref": pending_ref,
            },
            config,
        )

        assert "__interrupt__" in first
        interrupt_payload = first["__interrupt__"][0].value
        assert interrupt_payload["question"] == "请问它是什么颜色？"
        assert interrupt_payload["node"] == "ask_clarification"

        snapshot = await graph.aget_state(config)
        assert snapshot.next == ("ask_clarification",)
        assert snapshot.values.get("pending_question") == "请问它是什么颜色？"
        assert snapshot.values.get("current_node") == "ask_clarification"
        assert snapshot.tasks, "checkpoint must expose the pending task"
        assert snapshot.tasks[0].interrupts[0].value["question"] == "请问它是什么颜色？"
        assert CONTACT not in _dump(snapshot.values)
        assert CLUE not in _dump(snapshot.values)
        assert CONTACT not in _dump(interrupt_payload)
        assert CLUE not in _dump(interrupt_payload)

        # A brand-new compiled graph bound to the same saver resumes the same
        # thread purely from the persisted checkpoint.
        rebuilt = build_post_graph(deps, saver)
        final = await rebuilt.ainvoke(Command(resume="黑色"), config)

        assert final.get("clarification_count") == 1
        assert final.get("current_item_id"), "persist_item must complete after resume"
        assert final.get("missing_fields") == []
        persist_calls = [args for name, args in mcp.calls if name == "persist_item_post"]
        assert persist_calls and persist_calls[0]["contact_info"] == CONTACT
        assert persist_calls[0]["secret_clue"] == CLUE
        assert persist_calls[0]["item_id"] == str(uuid.uuid5(uuid.NAMESPACE_URL, pending_ref))
        assert cache.pop(pending_ref) is None

        completed = await rebuilt.aget_state(config)
        assert completed.values.get("current_item_id")
        assert CONTACT not in _dump(completed.values)
        assert CLUE not in _dump(completed.values)

        checkpoints = [tup async for tup in saver.alist(config)]
        assert checkpoints, "at least one real checkpoint must exist"
        assert CONTACT not in _dump([tup.checkpoint for tup in checkpoints])
        assert CLUE not in _dump([tup.checkpoint for tup in checkpoints])
        assert all(tup.config["configurable"]["thread_id"] == thread_id for tup in checkpoints)
    finally:
        try:
            await saver.adelete_thread(thread_id)
        finally:
            await pool.close()
