"""Unit tests for the Skill-guided autonomous ReAct agent graph."""
from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from backend.app.config import Settings
from backend.app.graphs.agent_graph import (
    AGENT_TOOLS,
    build_agent_post_graph,
    load_matching_skill,
)
from backend.app.graphs.state import GraphDeps
from backend.app.services.embeddings import HashingEmbedding
from backend.app.services.extractor import Extractor
from backend.app.services.image_paths import upload_prefix
from backend.app.services.tracing import build_tracer
from backend.app.services.unlock_cache import PendingSecretCache

FAKE_CONTACT = "13800138000-secret"
FAKE_CLUE = "内袋里有一张旧车票-secret"


class ScriptedToolLLM:
    """Fake OpenAI-compatible tool-calling LLM returning scripted turns."""

    def __init__(self, turns: list[dict[str, Any]]) -> None:
        self.turns = list(turns)
        self.calls: list[dict[str, Any]] = []

    async def chat_with_tools(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        tool_choice: str = "auto",
    ) -> dict[str, Any]:
        self.calls.append(
            {
                "messages": list(messages),
                "tools": tools,
                "tool_choice": tool_choice,
            }
        )
        if not self.turns:
            return {"role": "assistant", "content": '{"matches": []}', "tool_calls": []}
        return self.turns.pop(0)


class FakeMCP:
    def __init__(
        self,
        *,
        keyword_results: list[dict[str, Any]] | None = None,
        vector_results: list[dict[str, Any]] | None = None,
        details: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        self.keyword_results = keyword_results or []
        self.vector_results = vector_results or []
        self.details = details or {}
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        self.calls.append((name, dict(arguments)))
        if name == "persist_item_post":
            return {"item_id": arguments["item_id"], "has_secret_clue": False}
        if name == "keyword_recall":
            return list(self.keyword_results)
        if name == "vector_recall":
            return list(self.vector_results)
        if name == "get_item_public_detail":
            return self.details.get(str(arguments.get("item_id")), {})
        raise AssertionError(f"unexpected MCP tool {name!r}")


class FakeVision:
    def __init__(self, features: dict[str, Any]) -> None:
        self.features = features
        self.calls: list[str] = []

    async def extract_features(self, image_path: str) -> dict[str, Any]:
        self.calls.append(image_path)
        return dict(self.features)


def _make_deps(
    tmp_path: Path,
    *,
    llm: Any = None,
    vision: Any = None,
    mcp: FakeMCP | None = None,
    cache: PendingSecretCache | None = None,
) -> GraphDeps:
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    settings = Settings(
        _env_file=None,
        upload_dir=str(upload_dir),
        trace_log_path=str(tmp_path / "traces.jsonl"),
    )
    return GraphDeps(
        extractor=Extractor(),
        mcp=mcp or FakeMCP(),
        embedder=HashingEmbedding(dimension=1024),
        reranker=None,
        llm=llm,
        vision=vision,
        tracer=build_tracer(settings),
        settings=settings,
        pending_secrets=cache if cache is not None else PendingSecretCache(),
    )


def test_matching_skill_file_is_loaded():
    skill = load_matching_skill()
    assert "inspect_image" in skill
    assert "keyword_search" in skill
    assert "vector_search" in skill
    assert len(AGENT_TOOLS) == 6


async def test_autonomous_agent_selects_image_keyword_detail_and_filters_ghosts(
    tmp_path: Path,
):
    cand_id = str(uuid.uuid4())
    ghost_id = str(uuid.uuid4())
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    img_name = f"{uuid.uuid4().hex}.png"
    (upload_dir / img_name).write_bytes(b"\x89PNG\r\n\x1a\nfake")

    mcp = FakeMCP(
        keyword_results=[
            {
                "id": cand_id,
                "rank": 0.9,
                "summary": "黑色 罗技 鼠标 滚轮旁贴着星星",
                "attrs": {"category": "数码配件", "brand": "罗技", "color": "黑色"},
                "image_path": None,
            }
        ],
        details={
            cand_id: {
                "id": cand_id,
                "raw_text": "第一食堂拾获黑色罗技鼠标",
                "structured_attrs": {"brand": "罗技", "color": "黑色"},
                "image_path": None,
            }
        },
    )
    llm = ScriptedToolLLM(
        turns=[
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "inspect_image", "arguments": "{}"},
                    }
                ],
            },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c2",
                        "type": "function",
                        "function": {
                            "name": "keyword_search",
                            "arguments": '{"keywords": "黑色 罗技 鼠标"}',
                        },
                    }
                ],
            },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c3",
                        "type": "function",
                        "function": {
                            "name": "get_item_detail",
                            "arguments": json.dumps({"item_id": cand_id}),
                        },
                    }
                ],
            },
            {
                "role": "assistant",
                "content": json.dumps(
                    {
                        "matches": [
                            {"item_id": cand_id, "score": 0.92, "reason": "黑色罗技鼠标一致"},
                            {"item_id": ghost_id, "score": 0.99, "reason": "幻觉ID应被过滤"},
                        ],
                        "summary": "已匹配到黑色罗技鼠标",
                    },
                    ensure_ascii=False,
                ),
                "tool_calls": [],
            },
        ]
    )
    vision = FakeVision(
        {
            "category": "数码配件",
            "color": "黑色",
            "visual_caption": "黑色无线鼠标，滚轮旁有金色星星贴纸",
        }
    )
    cache = PendingSecretCache()
    ref = "agent:student_a:test1"
    cache.put(ref, FAKE_CONTACT, FAKE_CLUE)
    deps = _make_deps(tmp_path, llm=llm, vision=vision, mcp=mcp, cache=cache)
    graph = build_agent_post_graph(deps, checkpointer=MemorySaver())

    final = await graph.ainvoke(
        {
            "raw_text": "在食堂丢了个东西",
            "image_path": f"{upload_prefix(upload_dir)}/{img_name}",
            "post_type": "lost",
            "owner_demo_id": "student_a",
            "pending_ref": ref,
        },
        {"configurable": {"thread_id": ref}},
    )

    assert len(vision.calls) == 1
    assert [row["item_id"] for row in final["matches"]] == [cand_id]
    assert final["matches"][0]["score"] == pytest.approx(0.92)
    assert final["top_score"] == pytest.approx(0.92)
    tool_names = [s.get("tool") for s in final["agent_steps"] if s.get("action") == "tool_result"]
    assert tool_names == ["inspect_image", "keyword_search", "get_item_detail"]
    dumped = json.dumps(final, ensure_ascii=False, default=str)
    assert FAKE_CONTACT not in dumped
    assert FAKE_CLUE not in dumped


async def test_autonomous_agent_interrupts_for_clarification_and_resumes(tmp_path: Path):
    cand_id = str(uuid.uuid4())
    mcp = FakeMCP(
        vector_results=[
            {
                "id": cand_id,
                "distance": 0.15,
                "summary": "白色保温杯 杯身印着小猫",
                "attrs": {"category": "生活用品", "color": "白色"},
                "image_path": None,
            }
        ]
    )
    llm = ScriptedToolLLM(
        turns=[
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "q1",
                        "type": "function",
                        "function": {
                            "name": "ask_user_clarification",
                            "arguments": '{"question": "请问杯子是什么颜色、有什么图案？"}',
                        },
                    }
                ],
            },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "v1",
                        "type": "function",
                        "function": {
                            "name": "vector_search",
                            "arguments": '{"query_text": "白色 保温杯 小猫"}',
                        },
                    }
                ],
            },
            {
                "role": "assistant",
                "content": json.dumps(
                    {"matches": [{"item_id": cand_id, "score": 0.88, "reason": "白色小猫保温杯"}]},
                    ensure_ascii=False,
                ),
                "tool_calls": [],
            },
        ]
    )
    cache = PendingSecretCache()
    ref = "agent:student_a:test2"
    cache.put(ref, FAKE_CONTACT, None)
    deps = _make_deps(tmp_path, llm=llm, mcp=mcp, cache=cache)
    graph = build_agent_post_graph(deps, checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": ref}}

    paused = await graph.ainvoke(
        {
            "raw_text": "我丢了一个杯子",
            "post_type": "lost",
            "owner_demo_id": "student_a",
            "pending_ref": ref,
        },
        config,
    )
    assert "__interrupt__" in paused
    assert paused["pending_question"] == "请问杯子是什么颜色、有什么图案？"

    final = await graph.ainvoke(Command(resume={"answer": "白色，上面印着小猫"}), config)
    assert [m["item_id"] for m in final["matches"]] == [cand_id]
    assert final["clarification_count"] == 1
    assert final["clarification_answer"] == "白色，上面印着小猫"


async def test_autonomous_agent_falls_back_cleanly_without_llm(tmp_path: Path):
    cand_id = str(uuid.uuid4())
    mcp = FakeMCP(
        keyword_results=[
            {
                "id": cand_id,
                "rank": 0.8,
                "summary": "黑色 双肩包",
                "attrs": {"category": "服饰箱包", "color": "黑色"},
                "image_path": None,
            }
        ]
    )
    cache = PendingSecretCache()
    ref = "agent:student_a:test3"
    cache.put(ref, FAKE_CONTACT, None)
    deps = _make_deps(tmp_path, llm=None, mcp=mcp, cache=cache)
    graph = build_agent_post_graph(deps, checkpointer=MemorySaver())

    final = await graph.ainvoke(
        {
            "raw_text": "黑色双肩包",
            "post_type": "lost",
            "owner_demo_id": "student_a",
            "pending_ref": ref,
        },
        {"configurable": {"thread_id": ref}},
    )
    assert "agent_no_llm_fallback" in final["warnings"]
    assert final["matches"][0]["item_id"] == cand_id
