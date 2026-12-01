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
    load_category_rules,
    load_matching_skill,
    resolve_category_rule,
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
    assert "lookup_category_rule" in skill
    assert "code_search" in skill
    assert "vector_search" in skill
    assert len(AGENT_TOOLS) == 8


def test_category_rules_kb_covers_all_campus_categories():
    campus = json.loads(
        (Path(__file__).resolve().parents[2] / "data" / "campus.json").read_text(encoding="utf-8")
    )
    kb = load_category_rules()
    for cat in campus["categories"]:
        assert cat in kb["categories"]
        rule = resolve_category_rule(cat)
        assert rule["category"] == cat
        assert rule["trust_ladder"]
        assert rule["clarification_priority"]
        assert rule["form_guidance"]

    assert resolve_category_rule("耳机")["category"] == "电子数码"
    assert resolve_category_rule("未知冷门物品")["category"] == "其他"


async def test_autonomous_agent_uses_category_rule_and_code_search(tmp_path: Path):
    exact_id = str(uuid.uuid4())
    partial_id = str(uuid.uuid4())
    mcp = FakeMCP(
        keyword_results=[
            {
                "id": partial_id,
                "rank": 0.9,
                "summary": "黑色 索尼 耳机 WH-1000XM4",
                "attrs": {"category": "电子数码", "brand": "索尼", "model": "WH-1000XM4"},
                "image_path": None,
            },
            {
                "id": exact_id,
                "rank": 0.7,
                "summary": "黑色 索尼 耳机 WH-1000XM5 序列号 SN8842",
                "attrs": {"category": "电子数码", "brand": "索尼", "model": "WH-1000XM5"},
                "image_path": None,
            },
        ]
    )
    llm = ScriptedToolLLM(
        turns=[
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "r1",
                        "type": "function",
                        "function": {
                            "name": "lookup_category_rule",
                            "arguments": '{"category": "电子数码"}',
                        },
                    },
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {
                            "name": "code_search",
                            "arguments": '{"code": "WH-1000XM5"}',
                        },
                    },
                ],
            },
            {
                "role": "assistant",
                "content": json.dumps(
                    {
                        "matches": [
                            {
                                "item_id": exact_id,
                                "score": 0.96,
                                "reason": "唯一型号编码 WH-1000XM5 精确匹配",
                            }
                        ]
                    },
                    ensure_ascii=False,
                ),
                "tool_calls": [],
            },
        ]
    )
    cache = PendingSecretCache()
    ref = "agent:student_a:code_test"
    cache.put(ref, FAKE_CONTACT, None)
    deps = _make_deps(tmp_path, llm=llm, mcp=mcp, cache=cache)
    graph = build_agent_post_graph(deps, checkpointer=MemorySaver())

    final = await graph.ainvoke(
        {
            "raw_text": "图书馆丢了黑色索尼 WH-1000XM5 耳机",
            "post_type": "lost",
            "owner_demo_id": "student_a",
            "pending_ref": ref,
        },
        {"configurable": {"thread_id": ref}},
    )
    assert [m["item_id"] for m in final["matches"]] == [exact_id]
    assert final["top_score"] == pytest.approx(0.96)
    tool_msgs = [m for m in final["agent_messages"] if m.get("role") == "tool"]
    assert "trust_ladder" in tool_msgs[0]["content"]
    code_payload = json.loads(tool_msgs[1]["content"])
    assert code_payload["results"][0]["item_id"] == exact_id
    assert code_payload["results"][0]["exact_code_matched"] is True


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
    persist_calls = [args for name, args in mcp.calls if name == "persist_item_post"]
    assert len(persist_calls) == 1
    assert persist_calls[0]["image_path"] == f"{upload_prefix(upload_dir)}/{img_name}"
    assert persist_calls[0]["visual_caption"] == "黑色无线鼠标，滚轮旁有金色星星贴纸"
    assert persist_calls[0]["attrs"]["category"] == "数码配件"
    assert persist_calls[0]["attrs"]["color"] == "黑色"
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
    assert cache.has(ref) is True
    assert not any(name == "persist_item_post" for name, _ in mcp.calls)

    final = await graph.ainvoke(Command(resume={"answer": "白色，上面印着小猫"}), config)
    assert [m["item_id"] for m in final["matches"]] == [cand_id]
    assert final["clarification_count"] == 1
    assert final["clarification_answer"] == "白色，上面印着小猫"
    persist_calls = [args for name, args in mcp.calls if name == "persist_item_post"]
    assert len(persist_calls) == 1
    assert "白色，上面印着小猫" in persist_calls[0]["raw_text"]
    assert persist_calls[0]["attrs"].get("color") == "白色"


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


async def test_autonomous_agent_caches_failed_vision_and_persists_pre_tools_first(
    tmp_path: Path,
):
    cand_id = str(uuid.uuid4())
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    img_name = f"{uuid.uuid4().hex}.png"
    (upload_dir / img_name).write_bytes(b"\x89PNG\r\n\x1a\nfake")

    class FailingVision:
        def __init__(self) -> None:
            self.calls = 0

        async def extract_features(self, image_path: str) -> dict[str, Any]:
            self.calls += 1
            raise RuntimeError("simulated timeout")

    vision = FailingVision()
    mcp = FakeMCP(
        keyword_results=[
            {
                "id": cand_id,
                "rank": 0.85,
                "summary": "黑色 耳机",
                "attrs": {"category": "电子数码", "color": "黑色"},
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
                        "id": "i1",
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
                        "id": "i2",
                        "type": "function",
                        "function": {"name": "inspect_image", "arguments": "{}"},
                    },
                    {
                        "id": "k1",
                        "type": "function",
                        "function": {
                            "name": "keyword_search",
                            "arguments": '{"keywords": "黑色 耳机"}',
                        },
                    },
                ],
            },
            {
                "role": "assistant",
                "content": json.dumps(
                    {"matches": [{"item_id": cand_id, "score": 0.85, "reason": "关键词命中"}]},
                    ensure_ascii=False,
                ),
                "tool_calls": [],
            },
        ]
    )
    cache = PendingSecretCache()
    ref = "agent:student_a:vision_cache"
    cache.put(ref, FAKE_CONTACT, None)
    deps = _make_deps(tmp_path, llm=llm, vision=vision, mcp=mcp, cache=cache)
    graph = build_agent_post_graph(deps, checkpointer=MemorySaver())

    final = await graph.ainvoke(
        {
            "raw_text": "黑色耳机",
            "image_path": f"{upload_prefix(upload_dir)}/{img_name}",
            "post_type": "lost",
            "owner_demo_id": "student_a",
            "pending_ref": ref,
        },
        {"configurable": {"thread_id": ref}},
    )
    assert vision.calls == 1
    assert [m["item_id"] for m in final["matches"]] == [cand_id]
    tool_msgs = [json.loads(m["content"]) for m in final["agent_messages"] if m.get("role") == "tool"]
    assert tool_msgs[0]["do_not_retry"] is True
    assert tool_msgs[1]["cached"] is True
