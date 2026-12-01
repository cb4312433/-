"""Skill-guided autonomous ReAct Agent graph (Function Calling + MCP tools).

Unlike the deterministic Workflow in ``post_graph.py``, here the LLM reads the
explicit matching Skill SOP (``backend/app/skills/matching_skill.md``) and
autonomously selects which tools to invoke, when to ask the user a clarifying
question (via HITL ``interrupt/resume``), when to retry with alternative
queries, and when to stop and output final matches.

Privacy boundaries remain code-enforced:
- ``contact_info`` and ``secret_clue`` never enter ``AgentPostState`` or prompts.
- Image paths are validated against ``upload_dir`` before any vision call.
- A hard ``max_steps`` ceiling prevents infinite tool loops.
"""
from __future__ import annotations

import asyncio
import json
import operator
import uuid
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import interrupt

from ..services.extractor import extract as rule_extract
from ..services.image_paths import validate_image_path
from ..services.llm_client import extract_json_object
from ..services.tokenizer import normalize_text, tokenize, tokens_str
from ..services.unlock_cache import PendingPostExpired
from .post_graph import (
    _clamp_score,
    _heuristic_matches,
    _rows_from_payload,
    _sort_matches,
    _span,
    opposite_post_type,
)
from .state import GraphDeps, _last_update

_SKILL_PATH = Path(__file__).resolve().parents[1] / "skills" / "matching_skill.md"
_CATEGORY_RULES_PATH = Path(__file__).resolve().parents[3] / "data" / "category_rules.json"
_DEFAULT_MAX_STEPS = 8
_DATASET_TAG = "live"

_FALLBACK_SKILL = (
    "你是校园失物招领自主匹配 Agent。有图先调用 inspect_image；"
    "信息过少可调用 ask_user_clarification；有明确品牌型号优先调用 keyword_search，"
    "语义描述优先调用 vector_search；必要时调用 get_item_detail 或 cross_check_images；"
    '确认后停止调用工具并输出 JSON：{"matches": [{"item_id": "...", "score": 0~1, "reason": "..."}], "summary": "..."}。'
)


def load_matching_skill() -> str:
    """Load the Skill SOP markdown used as the autonomous Agent system prompt."""
    try:
        text = _SKILL_PATH.read_text(encoding="utf-8").strip()
        if text:
            return text
    except OSError:
        pass
    return _FALLBACK_SKILL


def load_category_rules() -> dict[str, Any]:
    """Load the category-specific matching & verification knowledge base."""
    try:
        data = json.loads(_CATEGORY_RULES_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        pass
    return {"trust_tiers": [], "categories": {}}


def resolve_category_rule(category: str | None) -> dict[str, Any]:
    """Return the matched category rule (by exact name or example alias), or fallback."""
    kb = load_category_rules()
    categories = kb.get("categories") if isinstance(kb.get("categories"), dict) else {}
    raw = str(category or "").strip()
    if raw in categories:
        return {"category": raw, **dict(categories[raw])}
    lowered = raw.lower()
    if lowered:
        for name, rule in categories.items():
            if not isinstance(rule, dict):
                continue
            examples = [str(ex).lower() for ex in rule.get("examples") or []]
            if lowered in name.lower() or any(ex in lowered or lowered in ex for ex in examples):
                return {"category": name, **dict(rule)}
    fallback = categories.get("其他") if isinstance(categories.get("其他"), dict) else {}
    return {"category": "其他", **dict(fallback)}


AGENT_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "lookup_category_rule",
            "description": "查询品类匹配规则知识库，获取该品类的信任度阶梯、关键追问字段与核验建议。",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "description": "物品品类或常见名称，如 '电子数码'、'证件卡片'、'耳机'、'双肩包'。",
                    }
                },
                "required": ["category"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "code_search",
            "description": "按唯一编码/设备序列号/型号/卡号尾号做高信任度精确检索（优先级最高）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "唯一标识编码、型号或尾号，如 'WH-1000XM5'、'SN8842'、'M185'、'6612'。",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "返回条数上限，建议 5~10。",
                    },
                },
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_image",
            "description": "当帖子附带图片时，调用视觉模型识别物品品类、颜色、可见文字和外观特征摘要。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ask_user_clarification",
            "description": "当描述或图片线索过少、无法有效区分物品时，向用户提 1 个具体问题请求补充。",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "向用户提出的一句清晰中文追问。",
                    }
                },
                "required": ["question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "keyword_search",
            "description": "按核心关键词（品牌、型号、颜色、品类、地点，空格分隔）在相反类型池中做全文检索。",
            "parameters": {
                "type": "object",
                "properties": {
                    "keywords": {
                        "type": "string",
                        "description": "空格分隔的核心关键词，如 '罗技 鼠标 黑色 第一食堂'。",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "返回条数上限，建议 8~15。",
                    },
                },
                "required": ["keywords"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "vector_search",
            "description": "按自然语言描述在相反类型池中做语义向量检索，适合口语化描述、同义词或外观特征。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query_text": {
                        "type": "string",
                        "description": "用于语义检索的描述文本。",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "返回条数上限，建议 8~15。",
                    },
                },
                "required": ["query_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_item_detail",
            "description": "根据候选物品 UUID 读取其完整公开属性与图片路径（不含任何隐私）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "item_id": {
                        "type": "string",
                        "description": "候选物品 UUID。",
                    }
                },
                "required": ["item_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "cross_check_images",
            "description": "对比失物帖上传图片与某条候选物品的图片是否为同一件物品。",
            "parameters": {
                "type": "object",
                "properties": {
                    "candidate_item_id": {
                        "type": "string",
                        "description": "候选物品 UUID。",
                    }
                },
                "required": ["candidate_item_id"],
            },
        },
    },
]


class AgentPostState(TypedDict, total=False):
    """State for the autonomous Skill-guided ReAct agent (public fields only)."""

    # -- request input -----------------------------------------------------
    raw_text: str
    image_path: str | None
    post_type: str
    owner_demo_id: str
    pending_ref: str

    # -- shared public checkpoint fields (matches PostState contract) ------
    extracted_attrs: dict[str, Any]
    visual_caption: str | None
    missing_fields: list[str]
    clarification_count: int
    clarification_answer: str | None
    pending_question: str | None
    current_item_id: str | None
    matches: list[dict[str, Any]]
    top_score: float
    warnings: Annotated[list[str], operator.add]
    current_node: Annotated[str | None, _last_update]

    # -- autonomous ReAct state -------------------------------------------
    agent_messages: list[dict[str, Any]]
    agent_steps: list[dict[str, Any]]
    agent_step_count: int
    pending_tool_calls: list[dict[str, Any]]
    observed_candidates: dict[str, dict[str, Any]]
    vision_results: dict[str, Any]
    final_assistant_text: str | None


def _parse_tool_args(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return {}


def _extract_clarification_question(tool_calls: list[dict[str, Any]]) -> str | None:
    for call in tool_calls:
        fn = call.get("function") if isinstance(call, dict) else None
        if isinstance(fn, dict) and fn.get("name") == "ask_user_clarification":
            args = _parse_tool_args(fn.get("arguments"))
            q = str(args.get("question") or "").strip()
            return q or "请补充物品的关键区分特征（如颜色、品牌或丢失地点）。"
    return None


def _extract_resume_text(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        ans = value.get("answer")
        if isinstance(ans, str):
            return ans.strip()
    return ""


def _parse_agent_final_matches(
    text: str | None,
    observed: dict[str, dict[str, Any]],
) -> list[dict[str, Any]] | None:
    if not text or not observed:
        return None
    try:
        payload = extract_json_object(text)
    except Exception:  # noqa: BLE001
        return None
    raw = payload.get("matches")
    if not isinstance(raw, list):
        return None
    allowed_ids = set(observed)
    matches: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, dict):
            continue
        item_id = str(item.get("item_id") or "").strip()
        if item_id not in allowed_ids or item_id in seen:
            continue
        score = _clamp_score(item.get("score"))
        if score is None:
            continue
        seen.add(item_id)
        reason = item.get("reason")
        matches.append(
            {
                "item_id": item_id,
                "score": score,
                "reason": reason.strip() if isinstance(reason, str) and reason.strip() else None,
            }
        )
    _sort_matches(matches)
    return matches


def _initial_user_message(state: AgentPostState, attrs: dict[str, Any]) -> str:
    payload = {
        "post_type": state.get("post_type") or "lost",
        "target_search_pool": opposite_post_type(state.get("post_type")),
        "raw_text": state.get("raw_text") or "",
        "has_image": bool(state.get("image_path")),
        "initial_rule_attrs": {k: v for k, v in attrs.items() if v},
    }
    return (
        "收到一条新的校园失物/招领帖子，请严格按 Skill 规则自主决定检索与核验步骤：\n"
        + json.dumps(payload, ensure_ascii=False)
    )


def build_agent_post_graph(
    deps: GraphDeps,
    checkpointer: Any = None,
    *,
    max_steps: int = _DEFAULT_MAX_STEPS,
) -> CompiledStateGraph:
    """Compile the autonomous Skill-guided ReAct matching graph."""
    builder = StateGraph(AgentPostState)
    skill_prompt = load_matching_skill()

    async def agent_prepare(state: AgentPostState) -> dict[str, Any]:
        raw_text = state.get("raw_text") or ""
        async with _span(
            deps,
            "agent_prepare",
            {"post_type": state.get("post_type"), "has_image": bool(state.get("image_path"))},
        ) as span:
            rule_payload = rule_extract(raw_text)
            attrs = dict(rule_payload.get("attributes") or {})
            missing = list(rule_payload.get("missing_fields") or [])
            messages = [
                {"role": "system", "content": skill_prompt},
                {"role": "user", "content": _initial_user_message(state, attrs)},
            ]
            span.set_output({"attrs_count": sum(1 for v in attrs.values() if v)})
        return {
            "extracted_attrs": attrs,
            "missing_fields": missing,
            "clarification_count": 0,
            "agent_messages": messages,
            "agent_steps": [],
            "agent_step_count": 0,
            "pending_tool_calls": [],
            "observed_candidates": {},
            "vision_results": {},
            "current_node": "agent_prepare",
        }

    async def _ensure_persisted(state: AgentPostState) -> dict[str, Any]:
        """Persist the post once, after any image inspection or clarification."""
        existing = state.get("current_item_id")
        if existing:
            return {"current_item_id": str(existing)}
        pending_ref = state.get("pending_ref")
        if not pending_ref:
            raise PendingPostExpired("pending post reference is missing")
        staged = deps.pending_secrets.pop(str(pending_ref))
        if staged is None:
            raise PendingPostExpired(
                "pending post secrets expired before persistence; please repost"
            )
        contact_info, secret_clue = staged
        raw_text = state.get("raw_text") or ""
        attrs = dict(state.get("extracted_attrs") or {})
        item_id = str(uuid.uuid5(uuid.NAMESPACE_URL, str(pending_ref)))
        async with _span(
            deps,
            "persist_item",
            {"post_type": state.get("post_type"), "has_image": bool(state.get("image_path"))},
        ) as span:
            result = await deps.mcp.call_tool(
                "persist_item_post",
                {
                    "post_type": state.get("post_type") or "lost",
                    "raw_text": raw_text,
                    "attrs": attrs,
                    "contact_info": contact_info,
                    "secret_clue": secret_clue,
                    "image_path": state.get("image_path"),
                    "owner_demo_id": state.get("owner_demo_id") or "demo",
                    "item_id": item_id,
                    "dataset_tag": _DATASET_TAG,
                    "visual_caption": state.get("visual_caption"),
                },
            )
            if not isinstance(result, dict) or not result.get("item_id"):
                raise RuntimeError("persist_item_post returned an unusable payload")
            current_item_id = str(result["item_id"])
            span.set_output({"item_id": current_item_id})
        return {"current_item_id": current_item_id}

    async def agent_reason(state: AgentPostState) -> dict[str, Any]:
        step_count = int(state.get("agent_step_count") or 0)
        steps = list(state.get("agent_steps") or [])
        messages = list(state.get("agent_messages") or [])
        warnings: list[str] = []

        async with _span(
            deps,
            "agent_reason",
            {"step": step_count + 1, "has_llm": deps.llm is not None},
        ) as span:
            if deps.llm is None:
                warnings.append("agent_no_llm_fallback")
                steps.append(
                    {
                        "step": step_count + 1,
                        "action": "fallback",
                        "summary": "未配置文本大模型，自动降级为本地混合检索",
                    }
                )
                span.set_output({"action": "fallback_no_llm"})
                return {
                    "pending_tool_calls": [],
                    "agent_steps": steps,
                    "warnings": warnings,
                    "current_node": "agent_reason",
                }

            if step_count >= max_steps:
                warnings.append("agent_max_steps_reached")
                steps.append(
                    {
                        "step": step_count + 1,
                        "action": "stop",
                        "summary": f"达到最大自主步数上限（{max_steps}），进入结果汇总",
                    }
                )
                span.set_output({"action": "max_steps"})
                return {
                    "pending_tool_calls": [],
                    "agent_steps": steps,
                    "warnings": warnings,
                    "current_node": "agent_reason",
                }

            try:
                assistant_msg = await deps.llm.chat_with_tools(
                    messages=messages,
                    tools=AGENT_TOOLS,
                    tool_choice="auto",
                )
            except Exception as exc:  # noqa: BLE001 - fail-soft fallback
                warnings.append(f"agent_llm_failed:{type(exc).__name__}")
                steps.append(
                    {
                        "step": step_count + 1,
                        "action": "fallback",
                        "summary": f"模型调用异常（{type(exc).__name__}），降级本地检索",
                    }
                )
                span.set_output({"action": "llm_error"})
                return {
                    "pending_tool_calls": [],
                    "agent_steps": steps,
                    "warnings": warnings,
                    "current_node": "agent_reason",
                }

            tool_calls = list(assistant_msg.get("tool_calls") or [])
            content = assistant_msg.get("content")
            recorded_msg: dict[str, Any] = {
                "role": "assistant",
                "content": content if content is not None else "",
            }
            if tool_calls:
                recorded_msg["tool_calls"] = tool_calls
            messages.append(recorded_msg)

            next_step = step_count + 1
            if tool_calls:
                chosen = [
                    str((call.get("function") or {}).get("name") or "unknown")
                    for call in tool_calls
                ]
                steps.append(
                    {
                        "step": next_step,
                        "action": "tool_call",
                        "tools": chosen,
                        "summary": f"自主决定调用工具：{', '.join(chosen)}",
                    }
                )
                pending_q = _extract_clarification_question(tool_calls)
                span.set_output({"action": "tool_call", "tools": chosen})
                return {
                    "agent_messages": messages,
                    "agent_steps": steps,
                    "agent_step_count": next_step,
                    "pending_tool_calls": tool_calls,
                    "pending_question": pending_q,
                    "current_node": "agent_reason",
                }

            steps.append(
                {
                    "step": next_step,
                    "action": "final",
                    "summary": "自主判定线索充足，结束检索并输出最终匹配",
                }
            )
            span.set_output({"action": "final"})
            return {
                "agent_messages": messages,
                "agent_steps": steps,
                "agent_step_count": next_step,
                "pending_tool_calls": [],
                "final_assistant_text": content if isinstance(content, str) else None,
                "pending_question": None,
                "current_node": "agent_reason",
            }

    _PERSIST_REQUIRED_TOOLS = frozenset(
        {
            "code_search",
            "keyword_search",
            "vector_search",
            "get_item_detail",
            "cross_check_images",
        }
    )

    async def _execute_one_tool(
        name: str,
        args: dict[str, Any],
        state: AgentPostState,
        observed: dict[str, dict[str, Any]],
        vision_results: dict[str, Any],
        warnings: list[str],
        *,
        allow_persist: bool = True,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Run a single autonomous tool call; returns (tool_output, state_patch)."""
        target = opposite_post_type(state.get("post_type"))
        exclude_id = state.get("current_item_id")
        patch: dict[str, Any] = {}

        if allow_persist and not exclude_id and name in _PERSIST_REQUIRED_TOOLS:
            persist_patch = await _ensure_persisted(state)
            patch.update(persist_patch)
            exclude_id = persist_patch["current_item_id"]

        if name == "lookup_category_rule":
            category = str(args.get("category") or "").strip()
            return resolve_category_rule(category), patch

        if name == "code_search":
            code = str(args.get("code") or "").strip()
            top_k = max(1, min(20, int(args.get("top_k") or 8)))
            tokens = tokens_str(code)
            code_norm = normalize_text(code)
            if not tokens or not code_norm:
                return {"results": []}, patch
            try:
                raw_payload = await deps.mcp.call_tool(
                    "keyword_recall",
                    {
                        "target_post_type": target,
                        "tokens_str": tokens,
                        "exclude_id": exclude_id,
                        "top_k": top_k,
                        "dataset_tag": _DATASET_TAG,
                    },
                )
            except Exception as exc:  # noqa: BLE001
                warnings.append(f"code_search_failed:{type(exc).__name__}")
                return {"error": f"code_search_failed:{type(exc).__name__}"}, patch
            rows = _rows_from_payload(raw_payload) or []
            enriched_rows: list[dict[str, Any]] = []
            for row in rows:
                row_id = str(row["id"])
                observed[row_id] = row
                haystack = normalize_text(
                    f"{row.get('summary') or ''} {json.dumps(row.get('attrs') or {}, ensure_ascii=False)}"
                )
                exact_hit = code_norm in haystack
                enriched_rows.append(
                    {
                        "item_id": row_id,
                        "exact_code_matched": exact_hit,
                        "rank": row.get("rank"),
                        "summary": row.get("summary"),
                        "attrs": row.get("attrs"),
                        "has_image": bool(row.get("image_path")),
                    }
                )
            enriched_rows.sort(
                key=lambda item: (not item["exact_code_matched"], -(float(item.get("rank") or 0.0)))
            )
            return {"code_norm": code_norm, "results": enriched_rows}, patch

        if name == "inspect_image":
            cached = vision_results.get("inspect")
            if isinstance(cached, dict):
                return {**cached, "cached": True}, patch
            image_path = state.get("image_path")
            if not image_path:
                return {"error": "no_image_uploaded"}, patch
            if deps.vision is None:
                warnings.append("vision_skipped_no_key")
                return {"error": "vision_llm_disabled"}, patch
            validated = validate_image_path(image_path, deps.settings.upload_dir)
            if validated is None:
                warnings.append("query_image_rejected")
                return {"error": "invalid_image_path"}, patch
            try:
                features = await deps.vision.extract_features(str(validated))
            except Exception as exc:  # noqa: BLE001
                warnings.append(f"vision_call_failed:{type(exc).__name__}")
                err_payload = {
                    "error": f"vision_failed:{type(exc).__name__}",
                    "do_not_retry": True,
                    "hint": "视觉看图本次调用失败，请勿再次调用 inspect_image，请直接根据已有文字描述继续检索。",
                }
                vision_results["inspect"] = err_payload
                return err_payload, patch
            if isinstance(features, dict):
                attrs = dict(state.get("extracted_attrs") or {})
                attrs_changed = False
                for field in ("category", "color", "distinctive_features"):
                    val = features.get(field)
                    if (
                        isinstance(val, str)
                        and val.strip()
                        and not str(attrs.get(field) or "").strip()
                    ):
                        attrs[field] = val.strip()
                        attrs_changed = True
                if attrs_changed:
                    patch["extracted_attrs"] = attrs
                if features.get("visual_caption"):
                    patch["visual_caption"] = str(features["visual_caption"])
            result_payload = {"features": features}
            vision_results["inspect"] = result_payload
            return result_payload, patch

        if name == "ask_user_clarification":
            question = str(args.get("question") or "").strip() or "请补充物品的关键特征。"
            if int(state.get("clarification_count") or 0) >= 1:
                return {
                    "note": "already_clarified_once",
                    "previous_answer": state.get("clarification_answer") or "",
                }, patch
            answer = _extract_resume_text(
                interrupt(
                    {
                        "question": question,
                        "node": "agent_tools",
                        "allowed_actions": ["resume"],
                    }
                )
            )
            patch["clarification_count"] = int(state.get("clarification_count") or 0) + 1
            patch["clarification_answer"] = answer
            patch["pending_question"] = None
            if answer:
                updated_raw = f"{state.get('raw_text') or ''}；补充：{answer}".strip("；")
                patch["raw_text"] = updated_raw
                re_extracted = rule_extract(updated_raw)
                attrs = dict(state.get("extracted_attrs") or {})
                for field, val in dict(re_extracted.get("attributes") or {}).items():
                    if (
                        isinstance(val, str)
                        and val.strip()
                        and not str(attrs.get(field) or "").strip()
                    ):
                        attrs[field] = val.strip()
                patch["extracted_attrs"] = attrs
            return {"user_answer": answer or "（用户未填写补充）"}, patch

        if name == "keyword_search":
            kw = str(args.get("keywords") or "").strip()
            top_k = max(1, min(20, int(args.get("top_k") or 10)))
            tokens = tokens_str(kw)
            if not tokens:
                return {"results": []}, patch
            try:
                raw_payload = await deps.mcp.call_tool(
                    "keyword_recall",
                    {
                        "target_post_type": target,
                        "tokens_str": tokens,
                        "exclude_id": exclude_id,
                        "top_k": top_k,
                        "dataset_tag": _DATASET_TAG,
                    },
                )
            except Exception as exc:  # noqa: BLE001
                warnings.append(f"keyword_recall_failed:{type(exc).__name__}")
                return {"error": f"keyword_recall_failed:{type(exc).__name__}"}, patch
            rows = _rows_from_payload(raw_payload) or []
            for row in rows:
                observed[str(row["id"])] = row
            return {
                "results": [
                    {
                        "item_id": str(row["id"]),
                        "rank": row.get("rank"),
                        "summary": row.get("summary"),
                        "attrs": row.get("attrs"),
                        "has_image": bool(row.get("image_path")),
                    }
                    for row in rows
                ]
            }, patch

        if name == "vector_search":
            query_text = str(args.get("query_text") or "").strip() or (state.get("raw_text") or "")
            top_k = max(1, min(20, int(args.get("top_k") or 10)))
            try:
                vector = await deps.embedder.embed_one(query_text)
                raw_payload = await deps.mcp.call_tool(
                    "vector_recall",
                    {
                        "target_post_type": target,
                        "query_vector": vector,
                        "exclude_id": exclude_id,
                        "top_k": top_k,
                        "dataset_tag": _DATASET_TAG,
                    },
                )
            except Exception as exc:  # noqa: BLE001
                warnings.append(f"vector_recall_failed:{type(exc).__name__}")
                return {"error": f"vector_recall_failed:{type(exc).__name__}"}, patch
            rows = _rows_from_payload(raw_payload) or []
            for row in rows:
                observed[str(row["id"])] = row
            return {
                "results": [
                    {
                        "item_id": str(row["id"]),
                        "distance": row.get("distance"),
                        "summary": row.get("summary"),
                        "attrs": row.get("attrs"),
                        "has_image": bool(row.get("image_path")),
                    }
                    for row in rows
                ]
            }, patch

        if name == "get_item_detail":
            item_id = str(args.get("item_id") or "").strip()
            if not item_id:
                return {"error": "missing_item_id"}, patch
            try:
                detail = await deps.mcp.call_tool("get_item_public_detail", {"item_id": item_id})
            except Exception as exc:  # noqa: BLE001
                return {"error": f"detail_failed:{type(exc).__name__}"}, patch
            if isinstance(detail, dict) and detail.get("id"):
                observed[str(detail["id"])] = {
                    "id": str(detail["id"]),
                    "summary": detail.get("raw_text") or "",
                    "attrs": detail.get("structured_attrs") or {},
                    "image_path": detail.get("image_path"),
                }
            return {"detail": detail}, patch

        if name == "cross_check_images":
            cand_id = str(args.get("candidate_item_id") or "").strip()
            cache_key = f"cross:{cand_id}" if cand_id else ""
            if cache_key and isinstance(vision_results.get(cache_key), dict):
                return {**vision_results[cache_key], "cached": True}, patch
            query_image = state.get("image_path")
            if not query_image:
                return {"error": "query_has_no_image"}, patch
            if deps.vision is None:
                return {"error": "vision_llm_disabled"}, patch
            q_path = validate_image_path(query_image, deps.settings.upload_dir)
            if q_path is None:
                return {"error": "invalid_query_image"}, patch
            cand_row = observed.get(cand_id)
            cand_image = cand_row.get("image_path") if isinstance(cand_row, dict) else None
            if not cand_image and cand_id:
                try:
                    detail = await deps.mcp.call_tool("get_item_public_detail", {"item_id": cand_id})
                    if isinstance(detail, dict):
                        cand_image = detail.get("image_path")
                except Exception:  # noqa: BLE001
                    cand_image = None
            if not cand_image:
                return {"error": "candidate_has_no_image"}, patch
            c_path = validate_image_path(cand_image, deps.settings.upload_dir)
            if c_path is None:
                return {"error": "candidate_image_outside_upload_allowlist"}, patch
            try:
                verdict = await deps.vision.cross_check(str(q_path), str(c_path))
            except Exception as exc:  # noqa: BLE001
                err_payload = {
                    "error": f"cross_check_failed:{type(exc).__name__}",
                    "do_not_retry": True,
                    "hint": "视觉对比本次失败，请勿对同一候选重复调用 cross_check_images，请直接结合文字与属性综合判断。",
                }
                if cache_key:
                    vision_results[cache_key] = err_payload
                return err_payload, patch
            verdict_payload = {"verdict": verdict}
            if cache_key:
                vision_results[cache_key] = verdict_payload
            return verdict_payload, patch

        return {"error": f"unknown_tool:{name}"}, patch

    async def agent_tools(state: AgentPostState) -> dict[str, Any]:
        calls = list(state.get("pending_tool_calls") or [])
        messages = list(state.get("agent_messages") or [])
        steps = list(state.get("agent_steps") or [])
        observed = dict(state.get("observed_candidates") or {})
        vision_results = dict(state.get("vision_results") or {})
        warnings: list[str] = []
        merged_patch: dict[str, Any] = {}

        async with _span(
            deps,
            "agent_tools",
            {"tool_count": len(calls)},
        ) as span:
            has_pending_clarification = int(state.get("clarification_count") or 0) == 0 and any(
                isinstance(c, dict)
                and (c.get("function") or {}).get("name") == "ask_user_clarification"
                for c in calls
            )
            parsed_calls: list[tuple[str, str, dict[str, Any]]] = []
            for call in calls:
                call_id = str(call.get("id") or f"call_{uuid.uuid4().hex[:8]}")
                fn = call.get("function") if isinstance(call, dict) else {}
                name = str((fn or {}).get("name") or "")
                args = _parse_tool_args((fn or {}).get("arguments"))
                parsed_calls.append((call_id, name, args))

            results_by_idx: dict[int, tuple[dict[str, Any], dict[str, Any]]] = {}
            if has_pending_clarification or len(parsed_calls) <= 1:
                for idx, (_call_id, name, args) in enumerate(parsed_calls):
                    output, patch = await _execute_one_tool(
                        name,
                        args,
                        {**state, **merged_patch},
                        observed,
                        vision_results,
                        warnings,
                        allow_persist=not has_pending_clarification,
                    )
                    merged_patch.update(patch)
                    results_by_idx[idx] = (output, patch)
            else:
                pre_indices = [
                    idx
                    for idx, (_cid, name, _args) in enumerate(parsed_calls)
                    if name not in _PERSIST_REQUIRED_TOOLS
                ]
                post_indices = [
                    idx
                    for idx, (_cid, name, _args) in enumerate(parsed_calls)
                    if name in _PERSIST_REQUIRED_TOOLS
                ]
                if pre_indices:
                    pre_outputs = await asyncio.gather(
                        *(
                            _execute_one_tool(
                                parsed_calls[idx][1],
                                parsed_calls[idx][2],
                                {**state, **merged_patch},
                                observed,
                                vision_results,
                                warnings,
                                allow_persist=False,
                            )
                            for idx in pre_indices
                        )
                    )
                    for idx, (output, patch) in zip(pre_indices, pre_outputs, strict=True):
                        merged_patch.update(patch)
                        results_by_idx[idx] = (output, patch)

                if post_indices:
                    working_state = {**state, **merged_patch}
                    if not working_state.get("current_item_id"):
                        persist_patch = await _ensure_persisted(working_state)
                        merged_patch.update(persist_patch)
                        working_state = {**state, **merged_patch}
                    post_outputs = await asyncio.gather(
                        *(
                            _execute_one_tool(
                                parsed_calls[idx][1],
                                parsed_calls[idx][2],
                                working_state,
                                observed,
                                vision_results,
                                warnings,
                                allow_persist=False,
                            )
                            for idx in post_indices
                        )
                    )
                    for idx, (output, patch) in zip(post_indices, post_outputs, strict=True):
                        merged_patch.update(patch)
                        results_by_idx[idx] = (output, patch)

            for idx, (call_id, name, args) in enumerate(parsed_calls):
                output, _patch = results_by_idx[idx]
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": json.dumps(output, ensure_ascii=False, default=str),
                    }
                )
                result_count = (
                    len(output.get("results", []))
                    if isinstance(output.get("results"), list)
                    else None
                )
                steps.append(
                    {
                        "step": int(state.get("agent_step_count") or 0),
                        "action": "tool_result",
                        "tool": name,
                        "args": args,
                        "summary": (
                            f"工具 {name} 返回 {result_count} 条结果"
                            if result_count is not None
                            else f"工具 {name} 执行完成"
                        ),
                    }
                )
            span.set_output({"observed_count": len(observed)})

        updates: dict[str, Any] = {
            **merged_patch,
            "agent_messages": messages,
            "agent_steps": steps,
            "observed_candidates": observed,
            "vision_results": vision_results,
            "pending_tool_calls": [],
            "current_node": "agent_tools",
        }
        if warnings:
            updates["warnings"] = warnings
        return updates

    async def finalize_matches(state: AgentPostState) -> dict[str, Any]:
        observed = dict(state.get("observed_candidates") or {})
        raw_text = state.get("raw_text") or ""
        clarification = state.get("clarification_answer") or ""
        effective_query = f"{raw_text} {clarification}".strip()
        warnings: list[str] = []
        persisted_patch: dict[str, Any] = {}

        async with _span(
            deps,
            "finalize_matches",
            {"observed_count": len(observed)},
        ) as span:
            if not state.get("current_item_id"):
                persisted_patch = await _ensure_persisted(state)
                state = {**state, **persisted_patch}
            matches = _parse_agent_final_matches(
                state.get("final_assistant_text"), observed
            )
            if matches is None:
                if not observed:
                    # Fallback recall when LLM was absent or stopped without searching.
                    target = opposite_post_type(state.get("post_type"))
                    exclude_id = state.get("current_item_id")
                    try:
                        vec = await deps.embedder.embed_one(effective_query)
                        v_raw = await deps.mcp.call_tool(
                            "vector_recall",
                            {
                                "target_post_type": target,
                                "query_vector": vec,
                                "exclude_id": exclude_id,
                                "top_k": 10,
                                "dataset_tag": _DATASET_TAG,
                            },
                        )
                        for row in _rows_from_payload(v_raw) or []:
                            observed[str(row["id"])] = row
                    except Exception as exc:  # noqa: BLE001
                        warnings.append(f"fallback_vector_failed:{type(exc).__name__}")
                    try:
                        k_raw = await deps.mcp.call_tool(
                            "keyword_recall",
                            {
                                "target_post_type": target,
                                "tokens_str": tokens_str(effective_query),
                                "exclude_id": exclude_id,
                                "top_k": 10,
                                "dataset_tag": _DATASET_TAG,
                            },
                        )
                        for row in _rows_from_payload(k_raw) or []:
                            observed[str(row["id"])] = row
                    except Exception as exc:  # noqa: BLE001
                        warnings.append(f"fallback_keyword_failed:{type(exc).__name__}")

                candidates = [
                    {
                        "item_id": item_id,
                        "summary": row.get("summary") or "",
                        "attrs": dict(row.get("attrs") or {}),
                    }
                    for item_id, row in observed.items()
                ]
                matches = _heuristic_matches(effective_query, candidates)[:5]
                _sort_matches(matches)

            top_score = float(matches[0]["score"]) if matches else 0.0
            span.set_output({"match_count": len(matches), "top_score": top_score})

        updates: dict[str, Any] = {
            **persisted_patch,
            "matches": matches,
            "top_score": top_score,
            "current_node": "finalize_matches",
        }
        if warnings:
            updates["warnings"] = warnings
        return updates

    def route_after_reason(state: AgentPostState) -> str:
        if state.get("pending_tool_calls"):
            return "agent_tools"
        return "finalize_matches"

    builder.add_node("agent_prepare", agent_prepare)
    builder.add_node("agent_reason", agent_reason)
    builder.add_node("agent_tools", agent_tools)
    builder.add_node("finalize_matches", finalize_matches)

    builder.add_edge(START, "agent_prepare")
    builder.add_edge("agent_prepare", "agent_reason")
    builder.add_conditional_edges(
        "agent_reason",
        route_after_reason,
        {"agent_tools": "agent_tools", "finalize_matches": "finalize_matches"},
    )
    builder.add_edge("agent_tools", "agent_reason")
    builder.add_edge("finalize_matches", END)

    return builder.compile(checkpointer=checkpointer)


__all__ = [
    "AGENT_TOOLS",
    "AgentPostState",
    "build_agent_post_graph",
    "load_category_rules",
    "load_matching_skill",
    "resolve_category_rule",
]
