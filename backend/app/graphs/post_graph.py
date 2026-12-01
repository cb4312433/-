"""Graph A: 发帖匹配图 (interrupt → persist → Send fan-out → RRF → rerank → compare → rewrite).

Flow (design §5.1 / §7.1)::

    START → extract_attributes ─┬─(missing key field, first round)→ ask_clarification
                                │                                  │ (interrupt/resume)
                                │                                  └→ extract_attributes
                                └→ persist_item → [Send vector_search, Send keyword_search]
                                                    → rrf_fuse → rerank → llm_compare
                                                    → (top_score < 0.60 & attempts < 1) rewrite_query
                                                    → fan-out again → END

Privacy: the plaintext contact/clue arrive only through
``GraphDeps.pending_secrets`` and are popped once by ``persist_item`` right
before the MCP call.  ``PostState`` (and therefore every checkpoint, prompt and
trace) only ever contains public descriptions/attributes.

Degradation (design §9.2): recall, rerank, LLM compare and query rewriting all
fail soft with a warning; only the MCP persistence call is allowed to raise.
"""
from __future__ import annotations

import json
import uuid
from collections.abc import Mapping, Sequence
from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Send, interrupt

from ..schemas import ItemAttributes
from ..services.image_paths import validate_image_path
from ..services.tokenizer import load_aliases, normalize_text
from ..services.tokenizer import rrf_fuse as reciprocal_rank_fusion
from ..services.tokenizer import tokenize, tokens_str
from ..services.unlock_cache import PendingPostExpired
from .state import GraphDeps, PostState

_FANOUT_TOP_K = 20
_RRF_TOP_N = 15
_RERANK_TOP_N = 5
_LOW_SCORE_THRESHOLD = 0.60
_MAX_RETRIEVAL_ATTEMPTS = 1
_DATASET_TAG = "live"
_MAX_REWRITTEN_QUERY_CHARS = 300

_ALIAS_MAP = load_aliases()

_OPPOSITE_POST_TYPE = {"lost": "found", "found": "lost"}
_ATTR_QUERY_FIELDS = (
    "category",
    "brand",
    "model",
    "color",
    "distinctive_features",
    "location_norm",
    "time_hint",
)
_QUESTION_BY_FIELD = {
    "category": "请问这是什么类型的物品？",
    "color": "请问它是什么颜色？",
    "location_norm": "请问在校园哪个位置？（如 教学楼B栋-3楼）",
}

_COMPARE_SYSTEM_PROMPT = (
    "你是校园失物招领匹配比对器。只输出一个 JSON 对象，不要输出 Markdown 代码围栏或解释："
    '{"matches": [{"item_id": "候选 id", "score": 0~1, "reason": "简短依据"}]}。'
    "只能从给定候选中选择，score 越高越可能是同一件物品；无合适候选时 matches 为空数组。"
    "严禁输出联系方式、核验暗语等隐私信息。"
)
_REWRITE_SYSTEM_PROMPT = (
    "你是校园失物招领检索查询改写器。只输出一行更适合中文向量/全文检索的查询词，"
    "不要输出解释、编号或 Markdown。不得包含联系方式、姓名、学号或核验暗语。"
)


# ---------------------------------------------------------------------------
# Pure helpers (unit-testable without a graph run)
# ---------------------------------------------------------------------------


def opposite_post_type(post_type: str | None) -> str:
    """``lost`` → ``found`` and vice versa (a post matches the other board)."""
    return _OPPOSITE_POST_TYPE.get(str(post_type or "").strip().lower(), "found")


def build_clarification_question(missing_fields: Sequence[str]) -> str:
    """Build the joined clarification question for the missing key fields."""
    questions = [
        _QUESTION_BY_FIELD[field]
        for field in missing_fields or []
        if field in _QUESTION_BY_FIELD
    ]
    return "；".join(questions) if questions else "请补充物品的关键信息。"


def _attrs_query(attrs: Mapping[str, Any] | None) -> str:
    """Space-joined non-empty public attribute values (deterministic query)."""
    if not isinstance(attrs, Mapping):
        return ""
    parts: list[str] = []
    for field in _ATTR_QUERY_FIELDS:
        value = attrs.get(field)
        if isinstance(value, str) and value.strip():
            parts.append(value.strip())
    return " ".join(parts)


def _active_query(attrs: Mapping[str, Any] | None, raw_text: str | None) -> str:
    """Non-empty public attributes plus the public description."""
    attrs_text = _attrs_query(attrs)
    raw = (raw_text or "").strip()
    if raw and attrs_text:
        return f"{raw} {attrs_text}"
    return raw or attrs_text


def _alias_expansions(text: str) -> list[str]:
    """Canonical campus synonyms whose colloquial surface appears in ``text``."""
    normalized = normalize_text(text)
    expansions: list[str] = []
    for surface, canonical in _ALIAS_MAP.items():
        if len(surface) < 2 or surface == canonical:
            continue
        if surface in normalized and canonical not in expansions:
            expansions.append(canonical)
    return expansions


def _fallback_rewrite_query(
    attrs: Mapping[str, Any] | None, raw_text: str | None
) -> str:
    """Deterministic rewrite used when the LLM rewrite is unavailable.

    It expands the original public query with the extracted public attributes and
    the campus canonical synonyms (design §5.3): the second retrieval round must
    never reuse the exact first-round query string.
    """
    raw = (raw_text or "").strip()
    parts: list[str] = [raw] if raw else []
    attrs_text = _attrs_query(attrs)
    if attrs_text:
        parts.append(attrs_text)
    parts.extend(_alias_expansions(raw))

    seen: set[str] = set()
    deduped: list[str] = []
    for part in parts:
        key = normalize_text(part)
        if not key or key in seen:
            continue
        seen.add(key)
        deduped.append(part)
    return " ".join(" ".join(deduped).split())[:_MAX_REWRITTEN_QUERY_CHARS].strip()


def _candidate_text(candidate: Mapping[str, Any]) -> str:
    summary = candidate.get("summary")
    if isinstance(summary, str) and summary.strip():
        return summary.strip()
    return _attrs_query(candidate.get("attrs")) if isinstance(candidate.get("attrs"), Mapping) else ""


def _rows_from_payload(payload: Any) -> list[dict[str, Any]] | None:
    """Accept the JSON object/array shapes ``MCPClient.call_tool`` can return."""
    if isinstance(payload, list):
        return [row for row in payload if isinstance(row, dict) and row.get("id")]
    if isinstance(payload, dict):
        results = payload.get("results")
        if isinstance(results, list):
            return [
                row for row in results if isinstance(row, dict) and row.get("id")
            ]
    return None


def _clamp_score(value: Any) -> float | None:
    try:
        score = float(value)
    except (TypeError, ValueError):
        return None
    return max(0.0, min(1.0, score))


def _overlap_score(query_tokens: set[str], document_tokens: set[str]) -> float:
    """Deterministic token-overlap score in 0..1 (same blend as reranker)."""
    if not query_tokens or not document_tokens:
        return 0.0
    overlap = len(query_tokens & document_tokens)
    coverage = overlap / len(query_tokens)
    union = len(query_tokens | document_tokens)
    jaccard = overlap / union if union else 0.0
    return 0.6 * coverage + 0.4 * jaccard


def _map_rerank_rows(
    rows: Any, candidates: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Map provider ``{"index","score"}`` rows onto fused candidates."""
    if not isinstance(rows, list):
        return []
    mapped: list[dict[str, Any]] = []
    seen: set[int] = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        try:
            index = int(row.get("index"))
        except (TypeError, ValueError):
            continue
        score = _clamp_score(row.get("score"))
        if score is None or index in seen or not 0 <= index < len(candidates):
            continue
        seen.add(index)
        candidate = dict(candidates[index])
        candidate["rerank_score"] = score
        mapped.append(candidate)
    return mapped


def _parse_llm_matches(
    payload: Any, candidate_ids: set[str]
) -> list[dict[str, Any]] | None:
    """Validate an LLM compare payload; ``None`` means unusable structure."""
    if not isinstance(payload, dict):
        return None
    raw = payload.get("matches")
    if not isinstance(raw, list):
        return None
    matches: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        item_id = str(item.get("item_id") or "").strip()
        if item_id not in candidate_ids:
            continue
        score = _clamp_score(item.get("score"))
        if score is None:
            continue
        reason = item.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            reason = None
        matches.append({"item_id": item_id, "score": score, "reason": reason})
    return matches


def _heuristic_matches(
    query: str, candidates: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Deterministic keyword-overlap fallback used when no LLM is configured."""
    query_tokens = set(tokenize(query))
    matches: list[dict[str, Any]] = []
    for candidate in candidates:
        item_id = str(candidate.get("item_id") or "")
        if not item_id:
            continue
        score = round(_overlap_score(query_tokens, set(tokenize(_candidate_text(candidate)))), 6)
        matches.append(
            {
                "item_id": item_id,
                "score": score,
                "reason": "keyword_overlap" if score > 0 else None,
            }
        )
    return matches


def _sort_matches(matches: list[dict[str, Any]]) -> None:
    matches.sort(key=lambda match: (-float(match["score"]), str(match["item_id"])))


def _extract_resume_answer(value: Any) -> str:
    """``Command(resume=...)`` may carry a plain string or ``{"answer": ...}``."""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        answer = value.get("answer")
        if isinstance(answer, str):
            return answer.strip()
    return ""


def _compare_user_prompt(state: PostState, candidates: list[dict[str, Any]]) -> str:
    payload = {
        "post_type": state.get("post_type"),
        "attributes": dict(state.get("extracted_attrs") or {}),
        "public_description": state.get("raw_text") or "",
        "candidates": [
            {
                "item_id": candidate.get("item_id"),
                "summary": _candidate_text(candidate),
                "attributes": dict(candidate.get("attrs") or {}),
            }
            for candidate in candidates
        ],
    }
    return json.dumps(payload, ensure_ascii=False)


def _rewrite_user_prompt(
    state: PostState, attrs: Mapping[str, Any], active_query: str
) -> str:
    payload = {
        "post_type": state.get("post_type"),
        "attributes": dict(attrs),
        "current_query": active_query,
        "public_description": state.get("raw_text") or "",
    }
    return json.dumps(payload, ensure_ascii=False)


class _NullSpan:
    """No-op span used when ``GraphDeps.tracer`` is ``None``."""

    def set_output(self, payload: dict[str, Any]) -> None:  # noqa: ARG002
        return None

    async def __aenter__(self) -> "_NullSpan":
        return self

    async def __aexit__(self, exc_type, exc, traceback) -> bool:  # noqa: ANN001
        return False


_NULL_SPAN = _NullSpan()


def _span(deps: GraphDeps, name: str, metadata: dict[str, Any]):
    tracer = getattr(deps, "tracer", None)
    if tracer is None:
        return _NULL_SPAN
    return tracer.span(name, metadata=metadata)


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------


def build_post_graph(
    deps: GraphDeps, checkpointer: Any = None
) -> CompiledStateGraph:
    """Compile Graph A with the fixed node names from the plan."""
    builder = StateGraph(PostState)

    async def extract_attributes(state: PostState) -> dict[str, Any]:
        metadata = {
            "post_type": state.get("post_type"),
            "has_image": bool(state.get("image_path")),
            "clarification_count": int(state.get("clarification_count") or 0),
        }
        async with _span(deps, "extract_attributes", metadata) as span:
            existing = ItemAttributes(**dict(state.get("extracted_attrs") or {}))
            result = await deps.extractor.extract(
                raw_text=state.get("raw_text") or "",
                image_path=state.get("image_path"),
                existing=existing,
            )
            attrs = result.attributes.model_dump()
            missing = list(result.missing_fields or [])
            clarifications = int(state.get("clarification_count") or 0)
            needs_clarification = bool(missing) and clarifications == 0
            updates: dict[str, Any] = {
                "extracted_attrs": attrs,
                # The caption is a separate public/checkpoint-safe field, not one
                # of the seven ItemAttributes.
                "visual_caption": result.visual_caption,
                "missing_fields": missing,
                # Mirror the pending question into state so GET /threads can
                # answer without digging through the interrupts list.  The
                # interrupt payload below is still the authoritative one.
                "pending_question": (
                    build_clarification_question(missing)
                    if needs_clarification
                    else None
                ),
                "current_node": (
                    "ask_clarification" if needs_clarification else "extract_attributes"
                ),
            }
            if result.warnings:
                updates["warnings"] = list(result.warnings)
            span.set_output(
                {
                    "method": result.method,
                    "missing_fields": missing,
                    "attribute_count": sum(1 for value in attrs.values() if value),
                }
            )
            return updates

    async def ask_clarification(state: PostState) -> dict[str, Any]:
        missing = list(state.get("missing_fields") or [])
        question = build_clarification_question(missing)
        metadata = {"missing_fields": missing, "node": "ask_clarification"}
        async with _span(deps, "ask_clarification", metadata) as span:
            answer = _extract_resume_answer(
                interrupt(
                    {
                        "question": question,
                        "node": "ask_clarification",
                        "allowed_actions": ["resume"],
                        "missing_fields": missing,
                    }
                )
            )
            previous_raw = state.get("raw_text") or ""
            if answer:
                appended_raw = (
                    f"{previous_raw}；补充：{answer}"
                    if previous_raw
                    else f"补充：{answer}"
                )
            else:
                appended_raw = previous_raw
            clarifications = int(state.get("clarification_count") or 0) + 1
            updates: dict[str, Any] = {
                "raw_text": appended_raw,
                "clarification_answer": answer,
                "clarification_count": clarifications,
                "pending_question": None,
                "current_node": "ask_clarification",
            }
            warnings: list[str] = []
            if not answer:
                # Proceed after one round with no answer so the graph can never
                # loop on clarification (design requirement).
                warnings.append("clarification_answer_empty")
                updates["warnings"] = warnings
            span.set_output(
                {
                    "answered": bool(answer),
                    "clarification_count": clarifications,
                    "missing_fields": missing,
                }
            )
            return updates

    async def persist_item(state: PostState) -> dict[str, Any]:
        pending_ref = state.get("pending_ref")
        if not pending_ref:
            raise PendingPostExpired("pending post reference is missing")
        staged = deps.pending_secrets.pop(str(pending_ref))
        if staged is None:
            raise PendingPostExpired(
                "pending post secrets expired before persistence; please repost"
            )
        contact_info, secret_clue = staged

        attrs = dict(state.get("extracted_attrs") or {})
        raw_text = state.get("raw_text") or ""
        visual_caption = state.get("visual_caption")
        active_query = _active_query(attrs, raw_text)
        item_id = str(uuid.uuid5(uuid.NAMESPACE_URL, str(pending_ref)))
        metadata = {
            "post_type": state.get("post_type"),
            "has_image": bool(state.get("image_path")),
            # Existence flag only (the repository exposes has_secret_clue).
            "has_secret_clue": bool(secret_clue),
        }
        async with _span(deps, "persist_item", metadata) as span:
            query_vector = await deps.embedder.embed_one(active_query)
            tokens = tokens_str(active_query)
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
                    "visual_caption": visual_caption,
                },
            )
            if not isinstance(result, dict) or not result.get("item_id"):
                # Persistence is the one non-degradable step: the API streams a
                # clear error instead of pretending the post was stored.
                raise RuntimeError(
                    "persist_item_post returned an unusable payload"
                )
            current_item_id = str(result["item_id"])
            span.set_output(
                {
                    "item_id": current_item_id,
                    "query_length": len(active_query),
                    "token_count": len(tokens.split()),
                }
            )
            return {
                "current_item_id": current_item_id,
                "query_vector": query_vector,
                "active_query": active_query,
                "tokens": tokens,
                "current_node": "persist_item",
            }

    async def vector_search(payload: PostState) -> dict[str, Any]:
        target = payload.get("target_post_type") or "found"
        top_k = int(payload.get("top_k") or _FANOUT_TOP_K)
        metadata = {"target_post_type": target, "top_k": top_k}
        warnings: list[str] = []
        rows: list[dict[str, Any]] = []
        async with _span(deps, "vector_search", metadata) as span:
            try:
                raw_payload = await deps.mcp.call_tool(
                    "vector_recall",
                    {
                        "target_post_type": target,
                        "query_vector": list(payload.get("query_vector") or []),
                        "exclude_id": payload.get("exclude_id"),
                        "top_k": top_k,
                        "dataset_tag": payload.get("dataset_tag") or _DATASET_TAG,
                    },
                )
            except Exception as exc:  # noqa: BLE001 - recall is fail-soft
                warnings.append(f"vector_recall_failed:{type(exc).__name__}")
            else:
                normalized = _rows_from_payload(raw_payload)
                if normalized is None:
                    warnings.append("vector_recall_invalid_payload")
                else:
                    rows = normalized
            span.set_output({"count": len(rows), "warnings": list(warnings)})
        updates: dict[str, Any] = {
            "vector_results": rows,
            "current_node": "vector_search",
        }
        if warnings:
            updates["warnings"] = warnings
        return updates

    async def keyword_search(payload: PostState) -> dict[str, Any]:
        target = payload.get("target_post_type") or "found"
        top_k = int(payload.get("top_k") or _FANOUT_TOP_K)
        metadata = {"target_post_type": target, "top_k": top_k}
        warnings: list[str] = []
        rows: list[dict[str, Any]] = []
        async with _span(deps, "keyword_search", metadata) as span:
            try:
                raw_payload = await deps.mcp.call_tool(
                    "keyword_recall",
                    {
                        "target_post_type": target,
                        "tokens_str": payload.get("tokens") or "",
                        "exclude_id": payload.get("exclude_id"),
                        "top_k": top_k,
                        "dataset_tag": payload.get("dataset_tag") or _DATASET_TAG,
                    },
                )
            except Exception as exc:  # noqa: BLE001 - recall is fail-soft
                warnings.append(f"keyword_recall_failed:{type(exc).__name__}")
            else:
                normalized = _rows_from_payload(raw_payload)
                if normalized is None:
                    warnings.append("keyword_recall_invalid_payload")
                else:
                    rows = normalized
            span.set_output({"count": len(rows), "warnings": list(warnings)})
        updates: dict[str, Any] = {
            "keyword_results": rows,
            "current_node": "keyword_search",
        }
        if warnings:
            updates["warnings"] = warnings
        return updates

    async def rrf_fuse(state: PostState) -> dict[str, Any]:
        vector_rows = list(state.get("vector_results") or [])
        keyword_rows = list(state.get("keyword_results") or [])
        metadata = {
            "vector_count": len(vector_rows),
            "keyword_count": len(keyword_rows),
        }
        async with _span(deps, "rrf_fuse", metadata) as span:
            vector_ids = [
                str(row.get("id"))
                for row in vector_rows
                if isinstance(row, dict) and row.get("id")
            ]
            keyword_ids = [
                str(row.get("id"))
                for row in keyword_rows
                if isinstance(row, dict) and row.get("id")
            ]
            ranked = reciprocal_rank_fusion(
                [vector_ids, keyword_ids], top_n=_RRF_TOP_N
            )
            by_id: dict[str, dict[str, Any]] = {}
            for row in [*vector_rows, *keyword_rows]:
                if not isinstance(row, dict) or not row.get("id"):
                    continue
                by_id.setdefault(str(row["id"]), row)
            candidates: list[dict[str, Any]] = []
            for item_id, fusion_score in ranked:
                row = by_id.get(item_id, {})
                candidates.append(
                    {
                        "item_id": item_id,
                        "score": round(fusion_score, 6),
                        "summary": row.get("summary"),
                        "attrs": dict(row.get("attrs") or {}),
                        "image_path": row.get("image_path"),
                    }
                )
            span.set_output(
                {"fused_count": len(candidates), "top_n": _RRF_TOP_N}
            )
        return {"fused_candidates": candidates, "current_node": "rrf_fuse"}

    async def rerank(state: PostState) -> dict[str, Any]:
        fused = list(state.get("fused_candidates") or [])
        warnings: list[str] = []
        selected: list[dict[str, Any]] = []
        metadata = {
            "candidate_count": len(fused),
            "has_reranker": deps.reranker is not None,
        }
        async with _span(deps, "rerank", metadata) as span:
            if deps.reranker is None or deps.settings.rerank_uses_llm_fallback:
                method = (
                    "llm_fallback"
                    if deps.settings.rerank_uses_llm_fallback
                    else "skipped"
                )
                selected = fused[: _RERANK_TOP_N]
            elif not fused:
                method = "skipped"
            else:
                documents = [_candidate_text(candidate) for candidate in fused]
                try:
                    rows = await deps.reranker.rerank(
                        query=state.get("active_query") or "",
                        documents=documents,
                        top_n=_RERANK_TOP_N,
                    )
                except Exception as exc:  # noqa: BLE001 - rerank is fail-soft
                    warnings.append(f"rerank_failed:{type(exc).__name__}")
                    method = "fallback"
                    selected = fused[: _RERANK_TOP_N]
                else:
                    selected = _map_rerank_rows(rows, fused)
                    if selected:
                        method = "rerank"
                    else:
                        warnings.append("rerank_empty")
                        method = "fallback"
                        selected = fused[: _RERANK_TOP_N]
            span.set_output({"method": method, "count": len(selected)})
        updates: dict[str, Any] = {
            "rerank_candidates": selected,
            "rerank_method": method,
            "current_node": "rerank",
        }
        if warnings:
            updates["warnings"] = warnings
        return updates

    async def llm_compare(state: PostState) -> dict[str, Any]:
        candidates = list(state.get("rerank_candidates") or [])
        query = state.get("active_query") or ""
        warnings: list[str] = []
        if not candidates:
            async with _span(
                deps, "llm_compare", {"candidate_count": 0, "has_llm": deps.llm is not None}
            ) as span:
                span.set_output({"match_count": 0, "top_score": 0.0})
            return {
                "matches": [],
                "top_score": 0.0,
                "current_node": "llm_compare",
            }

        candidate_ids = {
            str(candidate.get("item_id"))
            for candidate in candidates
            if candidate.get("item_id")
        }
        matches: list[dict[str, Any]] = []
        async with _span(
            deps,
            "llm_compare",
            {"candidate_count": len(candidates), "has_llm": deps.llm is not None},
        ) as span:
            parsed: list[dict[str, Any]] | None = None
            if deps.llm is not None:
                try:
                    payload = await deps.llm.chat_json(
                        system=_COMPARE_SYSTEM_PROMPT,
                        user=_compare_user_prompt(state, candidates),
                    )
                except Exception as exc:  # noqa: BLE001 - compare is fail-soft
                    warnings.append(f"llm_compare_failed:{type(exc).__name__}")
                else:
                    parsed = _parse_llm_matches(payload, candidate_ids)
                    if parsed is None:
                        warnings.append("llm_compare_invalid_payload")
                    else:
                        matches = parsed
            if parsed is None:
                # No LLM configured, LLM failure, or unusable payload: use the
                # deterministic token-overlap scorer.
                matches = _heuristic_matches(query, candidates)

            _sort_matches(matches)
            # Vision cross-check vetoes the top-3 visual candidates; a mismatch
            # halves the score but never fails the node.
            query_image = state.get("image_path")
            if deps.vision is not None and query_image:
                # Defense in depth: both paths are re-validated here even if they
                # entered through the API or MCP boundary.  A candidate row may
                # predate the MCP allowlist, and the vision adapter reads bytes.
                query_image_path = validate_image_path(
                    query_image, deps.settings.upload_dir
                )
                if query_image_path is None:
                    warnings.append("query_image_rejected")
                else:
                    by_id = {
                        str(candidate.get("item_id")): candidate
                        for candidate in candidates
                        if candidate.get("item_id")
                    }
                    for match in matches[:3]:
                        candidate = by_id.get(match["item_id"]) or {}
                        candidate_image = candidate.get("image_path")
                        if not candidate_image:
                            continue
                        candidate_image_path = validate_image_path(
                            candidate_image, deps.settings.upload_dir
                        )
                        if candidate_image_path is None:
                            warnings.append("candidate_image_rejected")
                            continue
                        try:
                            verdict = await deps.vision.cross_check(
                                str(query_image_path), str(candidate_image_path)
                            )
                        except Exception as exc:  # noqa: BLE001 - vision is fail-soft
                            warnings.append(
                                f"vision_cross_check_failed:{type(exc).__name__}"
                            )
                            continue
                        if verdict.get("same_item") is not False:
                            continue
                        match["score"] = round(float(match["score"]) * 0.5, 6)
                        reason = verdict.get("reason")
                        prefix = f"{match['reason']}；" if match.get("reason") else ""
                        detail = (
                            f"（{reason}）"
                            if isinstance(reason, str) and reason.strip()
                            else ""
                        )
                        match["reason"] = f"{prefix}vision:same_item=false{detail}"
                    _sort_matches(matches)

            top_score = float(matches[0]["score"]) if matches else 0.0
            span.set_output(
                {"match_count": len(matches), "top_score": top_score}
            )

        updates: dict[str, Any] = {
            "matches": matches,
            "top_score": top_score,
            "current_node": "llm_compare",
        }
        if warnings:
            updates["warnings"] = warnings
        return updates

    async def rewrite_query(state: PostState) -> dict[str, Any]:
        attrs = dict(state.get("extracted_attrs") or {})
        previous_query = state.get("active_query") or ""
        # Deterministic fallback: original public query + extracted attrs + the
        # campus canonical synonyms of the colloquial surfaces it contains.
        fallback = (
            _fallback_rewrite_query(attrs, state.get("raw_text"))
            or _attrs_query(attrs)
            or previous_query
        )
        rewritten = ""
        warnings: list[str] = []
        async with _span(
            deps, "rewrite_query", {"has_llm": deps.llm is not None}
        ) as span:
            if deps.llm is not None:
                try:
                    text = await deps.llm.chat_text(
                        system=_REWRITE_SYSTEM_PROMPT,
                        user=_rewrite_user_prompt(state, attrs, previous_query),
                    )
                except Exception as exc:  # noqa: BLE001 - rewrite is fail-soft
                    warnings.append("rewrite_llm_failed")
                    warnings.append(f"rewrite_llm_failed:{type(exc).__name__}")
                else:
                    rewritten = " ".join(str(text or "").split())[
                        :_MAX_REWRITTEN_QUERY_CHARS
                    ]
            if not rewritten:
                rewritten = fallback
            try:
                query_vector = await deps.embedder.embed_one(rewritten)
            except Exception as exc:  # noqa: BLE001 - keep the old vector
                warnings.append(f"rewrite_embedding_failed:{type(exc).__name__}")
                query_vector = list(state.get("query_vector") or [])
            tokens = tokens_str(rewritten)
            attempts = int(state.get("retrieval_attempts") or 0) + 1
            span.set_output(
                {
                    "rewritten_length": len(rewritten),
                    "retrieval_attempts": attempts,
                }
            )
        updates: dict[str, Any] = {
            "rewritten_query": rewritten,
            # The override is the single source for the recomputed embedding and
            # the second-round keyword tokens (both Send payloads read it).
            "search_query_override": rewritten,
            "active_query": rewritten,
            "query_vector": query_vector,
            "tokens": tokens,
            "retrieval_attempts": attempts,
            "current_node": "rewrite_query",
        }
        if warnings:
            updates["warnings"] = warnings
        return updates

    def route_after_extract(state: PostState) -> str:
        missing = list(state.get("missing_fields") or [])
        clarifications = int(state.get("clarification_count") or 0)
        return (
            "ask_clarification"
            if missing and clarifications == 0
            else "persist_item"
        )

    def route_after_compare(state: PostState) -> str:
        top_score = float(state.get("top_score") or 0.0)
        attempts = int(state.get("retrieval_attempts") or 0)
        if top_score < _LOW_SCORE_THRESHOLD and attempts < _MAX_RETRIEVAL_ATTEMPTS:
            return "rewrite_query"
        return END

    def fanout(state: PostState) -> list[Send]:
        """Parallel Send fan-out used after persist and after query rewriting."""
        payload = {
            "target_post_type": opposite_post_type(state.get("post_type")),
            "query_vector": list(state.get("query_vector") or []),
            "tokens": state.get("tokens") or "",
            "exclude_id": state.get("current_item_id"),
            "top_k": _FANOUT_TOP_K,
            "dataset_tag": _DATASET_TAG,
        }
        return [
            Send("vector_search", dict(payload)),
            Send("keyword_search", dict(payload)),
        ]

    builder.add_node("extract_attributes", extract_attributes)
    builder.add_node("ask_clarification", ask_clarification)
    builder.add_node("persist_item", persist_item)
    builder.add_node("vector_search", vector_search)
    builder.add_node("keyword_search", keyword_search)
    builder.add_node("rrf_fuse", rrf_fuse)
    builder.add_node("rerank", rerank)
    builder.add_node("llm_compare", llm_compare)
    builder.add_node("rewrite_query", rewrite_query)

    builder.add_edge(START, "extract_attributes")
    builder.add_conditional_edges(
        "extract_attributes",
        route_after_extract,
        {"ask_clarification": "ask_clarification", "persist_item": "persist_item"},
    )
    builder.add_edge("ask_clarification", "extract_attributes")
    builder.add_conditional_edges("persist_item", fanout)
    builder.add_edge("vector_search", "rrf_fuse")
    builder.add_edge("keyword_search", "rrf_fuse")
    builder.add_edge("rrf_fuse", "rerank")
    builder.add_edge("rerank", "llm_compare")
    builder.add_conditional_edges(
        "llm_compare",
        route_after_compare,
        {"rewrite_query": "rewrite_query", END: END},
    )
    builder.add_conditional_edges("rewrite_query", fanout)

    return builder.compile(checkpointer=checkpointer)


__all__ = [
    "GraphDeps",
    "PendingPostExpired",
    "build_clarification_question",
    "build_post_graph",
    "opposite_post_type",
]
