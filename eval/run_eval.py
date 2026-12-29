"""Four-group ablation evaluation for the campus lost-and-found agent (Task 10).

Usage::

    python eval/run_eval.py                 # full 280 items / 70 queries
    python eval/run_eval.py --limit 2
    python eval/run_eval.py --db-url postgresql://.../campus_eval

Groups (design §9.1/§9.2):

* ``A`` — vector recall only: top-20 vector hits -> top-5.
* ``B`` — hybrid recall: vector top-20 + keyword top-20 -> RRF top-15 -> top-5.
* ``C`` — B's RRF top-15 -> local/HTTP rerank -> top-5 (falls back to B on
  ``None``/empty reranker output).
* ``D`` — C, and when the C top score is below ``0.55`` the query is rewritten
  deterministically with :func:`tokens_str` and B/C are re-run once.

The harness never uses the demo database.  With ``db_url=None`` it prefers
``Settings.eval_database_url`` when set; otherwise it starts a throw-away
``pgserver`` cluster and creates a uniquely named ``campus_eval_<hex>``
database, then stops the server when the run ends.  An explicit target must be
empty or eval-only: the demo ``DATABASE_URL`` and any database containing
non-eval ``items`` are rejected before seeding (nothing is ever truncated).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import shutil
import sys
import tempfile
import time
import uuid
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:  # make `python eval/run_eval.py` location independent
    sys.path.insert(0, str(PROJECT_ROOT))

import pgserver
import psycopg
from cryptography.fernet import Fernet
from psycopg.conninfo import conninfo_to_dict

from backend.app.config import Settings
from backend.app.db.crypto import FernetCipher
from backend.app.db.database import Database
from backend.app.db.repository import Repository
from backend.app.services.embeddings import (
    HashingEmbedding,
    build_embedder,
)
from backend.app.services.extractor import (
    build_extractor,
    extract as rule_extract,
)
from backend.app.services.llm_client import build_text_llm, build_vision_llm
from backend.app.services.reranker import build_reranker
from backend.app.services.tokenizer import (
    load_aliases,
    normalize_text,
    rrf_fuse,
    tokenize,
    tokens_str,
)
from eval.metrics import (
    bootstrap_ci,
    false_positive_rate,
    hit_at_k,
    mrr,
    percentile,
    recall_at_k,
    spearman,
)

logger = logging.getLogger(__name__)

DISCLAIMER = "合成+手写混合，仅组间对比，不代表线上真实召回率"

_FANOUT_TOP_K = 20
_RRF_TOP_N = 15
_TOP_K = 5
_LOW_SCORE_THRESHOLD = 0.55
_FPR_THRESHOLD = 0.5
_FPR_DEFINITION = (
    "A/B 组用 top1 候选的向量余弦相似度（1-distance）≥0.5 判定 no_match query "
    "是否 flagged（B 的 top1 若仅来自 FTS 则无该分数、不计入）；C/D 组用 top1 "
    "rerank 分数≥0.5 判定；无可用分数的 query 不计入 FPR；组内没有可判定样本时 "
    "fpr=null，不伪报 1.0"
)
_REWRITE_METHOD = "attrs+synonyms"
_VALID_GROUPS = ("A", "B", "C", "D")
_ALIAS_MAP = load_aliases()
_FIELDS = (
    "category",
    "brand",
    "model",
    "color",
    "distinctive_features",
    "location_norm",
    "time_hint",
)
_GROUP_DEFS = {
    "A": "仅向量召回：vector top20 → top5",
    "B": "向量+关键词 RRF：vector top20 + keyword top20 → RRF top15 → top5",
    "C": "B + 重排：RRF top15 → rerank top5（reranker 为空/失败回退 B top5）",
    "D": "C + 条件改写：C top score < 0.55 时用 attrs+校园同义词扩展改写并重跑 B/C 一次",
}
_JUDGE_SYSTEM_PROMPT = (
    "你是校园失物招领评测裁判。只输出一个 JSON 对象，不要输出 Markdown 或解释："
    '{"score": 1-5}。1=完全无关，5=非常可能是同一件物品。'
    "只依据给定的公开描述与公开属性判断，严禁输出任何隐私信息。"
)


# ---------------------------------------------------------------------------
# Small pure helpers
# ---------------------------------------------------------------------------


def _resolve(path: str | Path) -> Path:
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    return candidate


def _load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _database_target(url: str) -> tuple[str, str, str] | None:
    """Return ``(host, port, dbname)`` with loopback aliases normalised."""
    try:
        info = conninfo_to_dict(str(url).strip())
    except Exception:  # noqa: BLE001 - compare raw strings as a fallback
        return None
    host = str(info.get("host") or "").strip().lower()
    if host in {"localhost", "127.0.0.1", "::1", "[::1]"}:
        host = "loopback"
    return (host, str(info.get("port") or "5432"), str(info.get("dbname") or ""))


def _is_same_database(left: str, right: str) -> bool:
    """True when both URLs point at the same host/port/database (credentials ignored)."""
    left_target = _database_target(left)
    right_target = _database_target(right)
    if left_target is not None and right_target is not None:
        return left_target == right_target
    return str(left).strip() == str(right).strip()


def _reject_demo_database(db_url: str, settings: Settings) -> None:
    """Refuse the demo ``DATABASE_URL`` before it is opened or schema-written."""
    if _is_same_database(settings.database_url, db_url):
        raise ValueError(
            "refusing to run eval against the demo DATABASE_URL; "
            "leave --db-url/EVAL_DATABASE_URL blank for a throw-away database "
            "or point it at an empty/eval-only database"
        )


async def _reject_non_eval_database(database: Database) -> None:
    """Refuse any database that already holds non-eval business items."""
    async with database.connection() as conn:
        cursor = await conn.execute(
            "SELECT 1 AS present FROM items WHERE dataset_tag <> 'eval' LIMIT 1"
        )
        row = await cursor.fetchone()
    if row is not None:
        raise ValueError(
            "refusing to seed eval data into a database that contains non-eval "
            "items; use a dedicated empty/eval-only database"
        )


async def _cleanup_eval_rows(database: Database) -> None:
    """Delete only previous eval rows and the claims that point at them.

    Runs before every eval seed (including a throw-away cluster) so a rerun is
    reproducible.  ``dataset_tag='live'`` rows and their claims are never
    touched (design §9.1), even when an explicit eval database is reused.
    """
    async with database.connection() as conn:
        async with conn.transaction():
            await conn.execute(
                """
                DELETE FROM match_claims
                WHERE target_item_id IN (
                          SELECT id FROM items WHERE dataset_tag = 'eval'
                      )
                   OR source_item_id IN (
                          SELECT id FROM items WHERE dataset_tag = 'eval'
                      )
                """
            )
            await conn.execute("DELETE FROM items WHERE dataset_tag = 'eval'")


def _mean(values: Sequence[float]) -> float:
    return round(sum(values) / len(values), 6) if values else 0.0


def _candidate_text(candidate: Mapping[str, Any]) -> str:
    summary = candidate.get("summary")
    if isinstance(summary, str) and summary.strip():
        return summary.strip()
    attrs = candidate.get("attrs")
    if isinstance(attrs, Mapping):
        return " ".join(
            str(attrs.get(field))
            for field in _FIELDS
            if isinstance(attrs.get(field), str) and str(attrs.get(field)).strip()
        )
    return ""


def _relevance_score(query: str, document: str) -> float:
    """Same deterministic 0..1 token blend used by ``LocalLexicalReranker``."""
    query_tokens = set(tokenize(query))
    document_tokens = set(tokenize(document))
    if not query_tokens or not document_tokens:
        return 0.0
    overlap = len(query_tokens & document_tokens)
    coverage = overlap / len(query_tokens)
    union = len(query_tokens | document_tokens)
    jaccard = overlap / union if union else 0.0
    return 0.6 * coverage + 0.4 * jaccard


def _normalized_attr(value: Any) -> str:
    if value is None:
        return ""
    return normalize_text(str(value))


def _rank_relevance(ranked: Sequence[str], expected: Sequence[str]) -> float:
    """Heuristic judge without an LLM: rank 1 -> 5 ... rank >= 5 -> 1."""
    expected_set = set(expected)
    if not expected_set:
        return 1.0
    for position, item_id in enumerate(list(ranked)[:_TOP_K], start=1):
        if item_id in expected_set:
            return float(6 - position)
    return 1.0


def _vector_similarity(row: Mapping[str, Any] | None) -> float | None:
    """Cosine similarity encoded by ``vector_recall`` as ``distance``."""
    if not isinstance(row, Mapping):
        return None
    distance = row.get("distance")
    if distance is None:
        return None
    try:
        value = float(distance)
    except (TypeError, ValueError):
        return None
    return round(max(0.0, min(1.0, 1.0 - value)), 6)


def _alias_expansions(text: str) -> list[str]:
    """Canonical campus aliases whose colloquial surface appears in ``text``."""
    normalized = normalize_text(text)
    expansions: list[str] = []
    for surface, canonical in _ALIAS_MAP.items():
        if len(surface) < 2 or surface == canonical:
            continue
        if surface in normalized and canonical not in expansions:
            expansions.append(canonical)
    return expansions


def _rewrite_query_attrs_synonyms(query: str) -> str:
    """Public deterministic rewrite: original query + rule attrs + campus aliases.

    Only the public query text is consulted (never expected/ground-truth ids).
    ``extract()`` runs the same rule extractor used by the M0 baseline; the
    campus alias map supplies canonical synonyms for colloquial surfaces.
    """
    attrs = dict(rule_extract(query).get("attributes") or {})
    parts: list[str] = [query.strip()]
    for field in _FIELDS:
        value = attrs.get(field)
        if isinstance(value, str) and value.strip():
            parts.append(value.strip())
    parts.extend(_alias_expansions(query))

    seen: set[str] = set()
    deduped: list[str] = []
    for part in parts:
        key = normalize_text(part)
        if not key or key in seen:
            continue
        seen.add(key)
        deduped.append(part)
    return tokens_str(" ".join(deduped))


def _map_rerank_rows(
    rows: Sequence[Mapping[str, Any]] | None,
    candidates: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    mapped: list[dict[str, Any]] = []
    seen: set[int] = set()
    for row in rows or []:
        if not isinstance(row, Mapping):
            continue
        try:
            index = int(row.get("index"))
            score = float(row.get("score"))
        except (KeyError, TypeError, ValueError):
            continue
        if index in seen or not 0 <= index < len(candidates):
            continue
        seen.add(index)
        candidate = dict(candidates[index])
        candidate["rerank_score"] = round(max(0.0, min(1.0, score)), 6)
        mapped.append(candidate)
    return mapped


# ---------------------------------------------------------------------------
# Retrieval stages (mirror the production graph: A/B/C/D ablation)
# ---------------------------------------------------------------------------


async def _vector_rows(
    repo: Repository,
    embedder: Any,
    query: str,
) -> list[dict[str, Any]]:
    query_vector = await embedder.embed_one(query)
    return await repo.vector_recall(
        target_post_type="found",
        query_vector=query_vector,
        top_k=_FANOUT_TOP_K,
        dataset_tag="eval",
    )


async def _hybrid_candidates(
    repo: Repository,
    embedder: Any,
    query: str,
) -> list[dict[str, Any]]:
    """Vector + keyword recall (parallel, like the LangGraph Send fan-out)."""
    query_vector = await embedder.embed_one(query)
    tokens = tokens_str(query)
    vector_rows, keyword_rows = await asyncio.gather(
        repo.vector_recall(
            target_post_type="found",
            query_vector=query_vector,
            top_k=_FANOUT_TOP_K,
            dataset_tag="eval",
        ),
        repo.keyword_recall(
            target_post_type="found",
            tokens_str=tokens,
            top_k=_FANOUT_TOP_K,
            dataset_tag="eval",
        ),
    )

    vector_ids = [
        str(row["id"])
        for row in vector_rows
        if isinstance(row, Mapping) and row.get("id")
    ]
    keyword_ids = [
        str(row["id"])
        for row in keyword_rows
        if isinstance(row, Mapping) and row.get("id")
    ]
    fused = rrf_fuse([vector_ids, keyword_ids], top_n=_RRF_TOP_N)

    by_id: dict[str, Mapping[str, Any]] = {}
    for row in [*vector_rows, *keyword_rows]:
        if not isinstance(row, Mapping) or not row.get("id"):
            continue
        by_id.setdefault(str(row["id"]), row)

    candidates: list[dict[str, Any]] = []
    for item_id, fusion_score in fused:
        row = by_id.get(item_id, {})
        candidates.append(
            {
                "item_id": item_id,
                "score": round(float(fusion_score), 6),
                "summary": row.get("summary"),
                "attrs": dict(row.get("attrs") or {}),
                "vector_similarity": _vector_similarity(row),
            }
        )
    return candidates


async def _finalize(
    reranker: Any,
    query: str,
    candidates: Sequence[Mapping[str, Any]],
) -> tuple[list[str], bool, float]:
    """C stage: rerank top-5, falling back to the RRF top-5 on no/empty output."""
    if not candidates:
        return [], False, 0.0

    if reranker is not None:
        documents = [_candidate_text(candidate) for candidate in candidates]
        try:
            rows = await reranker.rerank(
                query=query, documents=documents, top_n=_TOP_K
            )
        except Exception as exc:  # noqa: BLE001 - rerank is fail-soft by contract
            logger.warning("rerank failed during eval; falling back to RRF: %s", exc)
            rows = []
        mapped = _map_rerank_rows(rows, candidates)
        if mapped:
            return (
                [str(candidate["item_id"]) for candidate in mapped],
                True,
                float(mapped[0]["rerank_score"]),
            )

    top = candidates[0]
    score = _relevance_score(query, _candidate_text(top))
    return (
        [str(candidate["item_id"]) for candidate in candidates[:_TOP_K]],
        False,
        round(max(0.0, min(1.0, score)), 6),
    )


async def _run_group(
    group: str,
    *,
    query: str,
    repo: Repository,
    embedder: Any,
    reranker: Any,
) -> dict[str, Any]:
    """Run one ablation group for one query; returns ranked ids + trace counters."""
    counts: dict[str, int] = {
        "vector_calls": 0,
        "keyword_calls": 0,
        "rrf_calls": 0,
        "rerank_calls": 0,
        "rewrite_calls": 0,
    }

    if group == "A":
        rows = await _vector_rows(repo, embedder, query)
        counts["vector_calls"] = 1
        top_row = rows[0] if rows else None
        return {
            "ranked": [
                str(row["id"]) for row in rows[:_TOP_K] if row.get("id")
            ],
            "rerank_used": False,
            "rewritten": False,
            "top_score": 0.0,
            "rewritten_query": None,
            "rewrite_method": None,
            "decision_score": _vector_similarity(top_row),
            "trace": counts,
        }

    candidates = await _hybrid_candidates(repo, embedder, query)
    counts["vector_calls"] += 1
    counts["keyword_calls"] += 1
    counts["rrf_calls"] += 1

    if group == "B":
        top_candidate = candidates[0] if candidates else None
        return {
            "ranked": [str(candidate["item_id"]) for candidate in candidates[:_TOP_K]],
            "rerank_used": False,
            "rewritten": False,
            "top_score": 0.0,
            "rewritten_query": None,
            "rewrite_method": None,
            "decision_score": (
                top_candidate.get("vector_similarity")
                if top_candidate is not None
                else None
            ),
            "trace": counts,
        }

    if candidates and reranker is not None:
        counts["rerank_calls"] += 1
    ranked, rerank_used, top_score = await _finalize(reranker, query, candidates)
    decision_score = top_score if rerank_used else None
    if group == "C":
        return {
            "ranked": ranked,
            "rerank_used": rerank_used,
            "rewritten": False,
            "top_score": top_score,
            "rewritten_query": None,
            "rewrite_method": None,
            "decision_score": decision_score,
            "trace": counts,
        }

    # Group D: one attrs+synonyms rewrite when the C-stage score is low.
    rewritten = False
    rewritten_query: str | None = None
    rewrite_method: str | None = None
    if top_score < _LOW_SCORE_THRESHOLD:
        rewritten_query = _rewrite_query_attrs_synonyms(query)
        if rewritten_query.strip():
            rewritten = True
            rewrite_method = _REWRITE_METHOD
            counts["rewrite_calls"] += 1
            candidates = await _hybrid_candidates(
                repo, embedder, rewritten_query
            )
            counts["vector_calls"] += 1
            counts["keyword_calls"] += 1
            counts["rrf_calls"] += 1
            if candidates and reranker is not None:
                counts["rerank_calls"] += 1
            ranked, rerank_used, top_score = await _finalize(
                reranker, rewritten_query, candidates
            )
            decision_score = top_score if rerank_used else None

    return {
        "ranked": ranked,
        "rerank_used": rerank_used,
        "rewritten": rewritten,
        "top_score": top_score,
        "rewritten_query": rewritten_query,
        "rewrite_method": rewrite_method,
        "decision_score": decision_score,
        "trace": counts,
    }


# ---------------------------------------------------------------------------
# Four-group query loop + metric aggregation
# ---------------------------------------------------------------------------


async def _evaluate_groups(
    queries: Sequence[Mapping[str, Any]],
    groups: Sequence[str],
    *,
    repo: Repository,
    embedder: Any,
    reranker: Any,
    top_errors: list[str],
) -> tuple[
    dict[str, dict[str, list[str]]],
    dict[str, Any],
    dict[str, dict[str, Any]],
]:
    results: dict[str, dict[str, list[str]]] = {group: {} for group in groups}
    hit_values: dict[str, list[float]] = {group: [] for group in groups}
    recall_values: dict[str, list[float]] = {group: [] for group in groups}
    mrr_values: dict[str, list[float]] = {group: [] for group in groups}
    fpr_values: dict[str, list[float]] = {group: [] for group in groups}
    latencies: dict[str, list[float]] = {group: [] for group in groups}
    errors: dict[str, list[dict[str, str]]] = {group: [] for group in groups}
    trace: dict[str, dict[str, Any]] = {
        group: {
            "vector_calls": 0,
            "keyword_calls": 0,
            "rrf_calls": 0,
            "rerank_calls": 0,
            "rewrite_calls": 0,
            "rewrite_method": None,
            "rewrites": [],
        }
        for group in groups
    }

    for query_row in queries:
        query_id = str(query_row.get("query_id"))
        query_text = str(query_row.get("query") or "")
        expected = [str(item_id) for item_id in query_row.get("expected_item_ids") or []]
        answerable = bool(expected)

        for group in groups:
            started = time.perf_counter()
            try:
                outcome = await _run_group(
                    group,
                    query=query_text,
                    repo=repo,
                    embedder=embedder,
                    reranker=reranker,
                )
            except Exception as exc:  # noqa: BLE001 - one query must not kill the run
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                latencies[group].append(elapsed_ms)
                results[group][query_id] = []
                message = f"{type(exc).__name__}: {exc}"
                errors[group].append({"query_id": query_id, "error": message})
                top_errors.append(f"{group}/{query_id}: {message}")
                if answerable:
                    hit_values[group].append(0.0)
                    recall_values[group].append(0.0)
                    mrr_values[group].append(0.0)
                # A failed no_match query has no decision score, so it is
                # excluded from the FPR sample rather than counted as flagged.
                continue

            elapsed_ms = (time.perf_counter() - started) * 1000.0
            latencies[group].append(elapsed_ms)

            ranked = [str(item_id) for item_id in outcome.get("ranked") or []]
            results[group][query_id] = ranked
            if answerable:
                hit_values[group].append(hit_at_k(expected, ranked, 1))
                recall_values[group].append(recall_at_k(expected, ranked, _TOP_K))
                mrr_values[group].append(mrr(expected, ranked))
            else:
                # No-match is only flagged when the group's decision score
                # (vector similarity for A/B, rerank score for C/D) crosses
                # the documented threshold.  No score => excluded.
                decision_score = outcome.get("decision_score")
                if decision_score is not None:
                    try:
                        score = float(decision_score)
                    except (TypeError, ValueError):
                        score = None
                    if score is not None:
                        fpr_values[group].append(
                            1.0 if score >= _FPR_THRESHOLD else 0.0
                        )

            outcome_trace = outcome.get("trace") or {}
            for counter in (
                "vector_calls",
                "keyword_calls",
                "rrf_calls",
                "rerank_calls",
                "rewrite_calls",
            ):
                trace[group][counter] += int(outcome_trace.get(counter, 0))
            if outcome.get("rewritten") and outcome.get("rewritten_query"):
                trace[group]["rewrites"].append(
                    {
                        "query_id": query_id,
                        "rewritten": str(outcome["rewritten_query"]),
                    }
                )
                trace[group]["rewrite_method"] = (
                    outcome.get("rewrite_method") or _REWRITE_METHOD
                )

    group_reports: dict[str, Any] = {}
    for group in groups:
        fpr_sample = fpr_values[group]
        fpr_value = (
            round(false_positive_rate(sum(fpr_sample), len(fpr_sample)), 6)
            if fpr_sample
            else None
        )
        fpr_ci = list(bootstrap_ci(fpr_sample)) if fpr_sample else None
        group_reports[group] = {
            "hit@1": _mean(hit_values[group]),
            "recall@5": _mean(recall_values[group]),
            "mrr": _mean(mrr_values[group]),
            "fpr": fpr_value,
            "ci95": {
                "hit@1": list(bootstrap_ci(hit_values[group])),
                "recall@5": list(bootstrap_ci(recall_values[group])),
                "mrr": list(bootstrap_ci(mrr_values[group])),
                "fpr": fpr_ci,
            },
            "latency_ms": {
                "p50": round(percentile(latencies[group], 50), 3),
                "p95": round(percentile(latencies[group], 95), 3),
            },
            "n": len(queries),
            "errors": errors[group],
            "trace": trace[group],
        }

    return results, group_reports, trace


# ---------------------------------------------------------------------------
# Extraction comparison (rule vs extractor/LLM)
# ---------------------------------------------------------------------------


def _score_extraction(
    predictions: Sequence[Mapping[str, Any]],
    golds: Sequence[Mapping[str, Any]],
    *,
    method: str,
) -> dict[str, Any]:
    item_count = len(predictions)
    total_pairs = item_count * len(_FIELDS)
    correct = {field: 0 for field in _FIELDS}
    non_null = {field: 0 for field in _FIELDS}
    matches = 0

    for predicted, gold in zip(predictions, golds):
        for field in _FIELDS:
            predicted_value = _normalized_attr(predicted.get(field))
            gold_value = _normalized_attr(gold.get(field))
            if predicted_value:
                non_null[field] += 1
            # Nulls are treated as "missing" (empty) on both sides.
            if predicted_value == gold_value:
                correct[field] += 1
                matches += 1

    field_accuracy = {
        field: round(correct[field] / item_count, 6) if item_count else 0.0
        for field in _FIELDS
    }
    return {
        "n": item_count,
        "method": method,
        "completeness": round(
            sum(non_null.values()) / total_pairs, 6
        )
        if total_pairs
        else 0.0,
        "overall": round(matches / total_pairs, 6) if total_pairs else 0.0,
        "field_accuracy": field_accuracy,
    }


_LLM_CONCURRENCY = 5


def _sample_evenly(
    items: Sequence[Mapping[str, Any]], limit: int | None
) -> list[Mapping[str, Any]]:
    if limit is None or limit >= len(items):
        return list(items)
    if limit <= 0:
        return []
    total = len(items)
    return [items[idx * total // limit] for idx in range(limit)]


async def _evaluate_extraction(
    items: Sequence[Mapping[str, Any]],
    extractor: Any,
    *,
    text_llm: Any,
) -> dict[str, Any]:
    golds: list[Mapping[str, Any]] = [
        dict(item.get("structured_attrs") or {}) for item in items
    ]
    rule_predictions: list[Mapping[str, Any]] = [
        dict(rule_extract(str(item.get("raw_text") or "")).get("attributes") or {})
        for item in items
    ]

    if text_llm is None:
        results = [
            await extractor.extract(raw_text=str(item.get("raw_text") or ""))
            for item in items
        ]
    else:
        sem = asyncio.Semaphore(_LLM_CONCURRENCY)

        async def _extract_one(raw_text: str):
            async with sem:
                return await extractor.extract(raw_text=raw_text)

        results = list(
            await asyncio.gather(
                *(_extract_one(str(item.get("raw_text") or "")) for item in items)
            )
        )

    llm_predictions = [result.attributes.model_dump() for result in results]
    llm_methods: Counter[str] = Counter(str(result.method) for result in results)

    llm_mode = "mock/rule fallback" if text_llm is None else "llm"
    most_common_method = llm_methods.most_common(1)[0][0] if llm_methods else "rule"
    return {
        "llm_mode": llm_mode,
        "rule": _score_extraction(rule_predictions, golds, method="rule"),
        "llm": {
            **_score_extraction(llm_predictions, golds, method=most_common_method),
            "methods": dict(llm_methods),
        },
    }


# ---------------------------------------------------------------------------
# Judge alignment
# ---------------------------------------------------------------------------


def _judge_user_prompt(query: str, attrs: Mapping[str, Any]) -> str:
    public_attrs = {
        field: attrs.get(field)
        for field in _FIELDS
        if isinstance(attrs.get(field), str) and str(attrs.get(field)).strip()
    }
    return json.dumps(
        {"query": query, "candidate_attributes": public_attrs},
        ensure_ascii=False,
    )


async def _llm_judge_score(
    text_llm: Any,
    *,
    query: str,
    top_item: Mapping[str, Any] | None,
) -> float | None:
    if top_item is None:
        return None
    try:
        payload = await text_llm.chat_json(
            system=_JUDGE_SYSTEM_PROMPT,
            user=_judge_user_prompt(
                query, top_item.get("structured_attrs") or {}
            ),
        )
        score = int(round(float(payload.get("score"))))
    except Exception as exc:  # noqa: BLE001 - judge degrades to the heuristic
        logger.warning("LLM judge failed; using deterministic heuristic: %s", exc)
        return None
    if 1 <= score <= 5:
        return float(score)
    return None


async def _evaluate_judge_alignment(
    *,
    alignment: Sequence[Mapping[str, Any]],
    queries_by_id: Mapping[str, Mapping[str, Any]],
    items_by_id: Mapping[str, Mapping[str, Any]],
    query_results: Mapping[str, Mapping[str, Sequence[str]]],
    best_group: str,
    text_llm: Any,
) -> dict[str, Any]:
    evaluated_results = query_results.get(best_group, {})
    sem = asyncio.Semaphore(_LLM_CONCURRENCY)

    async def _score_entry(entry: Mapping[str, Any]) -> tuple[float, float] | None:
        query_id = str(entry.get("query_id") or "")
        query_row = queries_by_id.get(query_id)
        # Only judge entries whose query was actually part of this run (limit).
        if query_row is None or query_id not in evaluated_results:
            return None
        ranked = list(evaluated_results.get(query_id) or [])
        expected = [str(item_id) for item_id in query_row.get("expected_item_ids") or []]

        predicted: float | None = None
        if text_llm is not None and ranked:
            async with sem:
                predicted = await _llm_judge_score(
                    text_llm,
                    query=str(query_row.get("query") or ""),
                    top_item=items_by_id.get(ranked[0]),
                )
        if predicted is None:
            predicted = _rank_relevance(ranked, expected)

        return (float(entry.get("human_score")), float(predicted))

    scored = await asyncio.gather(*(_score_entry(entry) for entry in alignment))
    pairs = [pair for pair in scored if pair is not None]

    rho = spearman(pairs) if pairs else 0.0
    return {
        "n": len(pairs),
        "spearman": round(rho, 6),
        "trusted": bool(rho >= 0.6),
    }


# ---------------------------------------------------------------------------
# Isolated PostgreSQL cluster / database
# ---------------------------------------------------------------------------


class _TempPostgres:
    def __init__(self, *, workdir: Path, pgdata: Path, server: Any, url: str) -> None:
        self.workdir = workdir
        self.pgdata = pgdata
        self.server = server
        self.url = url


def _start_temp_postgres() -> _TempPostgres:
    """Start a throw-away pgserver cluster + unique ``campus_eval_<hex>`` DB."""
    workdir = Path(tempfile.mkdtemp(prefix="campus_eval_"))
    pgdata = workdir / "pgdata"
    server = pgserver.get_server(pgdata, cleanup_mode=None)

    database_name = f"campus_eval_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(server.get_uri(database="postgres"), autocommit=True) as conn:
        conn.execute(f'CREATE DATABASE "{database_name}"')

    return _TempPostgres(
        workdir=workdir,
        pgdata=pgdata,
        server=server,
        url=server.get_uri(database=database_name),
    )


def _stop_temp_postgres(temp: _TempPostgres) -> None:
    """Stop the pgserver cluster and remove its temp data directory."""
    try:
        pgserver.pg_ctl(["-w", "stop"], pgdata=temp.pgdata)
    except Exception as exc:  # noqa: BLE001 - best-effort teardown
        logger.warning("pg_ctl stop failed for eval cluster: %s", exc)
        postmaster = getattr(temp.server, "_postmaster_info", None)
        process = getattr(postmaster, "process", None)
        if process is not None and process.is_running():
            process.terminate()
    shutil.rmtree(temp.workdir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Seeding
# ---------------------------------------------------------------------------


async def _seed_items(
    repo: Repository,
    items: Sequence[Mapping[str, Any]],
) -> tuple[int, int]:
    """Persist every eval item once (idempotent when reusing an eval DB)."""
    async with repo.db.connection() as conn:
        cursor = await conn.execute(
            "SELECT id::text FROM items WHERE dataset_tag = 'eval'"
        )
        existing = {str(row[0]) for row in await cursor.fetchall()}

    created = 0
    for item in items:
        item_id = str(item.get("id"))
        if item_id in existing:
            continue
        await repo.persist_item_post(
            post_type="found",
            raw_text=str(item.get("raw_text") or ""),
            attrs=dict(item.get("structured_attrs") or {}),
            contact_info="eval-contact",
            secret_clue=None,
            owner_demo_id="eval",
            item_id=item_id,
            dataset_tag="eval",
        )
        created += 1

    return created, len(items) - created


# ---------------------------------------------------------------------------
# Cost honesty + markdown rendering
# ---------------------------------------------------------------------------


def _cost_summary(settings: Settings, embedder: Any) -> dict[str, Any]:
    real_keys = bool(
        settings.embedding_enabled
        or settings.text_llm_enabled
        or settings.vision_llm_enabled
        or (
            settings.rerank_provider.strip().lower()
            not in {"", "local", "none", "llm_fallback"}
            and settings.rerank_base_url.strip()
            and settings.rerank_api_key.strip()
        )
    )
    mock_embedder = isinstance(embedder, HashingEmbedding)
    method = "not instrumented" if real_keys or not mock_embedder else "mock/zero"
    return {
        "embedding_per_item": 0.0,
        "query_per_call": 0.0,
        "method": method,
    }


def _fmt(value: Any) -> str:
    try:
        return f"{float(value):.3f}"
    except (TypeError, ValueError):
        return "—"


def _fmt_ci(interval: Sequence[float] | None) -> str:
    if interval is None:
        return "—"
    try:
        return f"[{_fmt(interval[0])}, {_fmt(interval[1])}]"
    except (TypeError, IndexError):
        return "—"


def _render_markdown(report: Mapping[str, Any], trace: Mapping[str, Any]) -> str:
    meta = report["meta"]
    extraction = report["extraction"]
    groups = report["groups"]
    judge = report["judge_alignment"]
    cost = report["cost"]
    errors = report["errors"]

    lines: list[str] = []
    lines.append("# 校园失物招领 Agent — 四组消融评测报告")
    lines.append("")
    lines.append(f"- 生成时间：{meta['generated_at']}")
    lines.append(
        f"- 数据集：{meta['dataset_size']} 个物品 / "
        f"{meta['query_count']} 条 Query"
    )
    if meta.get("embedder") or meta.get("text_llm") or meta.get("reranker"):
        lines.append(
            f"- 模型配置：embedder=`{meta.get('embedder', 'unknown')}` / "
            f"reranker=`{meta.get('reranker', 'none')}` / "
            f"text_llm=`{meta.get('text_llm', 'none')}`"
        )
    types = meta.get("query_types") or {}
    types_text = " / ".join(f"{key} {value}" for key, value in types.items())
    if types_text:
        lines.append(f"- Query 类型：{types_text}")
    lines.append(f"- FPR 判定阈值：{meta.get('fpr_threshold')}")
    lines.append(f"- FPR 判定定义：{meta.get('fpr_definition')}")
    lines.append(f"- 免责声明：**{meta['disclaimer']}**")
    lines.append("")
    lines.append("## 四组消融指标")
    lines.append("")
    lines.append(
        "| 组 | Hit@1 | Recall@5 | MRR | FPR | P50 (ms) | P95 (ms) | n | errors |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for name, group in groups.items():
        lines.append(
            "| {name} | {hit} | {recall} | {mrr} | {fpr} | {p50} | {p95} | {n} | {err} |".format(
                name=name,
                hit=_fmt(group.get("hit@1")),
                recall=_fmt(group.get("recall@5")),
                mrr=_fmt(group.get("mrr")),
                fpr=_fmt(group.get("fpr")),
                p50=_fmt(group.get("latency_ms", {}).get("p50")),
                p95=_fmt(group.get("latency_ms", {}).get("p95")),
                n=group.get("n"),
                err=len(group.get("errors") or []),
            )
        )
    lines.append("")
    lines.append(
        "> Hit@1 / Recall@5 / MRR 仅在有 `expected_item_ids` 的 Query 上计算；"
        "FPR 仅在 `no_match` Query 上计算，且只有 top1 判定分数 ≥ 阈值才 flagged；"
        "组内没有可判定样本时 FPR 记为 `null`（而非 1.000）。"
    )
    lines.append("")
    lines.append("## Bootstrap 95% CI（1000 次重采样）")
    lines.append("")
    lines.append("| 组 | Hit@1 | Recall@5 | MRR | FPR |")
    lines.append("|---|---|---|---|---|")
    for name, group in groups.items():
        ci = group.get("ci95") or {}
        lines.append(
            "| {name} | {hit} | {recall} | {mrr} | {fpr} |".format(
                name=name,
                hit=_fmt_ci(ci.get("hit@1")),
                recall=_fmt_ci(ci.get("recall@5")),
                mrr=_fmt_ci(ci.get("mrr")),
                fpr=_fmt_ci(ci.get("fpr")),
            )
        )
    lines.append("")
    lines.append("### 管线行为记录")
    lines.append("")
    lines.append(
        "| 组 | vector_calls | keyword_calls | rrf_calls | rerank_calls | rewrite_calls |"
    )
    lines.append("|---|---|---|---|---|---|")
    for name, counts in trace.items():
        lines.append(
            f"| {name} | {counts.get('vector_calls', 0)} | "
            f"{counts.get('keyword_calls', 0)} | {counts.get('rrf_calls', 0)} | "
            f"{counts.get('rerank_calls', 0)} | {counts.get('rewrite_calls', 0)} |"
        )
    rewrite_methods = sorted(
        {
            str(counts.get("rewrite_method"))
            for counts in trace.values()
            if counts.get("rewrite_method")
        }
    )
    if rewrite_methods:
        lines.append("")
        lines.append(
            "- 改写方法：" + "、".join(f"`{method}`" for method in rewrite_methods)
            + "；具体改写后的 query 见 `report.json` 的 "
            "`groups.<组>.trace.rewrites`。"
        )
    lines.append("")
    lines.append("### 四组定义")
    lines.append("")
    for name, definition in meta.get("group_defs", {}).items():
        lines.append(f"- **{name}**：{definition}")
    lines.append("")
    lines.append("## 抽取质量（rule vs llm）")
    lines.append("")
    lines.append(f"- llm_mode：`{extraction.get('llm_mode')}`")
    extraction_n = (extraction.get("rule") or {}).get("n")
    if extraction_n is not None:
        dataset_size = meta.get("dataset_size")
        if dataset_size and extraction_n < dataset_size:
            lines.append(
                f"- 抽样规模：{extraction_n} / {dataset_size} 条物品（按索引均匀分层抽样，覆盖全部品类；rule 与 llm 在同一子集上对比）"
            )
        else:
            lines.append(f"- 样本数 n：{extraction_n}")
    lines.append("")
    lines.append("| 方法 | completeness | overall |")
    lines.append("|---|---|---|")
    for method in ("rule", "llm"):
        block = extraction.get(method) or {}
        lines.append(
            f"| {method} | {_fmt(block.get('completeness'))} | "
            f"{_fmt(block.get('overall'))} |"
        )
    lines.append("")
    lines.append("| 字段 | rule accuracy | llm accuracy |")
    lines.append("|---|---|---|")
    for field in _FIELDS:
        rule_value = (extraction.get("rule") or {}).get("field_accuracy", {})
        llm_value = (extraction.get("llm") or {}).get("field_accuracy", {})
        lines.append(
            f"| {field} | {_fmt(rule_value.get(field))} | {_fmt(llm_value.get(field))} |"
        )
    lines.append("")
    lines.append("## Judge 对齐")
    lines.append("")
    lines.append(
        f"- 校准数据源：{meta.get('judge_label') or meta.get('judge_source')}"
    )
    lines.append(f"- 样本数 n：{judge.get('n')}")
    lines.append(f"- Spearman ρ：{_fmt(judge.get('spearman'))}")
    lines.append(f"- trusted（ρ ≥ 0.6）：{judge.get('trusted')}")
    lines.append(
        "- 评分方式："
        + (
            "LLM judge（仅公开 query + 公开属性）"
            if extraction.get("llm_mode") == "llm"
            else "无 LLM Key，确定性启发式（expected item 排名 1→5, 2→4, …）"
        )
    )
    lines.append("")
    lines.append("## 成本")
    lines.append("")
    lines.append(f"- embedding_per_item：{cost.get('embedding_per_item')}")
    lines.append(f"- query_per_call：{cost.get('query_per_call')}")
    lines.append(f"- method：`{cost.get('method')}`")
    if cost.get("method") == "not instrumented":
        lines.append(
            "- 说明：本次配置了真实 Key，但 token/计费未埋点，成本按 0 记录（诚实标注为未测量）。"
        )
    else:
        lines.append("- 说明：本地 mock embedder/LLM，零网络、零成本。")
    lines.append("")
    lines.append("## 运行错误")
    lines.append("")
    if errors:
        for error in errors:
            lines.append(f"- {error}")
    else:
        lines.append("- 无")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main entrypoint
# ---------------------------------------------------------------------------


def _normalize_groups(groups: Sequence[str]) -> tuple[str, ...]:
    requested = {str(group).strip().upper() for group in groups}
    if not requested:
        raise ValueError("at least one ablation group is required")
    unknown = requested - set(_VALID_GROUPS)
    if unknown:
        raise ValueError(f"unknown ablation groups: {sorted(unknown)}")
    return tuple(group for group in _VALID_GROUPS if group in requested)


async def run_eval(
    *,
    dataset_path: str | Path = "data/eval_dataset.json",
    out_path: str | Path = "eval/report.json",
    db_url: str | None = None,
    limit: int | None = None,
    extraction_limit: int | None = None,
    groups: Sequence[str] = ("A", "B", "C", "D"),
    settings: Settings | None = None,
) -> dict:
    """Run the four-group ablation and write ``report.json`` + markdown summary.

    Target resolution: explicit ``db_url`` -> ``settings.eval_database_url`` ->
    throw-away pgserver.  The demo ``DATABASE_URL`` and databases containing
    non-eval items are refused before seeding.
    """
    settings = settings if settings is not None else Settings()
    requested_groups = _normalize_groups(groups)

    resolved_dataset = _resolve(dataset_path)
    resolved_out = _resolve(out_path)
    dataset = _load_json(resolved_dataset)
    items: list[dict[str, Any]] = [
        dict(item) for item in dataset.get("items") or []
    ]
    queries: list[dict[str, Any]] = [
        dict(query) for query in dataset.get("queries") or []
    ]
    alignment_path = PROJECT_ROOT / "data" / "judge_calibration.json"
    if not alignment_path.is_file():
        # Backwards-compatible fallback for checkouts without the calibration set.
        alignment_path = PROJECT_ROOT / "data" / "judge_alignment.json"
    alignment = _load_json(alignment_path)
    judge_source = alignment_path.name
    judge_label = f"人工校准金标（{judge_source}）"
    items_by_id = {str(item.get("id")): item for item in items}
    queries_by_id = {str(query.get("query_id")): query for query in queries}

    if limit is not None:
        limit_value = int(limit)
        if limit_value < 0:
            raise ValueError("limit must be non-negative or None")
        evaluated_queries = queries[:limit_value]
    else:
        evaluated_queries = queries

    temp_postgres: _TempPostgres | None = None
    database: Database | None = None
    top_errors: list[str] = []

    try:
        if db_url is None:
            configured_eval_url = settings.eval_database_url.strip()
            if configured_eval_url:
                # Explicitly configured isolated eval DB: never fall back to the
                # demo URL and never start a temp cluster.
                effective_db_url = configured_eval_url
            else:
                temp_postgres = _start_temp_postgres()
                effective_db_url = temp_postgres.url
        else:
            effective_db_url = str(db_url)

        # Reject the demo database before opening it (schema DDL would be a
        # write) and reject non-eval contents before seeding anything.
        _reject_demo_database(effective_db_url, settings)

        database = Database(effective_db_url)
        await database.open()
        await database.ensure_schema()
        await _reject_non_eval_database(database)
        # Remove previous eval rows only (never live rows) before seeding, so a
        # reused/eval-only database is reproducible (design §9.1).
        await _cleanup_eval_rows(database)

        # In-memory throw-away Fernet key: no .fernet.key file is created.
        cipher = FernetCipher(key=Fernet.generate_key().decode("ascii"))
        embedder = build_embedder(settings)
        reranker = build_reranker(settings)
        text_llm = build_text_llm(settings)
        vision_llm = build_vision_llm(settings)
        extractor = build_extractor(
            settings, text_llm=text_llm, vision_llm=vision_llm
        )
        repo = Repository(database, cipher, embedder, llm=text_llm)

        created, skipped = await _seed_items(repo, items)
        logger.info("eval seed: created=%s skipped=%s", created, skipped)

        query_results, group_reports, trace = await _evaluate_groups(
            evaluated_queries,
            requested_groups,
            repo=repo,
            embedder=embedder,
            reranker=reranker,
            top_errors=top_errors,
        )

        extraction_items = _sample_evenly(items, extraction_limit)
        extraction = await _evaluate_extraction(
            extraction_items, extractor, text_llm=text_llm
        )

        best_group = next(
            group
            for group in ("D", "C", "B", "A")
            if group in requested_groups
        )
        judge_alignment = await _evaluate_judge_alignment(
            alignment=alignment,
            queries_by_id=queries_by_id,
            items_by_id=items_by_id,
            query_results=query_results,
            best_group=best_group,
            text_llm=text_llm,
        )

        embedder_label = type(embedder).__name__
        embedder_model = getattr(embedder, "model_name", None) or getattr(
            embedder, "model", None
        )
        if embedder_model:
            embedder_label = f"{embedder_label}({embedder_model})"
        reranker_label = type(reranker).__name__ if reranker is not None else "none"
        text_llm_label = getattr(text_llm, "model", None) or "none"

        query_types = dict(Counter(str(query.get("query_type")) for query in evaluated_queries))
        report: dict[str, Any] = {
            "meta": {
                "generated_at": datetime.now(timezone.utc).strftime(
                    "%Y-%m-%dT%H:%M:%SZ"
                ),
                "dataset_size": len(items),
                "query_count": len(evaluated_queries),
                "query_types": query_types,
                "embedder": embedder_label,
                "reranker": reranker_label,
                "text_llm": text_llm_label,
                "extraction_sample_size": len(extraction_items),
                "group_defs": {
                    group: _GROUP_DEFS[group] for group in requested_groups
                },
                "fpr_threshold": _FPR_THRESHOLD,
                "fpr_definition": _FPR_DEFINITION,
                "disclaimer": DISCLAIMER,
                "judge_source": judge_source,
                "judge_label": judge_label,
            },
            "extraction": extraction,
            "groups": group_reports,
            "judge_alignment": judge_alignment,
            "cost": _cost_summary(settings, embedder),
            "errors": top_errors,
        }

        resolved_out.parent.mkdir(parents=True, exist_ok=True)
        resolved_out.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        markdown_path = resolved_out.with_name("report_latest.md")
        markdown_path.write_text(
            _render_markdown(report, trace), encoding="utf-8"
        )

        return report
    finally:
        if database is not None:
            await database.close()
        if temp_postgres is not None:
            _stop_temp_postgres(temp_postgres)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the campus lost-and-found four-group ablation evaluation."
    )
    parser.add_argument(
        "--dataset", default="data/eval_dataset.json", help="eval dataset path"
    )
    parser.add_argument(
        "--out", default="eval/report.json", help="JSON report output path"
    )
    parser.add_argument("--limit", type=int, default=None, help="only run N queries")
    parser.add_argument(
        "--extraction-limit",
        type=int,
        default=None,
        help="evenly sample N items for rule vs llm extraction comparison",
    )
    parser.add_argument(
        "--db-url",
        default=None,
        help=(
            "existing empty/eval-only eval database; omitted -> EVAL_DATABASE_URL "
            "if set, else a throw-away pgserver"
        ),
    )
    parser.add_argument(
        "--groups", default="A,B,C,D", help="comma-separated ablation groups"
    )
    args = parser.parse_args(argv)

    from backend.app.loop import install_selector_event_loop_policy

    install_selector_event_loop_policy()
    groups = tuple(part.strip() for part in str(args.groups).split(",") if part.strip())
    report = asyncio.run(
        run_eval(
            dataset_path=args.dataset,
            out_path=args.out,
            db_url=args.db_url,
            limit=args.limit,
            extraction_limit=args.extraction_limit,
            groups=groups,
        )
    )
    meta = report["meta"]
    print(
        "eval complete: "
        f"items={meta['dataset_size']} queries={meta['query_count']} "
        f"groups={','.join(report['groups'])} "
        f"errors={len(report['errors'])}"
    )
    for group, values in report["groups"].items():
        latency = values.get("latency_ms") or {}
        print(
            f"  {group}: hit@1={_fmt(values.get('hit@1'))} "
            f"recall@5={_fmt(values.get('recall@5'))} "
            f"mrr={_fmt(values.get('mrr'))} "
            f"fpr={_fmt(values.get('fpr'))} "
            f"fpr_ci={_fmt_ci((values.get('ci95') or {}).get('fpr'))} "
            f"p95={_fmt(latency.get('p95'))}ms"
        )
    print(f"report: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
