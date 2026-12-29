"""Data-plane repository: persistence, mixed recall, optimistic claims, verification.

Security boundaries implemented here (design §5.2, §6.1, §6.2, §7.2):

- ``contact_info`` is only ever stored as Fernet ciphertext inside
  ``items.contact_info_enc``; it is decrypted exclusively in
  :meth:`Repository.verify_and_unlock_claim` after a successful verification.
- ``secret_clue`` never leaves this module through public projections or recall
  rows.  Level-3 verification sends only the claimant's answer to the LLM and
  computes token coverage locally against the clue.
- Claim creation uses the documented optimistic-lock ``UPDATE ... WHERE
  status='open' AND post_type='found'``; verification locks claim + item with
  ``FOR UPDATE OF c, i`` before every state transition.
"""
from __future__ import annotations

import json
import logging
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from ..services.embeddings import EmbeddingProvider
from ..services.llm_client import LLMClient, LLMError
from ..services.tokenizer import (
    normalize_text,
    sanitize_fts_tokens,
    token_coverage,
    tokenize,
    tokens_str,
)
from .crypto import FernetCipher
from .database import Database

logger = logging.getLogger(__name__)

KEYWORD_COVERAGE_THRESHOLD = 0.60
LLM_COVERAGE_FLOOR = 0.30
_VECTOR_DIMENSION = 1024
_CAMPUS_DATA_PATH = Path(__file__).resolve().parents[3] / "data" / "campus.json"

# Chinese function words removed before real-token coverage (design §5.3):
# "蓝色保温杯里有一个贴纸" must not be diluted by 里/有/一个 down to 50%.
_BUILTIN_STOPWORDS: tuple[str, ...] = (
    "的", "了", "里", "有", "一个", "是", "在", "和", "与", "就", "都", "也",
    "很", "我", "你", "他", "她", "它", "这", "那", "上", "下", "中", "内",
    "外", "个", "只", "副", "张", "条", "把", "位", "吗", "呢", "啊", "吧",
)


def _load_stopword_tokens() -> frozenset[str]:
    """Build the normalized stopword token set from data + built-in fallback."""
    words: set[str] = set(_BUILTIN_STOPWORDS)
    try:
        data = json.loads(_CAMPUS_DATA_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        data = {}
    extras = data.get("stopwords") if isinstance(data, dict) else None
    if isinstance(extras, (list, tuple)):
        words.update(str(word).strip() for word in extras if str(word).strip())
    tokens: set[str] = set()
    for word in words:
        tokens.update(tokenize(word))
        cleaned = word.strip().lower()
        if cleaned:
            tokens.add(cleaned)
    return frozenset(tokens)


_STOPWORD_TOKENS = _load_stopword_tokens()


def _content_tokens(tokens: list[str]) -> list[str]:
    """Drop Chinese function words before coverage/required-token checks."""
    return [token for token in tokens if token and token.lower() not in _STOPWORD_TOKENS]


def _is_code_token(token: str) -> bool:
    """True for numeric / English-code tokens that must be echoed verbatim."""
    return any(ch.isdigit() or ("a" <= ch.lower() <= "z") for ch in token)


def _required_code_tokens(tokens: list[str]) -> list[str]:
    """Distinct numeric/English-code tokens hidden in the clue."""
    required: list[str] = []
    for token in tokens:
        if _is_code_token(token) and token not in required:
            required.append(token)
    return required

_LLM_SYSTEM_PROMPT = (
    "You normalize one short verification answer for a lost-and-found claim. "
    "Return only space-separated keywords, synonyms and normalized forms of that answer. "
    "Do not ask questions. Do not add facts that are not implied by the answer."
)

# Candidate questions per clue category.  They deliberately avoid the trigger
# words themselves (and common function words) so a generated question never
# echoes the hidden clue; build_verification_question verifies this and falls
# back to another template when a candidate collides with the clue.
_CATEGORY_QUESTIONS: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (
        ("图案", "贴纸", "花纹", "logo"),
        (
            "请描述一处不显眼的小记号，以及它的样式和位置。",
            "请描述一处不显眼小记号，并说明样式与位置。",
            "请补充该物件表面独特小标记。",
        ),
    ),
    (
        ("划痕", "磕碰", "磨损"),
        (
            "请说明一处不明显的使用痕迹，以及它的位置和形状。",
            "请说明一处不明显使用痕迹，并描述位置与形状。",
            "请补充该物件损伤区域相关信息。",
        ),
    ),
    (
        ("颜色", "标记", "印记", "涂鸦"),
        (
            "请说明一处不显眼的外观细节，以及它的位置。",
            "请说明一处不显眼外观细节，并指出位置。",
            "请补充该物件显著色彩相关信息。",
        ),
    ),
    (
        ("挂件", "装饰", "挂饰"),
        (
            "请描述一件后来添加的小配件，以及它的样式。",
            "请描述一件后来添加小配件，说明样式。",
            "请补充该物件附加饰物相关信息。",
        ),
    ),
)

_GENERIC_QUESTIONS: tuple[str, ...] = (
    "请描述一个只有失主知道的隐藏特征。",
    "请描述只有失主知道隐藏特征。",
    "请补充一项未公开信息。",
    "请说明仅本人掌握内容。",
    "请描述私下独特之处。",
)

_PUBLIC_COLUMNS = """
    id, owner_demo_id, post_type::text AS post_type, status::text AS status,
    raw_text, image_path, structured_attrs, verification_question,
    (secret_clue IS NOT NULL AND btrim(secret_clue) <> '') AS has_secret_clue,
    dataset_tag, created_at
"""

_LOCKED_CLAIM_SQL = """
SELECT c.id,
       c.verification_status::text AS claim_status,
       c.verification_method::text AS verification_method,
       c.retry_count,
       c.source_item_id,
       c.target_item_id,
       c.claim_answer,
       i.status::text AS item_status,
       i.secret_clue,
       i.contact_info_enc,
       i.verification_question
FROM match_claims c
JOIN items i ON i.id = c.target_item_id
WHERE c.id = %s
FOR UPDATE OF c, i
"""


class ClaimConflict(Exception):
    """The target item can no longer be claimed (already pending/resolved or not found)."""


class ClaimNotFound(Exception):
    """The target item does not exist."""


class DemoGuardError(Exception):
    """``manual_approve`` was requested while ``DEMO_MODE`` is disabled."""


@dataclass(frozen=True, slots=True)
class AnswerVerdict:
    """Replayable outcome of the three-level answer comparison."""

    passed: bool
    verification_method: str | None
    reason: str
    coverage: float


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _has_secret_clue(secret_clue: str | None) -> bool:
    return bool(secret_clue and secret_clue.strip())


def _question_leaks(question: str, secret_clue: str) -> bool:
    """True when the question repeats the clue's text or any of its tokens."""
    clue_norm = normalize_text(secret_clue)
    if clue_norm and clue_norm in normalize_text(question):
        return True
    return bool(set(tokenize(secret_clue)) & set(tokenize(question)))


def build_verification_question(secret_clue: str | None) -> str | None:
    """Build a public question that never echoes the hidden clue.

    ``None`` for empty clues (callers must not fabricate a question from the
    public description).  Category keywords select the template; candidates
    that would repeat any clue token fall through to another template.
    """
    if not _has_secret_clue(secret_clue):
        return None

    clue = str(secret_clue)
    lowered = clue.lower()
    category_questions: tuple[str, ...] | None = None
    for keywords, questions in _CATEGORY_QUESTIONS:
        if any(keyword in lowered for keyword in keywords):
            category_questions = questions
            break

    candidates: list[str] = []
    if category_questions is not None:
        candidates.extend(category_questions)
    candidates.extend(_GENERIC_QUESTIONS)
    for _keywords, questions in _CATEGORY_QUESTIONS:
        if questions is not category_questions:
            candidates.extend(questions)

    for question in candidates:
        if not _question_leaks(question, clue):
            return question

    # Fail closed rather than echo a pathological clue.
    logger.warning("Withholding verification question: all templates echo the clue")
    return None


async def evaluate_claim_answer(
    *,
    claimant_answer: str,
    secret_clue: str | None,
    llm: LLMClient | None = None,
) -> AnswerVerdict:
    """Run exact -> keyword -> optional LLM expansion, all local where possible.

    Decision ladder (design §5.3):

    1. ``exact``: normalized clue and answer are identical.
    2. ``keyword``: every numeric/English-code token in the clue is present AND
       real-token coverage ``>= 0.60`` (Chinese stopwords removed first).
    3. ``llm`` gray zone: coverage is ``[0.30, 0.60)`` *or* the coverage is high
       but a required code token is missing.  The LLM receives only the
       claimant's answer (never the clue) and coverage/required tokens are
       recomputed locally.
    4. Anything below ``0.30`` (without a required-code mismatch) is rejected
       without spending an LLM call.
    """
    clue_text = (secret_clue or "").strip()
    answer_text = (claimant_answer or "").strip()
    if not clue_text:
        return AnswerVerdict(False, None, "no_secret_clue", 0.0)

    clue_norm = normalize_text(clue_text)
    answer_norm = normalize_text(answer_text)
    if clue_norm and answer_norm and clue_norm == answer_norm:
        return AnswerVerdict(True, "exact", "exact_match", 1.0)

    clue_tokens = tokenize(clue_text)
    answer_tokens = tokenize(answer_text)
    clue_content = _content_tokens(clue_tokens)
    answer_content = _content_tokens(answer_tokens)
    coverage = token_coverage(answer_content, clue_content)

    # Numeric / English-code tokens (尾号1234, WH-1000XM5, 3楼, 301) are hard
    # requirements: a high coverage alone must never unlock the claim.
    required = _required_code_tokens(clue_tokens)
    answer_token_set = {token.lower() for token in answer_tokens}
    missing_required = [
        token for token in required if token.lower() not in answer_token_set
    ]

    if coverage >= KEYWORD_COVERAGE_THRESHOLD and not missing_required:
        return AnswerVerdict(True, "keyword", "keyword_match", coverage)
    if coverage < LLM_COVERAGE_FLOOR:
        if missing_required:
            return AnswerVerdict(False, None, "missing_required_code", coverage)
        # Hard reject: no LLM budget is spent on clearly unrelated answers.
        return AnswerVerdict(False, None, "coverage_below_threshold", coverage)
    if llm is None:
        if missing_required:
            return AnswerVerdict(False, None, "missing_required_code", coverage)
        return AnswerVerdict(False, None, "llm_unavailable", coverage)

    # Hard privacy boundary: the LLM receives ONLY the claimant answer.  The
    # clue never appears in the prompt; coverage is recomputed locally.
    try:
        expanded = await llm.chat_text(system=_LLM_SYSTEM_PROMPT, user=answer_text)
    except LLMError:
        logger.warning("LLM verification expansion failed (LLMError)")
        return AnswerVerdict(False, None, "llm_failed", coverage)
    except Exception as exc:  # noqa: BLE001 - degrade, never echo provider text
        logger.warning("LLM verification expansion failed (%s)", type(exc).__name__)
        return AnswerVerdict(False, None, "llm_failed", coverage)

    if not isinstance(expanded, str) or not expanded.strip():
        return AnswerVerdict(False, None, "llm_empty", coverage)

    expanded_tokens = tokenize(expanded[:2000])
    expanded_content = _content_tokens(expanded_tokens)
    expanded_token_set = {token.lower() for token in expanded_tokens}
    expanded_missing = [
        token for token in required if token.lower() not in expanded_token_set
    ]
    if expanded_missing:
        return AnswerVerdict(False, None, "missing_required_code", coverage)

    expanded_coverage = token_coverage(expanded_content, clue_content)
    if expanded_coverage >= KEYWORD_COVERAGE_THRESHOLD:
        # Report the deterministic initial coverage (replayable local metric);
        # the LLM-expanded number is only the gate, not the audit value.
        return AnswerVerdict(True, "llm", "llm_match", coverage)
    return AnswerVerdict(False, None, "llm_mismatch", coverage)


def _canonical_uuid(value: object) -> str | None:
    if value is None:
        return None
    try:
        return str(uuid.UUID(str(value)))
    except (AttributeError, TypeError, ValueError):
        return None


def _vector_literal(vector: list[float]) -> str:
    values = list(vector)
    if len(values) != _VECTOR_DIMENSION:
        raise ValueError(
            f"embedding must have {_VECTOR_DIMENSION} dimensions, got {len(values)}"
        )
    return "[" + ",".join(str(float(component)) for component in values) + "]"


def _attr_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (list, tuple, set)):
        return " ".join(part for part in (_attr_text(item) for item in value) if part)
    if isinstance(value, Mapping):
        return " ".join(part for part in (_attr_text(item) for item in value.values()) if part)
    return str(value).strip()


_SUMMARY_ATTR_FIELDS = (
    "category",
    "brand",
    "model",
    "color",
    "location_norm",
    "distinctive_features",
)
_VISUAL_CAPTION_FIELD = "visual_caption"


def _build_search_summary(attrs: Mapping[str, Any], raw_text: str | None) -> str:
    parts = [_attr_text(attrs.get(field)) for field in _SUMMARY_ATTR_FIELDS]
    # The objective image caption sits before raw_text so an image-only post is
    # still embedded/tokenized with searchable content (design §5.3).
    parts.append(_attr_text(attrs.get(_VISUAL_CAPTION_FIELD)))
    parts.append(_attr_text(raw_text))
    return " ".join(" ".join(parts).split())


def _public_item(row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "id": str(row["id"]),
        "owner_demo_id": row["owner_demo_id"],
        "post_type": row["post_type"],
        "status": row["status"],
        "raw_text": row["raw_text"],
        "image_path": row["image_path"],
        "structured_attrs": row["structured_attrs"],
        "verification_question": row["verification_question"],
        "has_secret_clue": bool(row["has_secret_clue"]),
        "dataset_tag": row["dataset_tag"],
        "created_at": row["created_at"],
    }


def _verification_result(
    *,
    passed: bool,
    verification_status: str,
    verification_method: str | None,
    retry_count: int,
    contact_info: str | None,
    reason: str | None,
    has_secret_clue: bool,
    verification_question: str | None,
) -> dict[str, Any]:
    """The exact eight-key contract returned to MCP/Graph B."""
    return {
        "passed": passed,
        "verification_status": verification_status,
        "verification_method": verification_method,
        "retry_count": retry_count,
        "contact_info": contact_info,
        "reason": reason,
        "has_secret_clue": has_secret_clue,
        "verification_question": verification_question,
    }


async def _fetch_all(
    conn, sql: str, params: tuple = ()
) -> list[dict[str, Any]]:
    async with conn.cursor(row_factory=dict_row) as cur:
        await cur.execute(sql, params)
        return await cur.fetchall()


async def _fetch_one(conn, sql: str, params: tuple = ()) -> dict[str, Any] | None:
    async with conn.cursor(row_factory=dict_row) as cur:
        await cur.execute(sql, params)
        return await cur.fetchone()


class Repository:
    """Postgres-backed data plane consumed by the MCP tools and Graph nodes."""

    def __init__(
        self,
        db: Database,
        cipher: FernetCipher,
        embedder: EmbeddingProvider,
        llm: LLMClient | None = None,
    ) -> None:
        self.db = db
        self.cipher = cipher
        self.embedder = embedder
        self.llm = llm

    # -- persistence ------------------------------------------------------

    async def persist_item_post(
        self,
        *,
        post_type: str,
        raw_text: str,
        attrs: dict,
        contact_info: str,
        secret_clue: str | None = None,
        image_path: str | None = None,
        owner_demo_id: str = "demo",
        item_id: str | None = None,
        dataset_tag: str = "live",
        visual_caption: str | None = None,
    ) -> dict:
        """Insert an item row; returns the public-facing persistence summary.

        ``visual_caption`` is stored inside ``structured_attrs`` (preserving any
        existing keys) and prepended to the search summary before ``raw_text``.
        When ``item_id`` is supplied this is idempotent: a replayed call (e.g.
        MCP transport retry after a committed-but-lost response) returns the
        already-committed row instead of raising a primary-key conflict.
        """
        if post_type not in ("lost", "found"):
            raise ValueError(f"unsupported post_type: {post_type!r}")

        attrs_dict = dict(attrs or {})
        if isinstance(visual_caption, str) and visual_caption.strip():
            attrs_dict[_VISUAL_CAPTION_FIELD] = visual_caption.strip()
        summary = _build_search_summary(attrs_dict, raw_text)
        search_tokens = tokens_str(summary)

        # Compute the embedding OUTSIDE the transaction: no DB locks may be held
        # across a network-bound embedding call.
        embedding = await self.embedder.embed_one(summary)
        embedding_literal = _vector_literal(embedding)

        clue_text: str | None = None
        if post_type == "found" and _has_secret_clue(secret_clue):
            clue_text = str(secret_clue).strip()
        verification_question = (
            build_verification_question(clue_text) if clue_text is not None else None
        )

        resolved_id = str(uuid.UUID(str(item_id))) if item_id is not None else str(uuid.uuid4())
        contact_enc = self.cipher.encrypt(str(contact_info))

        async with self.db.connection() as conn:
            async with conn.transaction():
                async with conn.cursor(row_factory=dict_row) as cur:
                    # A transport retry may replay a call whose response was lost
                    # after the row committed.  The supplied item_id is the
                    # idempotency key: never duplicate or overwrite the first row.
                    await cur.execute(
                        """
                        INSERT INTO items (
                            id, owner_demo_id, post_type, raw_text, image_path,
                            structured_attrs, verification_question, secret_clue,
                            contact_info_enc, search_summary, search_tokens, embedding,
                            dataset_tag
                        )
                        VALUES (
                            %s, %s, %s::post_type, %s, %s,
                            %s, %s, %s,
                            %s, %s, %s, %s::vector,
                            %s
                        )
                        ON CONFLICT (id) DO NOTHING
                        RETURNING verification_question, secret_clue, search_summary
                        """,
                        (
                            resolved_id,
                            owner_demo_id,
                            post_type,
                            raw_text,
                            image_path,
                            Jsonb(attrs_dict),
                            verification_question,
                            clue_text,
                            contact_enc,
                            summary,
                            search_tokens,
                            embedding_literal,
                            dataset_tag,
                        ),
                    )
                    inserted = await cur.fetchone()

                if inserted is None:
                    existing = await _fetch_one(
                        conn,
                        """
                        SELECT verification_question,
                               (secret_clue IS NOT NULL) AS has_secret_clue,
                               search_summary
                        FROM items
                        WHERE id = %s
                        """,
                        (resolved_id,),
                    )
                    if existing is None:
                        raise RuntimeError(
                            f"item {resolved_id} conflicted but could not be read back"
                        )
                    return {
                        "item_id": resolved_id,
                        "verification_question": existing["verification_question"],
                        "has_secret_clue": bool(existing["has_secret_clue"]),
                        "search_summary": existing["search_summary"],
                    }

        return {
            "item_id": resolved_id,
            "verification_question": inserted["verification_question"],
            "has_secret_clue": bool(inserted["secret_clue"] is not None),
            "search_summary": inserted["search_summary"],
        }

    # -- recall -----------------------------------------------------------

    async def vector_recall(
        self,
        *,
        target_post_type: str,
        query_vector: list[float],
        exclude_id: str | None = None,
        top_k: int = 20,
        dataset_tag: str | None = "live",
    ) -> list[dict]:
        """Nearest open items of the opposite post type, ordered by cosine distance.

        ``dataset_tag`` isolates the live demo/business corpus from eval rows
        (design §5.3/§9.1); ``None`` explicitly disables the filter.
        """
        if target_post_type not in ("lost", "found"):
            raise ValueError(f"unsupported post_type: {target_post_type!r}")
        limit = int(top_k)
        if limit <= 0:
            return []

        literal = _vector_literal(query_vector)
        exclude = _canonical_uuid(exclude_id)
        if exclude_id is not None and exclude is None:
            raise ValueError("exclude_id must be a UUID string")

        sql = f"""
            SELECT id, search_summary AS summary, structured_attrs AS attrs,
                   image_path, embedding <=> %s::vector AS distance
            FROM items
            WHERE post_type = %s::post_type
              AND status = 'open'
              AND embedding IS NOT NULL
        """
        params: list[Any] = [literal, target_post_type]
        if dataset_tag is not None:
            sql += "  AND dataset_tag = %s\n"
            params.append(str(dataset_tag))
        if exclude is not None:
            sql += "  AND id <> %s\n"
            params.append(exclude)
        sql += "ORDER BY embedding <=> %s::vector\nLIMIT %s"
        params.extend([literal, limit])

        async with self.db.connection() as conn:
            rows = await _fetch_all(conn, sql, tuple(params))

        return [
            {
                "id": str(row["id"]),
                "distance": float(row["distance"]),
                "summary": row["summary"],
                "attrs": row["attrs"],
                "image_path": row["image_path"],
            }
            for row in rows
        ]

    async def _run_fts_recall(
        self,
        *,
        tsquery_fn: str,
        query_text: str,
        target_post_type: str,
        exclude: str | None,
        limit: int,
        dataset_tag: str | None,
    ) -> list[dict]:
        """Execute one FTS recall query using a fixed safe tsquery function."""
        sql = f"""
            SELECT id, search_summary AS summary, structured_attrs AS attrs,
                   image_path, ts_rank_cd(search_tsv, q) AS rank
            FROM items, {tsquery_fn}('simple', %s) AS q
            WHERE post_type = %s::post_type
              AND status = 'open'
              AND search_tsv @@ q
        """
        params: list[Any] = [query_text, target_post_type]
        if dataset_tag is not None:
            sql += "  AND dataset_tag = %s\n"
            params.append(str(dataset_tag))
        if exclude is not None:
            sql += "  AND id <> %s\n"
            params.append(exclude)
        sql += "ORDER BY ts_rank_cd(search_tsv, q) DESC\nLIMIT %s"
        params.append(limit)

        async with self.db.connection() as conn:
            rows = await _fetch_all(conn, sql, tuple(params))

        return [
            {
                "id": str(row["id"]),
                "rank": float(row["rank"]),
                "summary": row["summary"],
                "attrs": row["attrs"],
                "image_path": row["image_path"],
            }
            for row in rows
        ]

    async def keyword_recall(
        self,
        *,
        target_post_type: str,
        tokens_str: str,
        exclude_id: str | None = None,
        top_k: int = 20,
        dataset_tag: str | None = "live",
    ) -> list[dict]:
        """FTS recall: strict ``plainto_tsquery`` first, content-token OR fallback for long queries.

        ``plainto_tsquery`` joins every token with ``AND``, which works for 1-2
        keyword queries but returns 0 rows on full-sentence queries.  When a
        query has >= 3 distinct tokens and strict AND finds nothing, we fall back
        to ``websearch_to_tsquery('simple', 'kw1 OR kw2 ...')`` on content tokens
        so ``ts_rank_cd`` still ranks multi-keyword hits highest.
        """
        if target_post_type not in ("lost", "found"):
            raise ValueError(f"unsupported post_type: {target_post_type!r}")
        limit = int(top_k)
        if limit <= 0:
            return []

        raw_tokens = str(tokens_str or "").split()
        safe_query = sanitize_fts_tokens(raw_tokens)
        if not safe_query.strip() or not any(ch.isalnum() for ch in safe_query):
            return []

        exclude = _canonical_uuid(exclude_id)
        if exclude_id is not None and exclude is None:
            raise ValueError("exclude_id must be a UUID string")

        rows = await self._run_fts_recall(
            tsquery_fn="plainto_tsquery",
            query_text=safe_query,
            target_post_type=target_post_type,
            exclude=exclude,
            limit=limit,
            dataset_tag=dataset_tag,
        )
        tokens = list(
            dict.fromkeys(tok for tok in safe_query.split() if any(ch.isalnum() for ch in tok))
        )
        if rows or len(tokens) <= 2:
            return rows

        or_tokens = _content_tokens(tokens) or tokens
        clean_or_tokens = [
            cleaned
            for tok in or_tokens
            if (cleaned := tok.lstrip("-").lower()) and any(ch.isalnum() for ch in cleaned)
        ]
        if not clean_or_tokens:
            return []

        return await self._run_fts_recall(
            tsquery_fn="websearch_to_tsquery",
            query_text=" OR ".join(clean_or_tokens),
            target_post_type=target_post_type,
            exclude=exclude,
            limit=limit,
            dataset_tag=dataset_tag,
        )

    # -- public reads -----------------------------------------------------

    async def get_item_public_detail(self, item_id: str) -> dict | None:
        """Public item projection: never selects ``secret_clue``/``contact_info_enc``."""
        canonical = _canonical_uuid(item_id)
        if canonical is None:
            return None

        async with self.db.connection() as conn:
            row = await _fetch_one(
                conn,
                f"SELECT {_PUBLIC_COLUMNS} FROM items WHERE id = %s",
                (canonical,),
            )
        return _public_item(row) if row is not None else None

    async def list_public_items(
        self,
        *,
        post_type: str | None = None,
        status: str | None = None,
        dataset_tag: str | None = "live",
        q: str | None = None,
        category: str | None = None,
        limit: int = 50,
    ) -> list[dict]:
        """Public listing with optional post-type/status/dataset/search filters.

        The default is ``dataset_tag='live'`` so eval rows never leak into the
        demo UI; ``None`` explicitly lists every dataset.  ``q`` only searches
        public fields (never ``secret_clue`` or ``contact_info_enc``).
        """
        if post_type is not None and post_type not in ("lost", "found"):
            raise ValueError(f"unsupported post_type: {post_type!r}")
        if status is not None and status not in ("open", "pending_claim", "resolved"):
            raise ValueError(f"unsupported status: {status!r}")

        limit_value = int(limit)
        if limit_value <= 0:
            return []

        clauses: list[str] = []
        params: list[Any] = []
        if post_type is not None:
            clauses.append("post_type = %s::post_type")
            params.append(post_type)
        if status is not None:
            clauses.append("status = %s::item_status")
            params.append(status)
        if dataset_tag is not None:
            clauses.append("dataset_tag = %s")
            params.append(str(dataset_tag))
        category_clean = category.strip() if isinstance(category, str) else ""
        if category_clean:
            clauses.append("structured_attrs ->> 'category' = %s")
            params.append(category_clean)
        terms = [t for t in (q.strip().split() if isinstance(q, str) else []) if t][:8]
        for term in terms:
            escaped = (
                term.replace("\\", "\\\\")
                .replace("%", "\\%")
                .replace("_", "\\_")
            )
            clauses.append(
                "concat_ws(' ', raw_text, search_summary, structured_attrs::text, "
                "verification_question) ILIKE %s ESCAPE '\\'"
            )
            params.append(f"%{escaped}%")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit_value)

        async with self.db.connection() as conn:
            rows = await _fetch_all(
                conn,
                f"""
                SELECT {_PUBLIC_COLUMNS}
                FROM items
                {where}
                ORDER BY created_at DESC, id DESC
                LIMIT %s
                """,
                tuple(params),
            )
        return [_public_item(row) for row in rows]

    # -- claims -----------------------------------------------------------

    async def create_claim(
        self,
        *,
        target_item_id: str,
        claimant_demo_id: str,
        source_item_id: str | None = None,
        match_score: float | None = None,
        match_reason: str | None = None,
    ) -> dict:
        """Optimistically claim a ``found`` item and create the pending claim row.

        Only ``dataset_tag='live'`` items are claimable (design §9.1): eval rows
        are invisible to the claim path and surface as ``ClaimNotFound``.
        """
        target = _canonical_uuid(target_item_id)
        if target is None:
            raise ClaimNotFound(f"target item not found: {target_item_id!r}")

        source = None
        if source_item_id is not None:
            source = _canonical_uuid(source_item_id)
            if source is None:
                raise ValueError("source_item_id must be a UUID string")

        claim_id = str(uuid.uuid4())
        thread_id = f"claim:{claim_id}"

        async with self.db.connection() as conn:
            async with conn.transaction():
                async with conn.cursor() as cur:
                    await cur.execute(
                        """
                        UPDATE items
                        SET status = 'pending_claim'
                        WHERE id = %s
                          AND status = 'open'
                          AND post_type = 'found'
                          AND dataset_tag = 'live'
                        RETURNING id
                        """,
                        (target,),
                    )
                    updated = await cur.fetchall()
                if not updated:
                    existing = await _fetch_one(
                        conn,
                        """
                        SELECT 1 AS present
                        FROM items
                        WHERE id = %s AND dataset_tag = 'live'
                        """,
                        (target,),
                    )
                    if existing is None:
                        raise ClaimNotFound(f"target item not found: {target!r}")
                    raise ClaimConflict(
                        f"target item {target} is no longer claimable"
                    )

                await conn.execute(
                    """
                    INSERT INTO match_claims (
                        id, source_item_id, target_item_id, claimant_demo_id,
                        thread_id, match_score, match_reason
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        claim_id,
                        source,
                        target,
                        claimant_demo_id,
                        thread_id,
                        match_score,
                        match_reason,
                    ),
                )

        return {
            "claim_id": claim_id,
            "thread_id": thread_id,
            "target_item_id": target,
        }

    async def abort_claim_start(self, claim_id: str) -> bool:
        """Compensate a claim whose graph failed to start.

        In one transaction the pending claim becomes ``rejected`` and its target
        returns to ``open`` only when no claim for that target ever passed.  This
        keeps ``POST /claims`` from leaving an item stuck in ``pending_claim``
        (which would make every retry a 409).  Returns ``False`` for unknown or
        malformed ids; repeated calls are harmless.
        """
        canonical = _canonical_uuid(claim_id)
        if canonical is None:
            return False

        async with self.db.connection() as conn:
            async with conn.transaction():
                row = await _fetch_one(
                    conn,
                    """
                    SELECT target_item_id
                    FROM match_claims
                    WHERE id = %s
                    FOR UPDATE
                    """,
                    (canonical,),
                )
                if row is None:
                    return False
                target = str(row["target_item_id"])
                await conn.execute(
                    """
                    UPDATE match_claims
                    SET verification_status = 'rejected'
                    WHERE id = %s AND verification_status = 'pending'
                    """,
                    (canonical,),
                )
                passed = await _fetch_one(
                    conn,
                    """
                    SELECT 1 AS present
                    FROM match_claims
                    WHERE target_item_id = %s AND verification_status = 'passed'
                    LIMIT 1
                    """,
                    (target,),
                )
                if passed is None:
                    await conn.execute(
                        """
                        UPDATE items
                        SET status = 'open'
                        WHERE id = %s AND status = 'pending_claim'
                        """,
                        (target,),
                    )
        return True

    async def get_claim(self, claim_id: str) -> dict | None:
        """Claim fields only: no item contact info (and no secret clue) is joined."""
        canonical = _canonical_uuid(claim_id)
        if canonical is None:
            return None

        async with self.db.connection() as conn:
            row = await _fetch_one(
                conn,
                """
                SELECT id, source_item_id, target_item_id, claimant_demo_id,
                       thread_id, match_score, match_reason, claim_answer,
                       verification_method::text AS verification_method,
                       retry_count, verification_status::text AS verification_status,
                       created_at
                FROM match_claims
                WHERE id = %s
                """,
                (canonical,),
            )
        if row is None:
            return None

        return {
            "id": str(row["id"]),
            "source_item_id": (
                str(row["source_item_id"]) if row["source_item_id"] is not None else None
            ),
            "target_item_id": str(row["target_item_id"]),
            "claimant_demo_id": row["claimant_demo_id"],
            "thread_id": row["thread_id"],
            "match_score": row["match_score"],
            "match_reason": row["match_reason"],
            "claim_answer": row["claim_answer"],
            "verification_method": row["verification_method"],
            "retry_count": int(row["retry_count"]),
            "verification_status": row["verification_status"],
            "created_at": row["created_at"],
        }

    # -- verification -----------------------------------------------------

    async def verify_and_unlock_claim(
        self,
        *,
        claim_id: str,
        claimant_answer: str,
        manual_approve: bool = False,
        demo_mode: bool = True,
    ) -> dict:
        """Verify a pending claim and, on success, decrypt the contact info.

        Locking + transitions happen in one transaction (``SELECT ... FOR
        UPDATE OF c, i``).  Repeats/stale calls return a result without ever
        decrypting the contact info.
        """
        if manual_approve and not demo_mode:
            raise DemoGuardError("manual_approve requires DEMO_MODE=true")

        canonical = _canonical_uuid(claim_id)
        if canonical is None:
            return _verification_result(
                passed=False,
                verification_status="rejected",
                verification_method=None,
                retry_count=0,
                contact_info=None,
                reason="claim_not_found",
                has_secret_clue=False,
                verification_question=None,
            )

        answer_text = str(claimant_answer or "")

        async with self.db.connection() as conn:
            async with conn.transaction():
                row = await _fetch_one(conn, _LOCKED_CLAIM_SQL, (canonical,))
                if row is None:
                    return _verification_result(
                        passed=False,
                        verification_status="rejected",
                        verification_method=None,
                        retry_count=0,
                        contact_info=None,
                        reason="claim_not_found",
                        has_secret_clue=False,
                        verification_question=None,
                    )

                claim_status = row["claim_status"]
                item_status = row["item_status"]
                retry_count = int(row["retry_count"])
                has_clue = _has_secret_clue(row["secret_clue"])
                question = row["verification_question"]

                # Stale/repeat calls: never decrypt, never mutate state.
                if claim_status != "pending" or item_status != "pending_claim":
                    if claim_status != "pending":
                        reason = (
                            "claim_already_passed"
                            if claim_status == "passed"
                            else "claim_already_rejected"
                        )
                    else:
                        reason = "stale_item_state"
                    return _verification_result(
                        passed=False,
                        verification_status=claim_status,
                        verification_method=row["verification_method"],
                        retry_count=retry_count,
                        contact_info=None,
                        reason=reason,
                        has_secret_clue=has_clue,
                        verification_question=question,
                    )

                if manual_approve:
                    verdict = AnswerVerdict(True, "manual_demo", "manual_approval", 0.0)
                else:
                    verdict = await evaluate_claim_answer(
                        claimant_answer=answer_text,
                        secret_clue=row["secret_clue"],
                        llm=self.llm,
                    )

                if verdict.passed:
                    method = verdict.verification_method or "exact"
                    await conn.execute(
                        """
                        UPDATE match_claims
                        SET verification_status = 'passed',
                            verification_method = %s::verification_method,
                            claim_answer = %s,
                            retry_count = %s
                        WHERE id = %s
                        """,
                        (method, answer_text, retry_count, canonical),
                    )
                    target_id = str(row["target_item_id"])
                    await conn.execute(
                        "UPDATE items SET status = 'resolved' WHERE id = %s",
                        (target_id,),
                    )
                    if row["source_item_id"] is not None:
                        await conn.execute(
                            "UPDATE items SET status = 'resolved' WHERE id = %s",
                            (str(row["source_item_id"]),),
                        )
                    await conn.execute(
                        """
                        UPDATE match_claims
                        SET verification_status = 'rejected'
                        WHERE target_item_id = %s
                          AND verification_status = 'pending'
                          AND id <> %s
                        """,
                        (target_id, canonical),
                    )
                    # Decrypt only after the pass transition; an invalid token
                    # raises and rolls the whole transaction back.
                    contact_info = self.cipher.decrypt(row["contact_info_enc"])

                    return _verification_result(
                        passed=True,
                        verification_status="passed",
                        verification_method=method,
                        retry_count=retry_count,
                        contact_info=contact_info,
                        reason=None,
                        has_secret_clue=has_clue,
                        verification_question=question,
                    )

                new_retry = retry_count + 1
                rejected = new_retry >= 2
                await conn.execute(
                    """
                    UPDATE match_claims
                    SET retry_count = %s,
                        claim_answer = %s,
                        verification_method = NULL,
                        verification_status = %s::claim_status
                    WHERE id = %s
                    """,
                    (
                        new_retry,
                        answer_text,
                        "rejected" if rejected else "pending",
                        canonical,
                    ),
                )
                if rejected:
                    await conn.execute(
                        """
                        UPDATE items
                        SET status = 'open'
                        WHERE id = %s AND status = 'pending_claim'
                        """,
                        (str(row["target_item_id"]),),
                    )

                return _verification_result(
                    passed=False,
                    verification_status="rejected" if rejected else "pending",
                    verification_method=None,
                    retry_count=new_retry,
                    contact_info=None,
                    reason=verdict.reason,
                    has_secret_clue=has_clue,
                    verification_question=question,
                )

    # -- maintenance ------------------------------------------------------

    async def reembed_all(self) -> int:
        """Recompute ``items.embedding`` for every row (including NULL ones)."""
        async with self.db.connection() as conn:
            rows = await _fetch_all(conn, "SELECT id, search_summary FROM items")
        if not rows:
            return 0

        summaries = [row["search_summary"] or "" for row in rows]
        # Embedding happens before the write transaction / while no lock is held.
        vectors = await self.embedder.embed(summaries)
        if len(vectors) != len(rows):
            raise ValueError(
                f"embedding count mismatch: expected {len(rows)}, got {len(vectors)}"
            )
        literals = [_vector_literal(vector) for vector in vectors]

        async with self.db.connection() as conn:
            async with conn.transaction():
                async with conn.cursor() as cur:
                    await cur.executemany(
                        "UPDATE items SET embedding = %s::vector WHERE id = %s",
                        [
                            (literal, str(row["id"]))
                            for literal, row in zip(literals, rows)
                        ],
                    )

        return len(rows)
