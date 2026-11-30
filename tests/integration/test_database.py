"""Integration tests for Database + pgvector DDL (TDD)."""
from __future__ import annotations

import uuid

import psycopg
import pytest

from backend.app.db.database import Database
from backend.app.services.tokenizer import (
    sanitize_fts_tokens,
    tokenize,
    tokens_str,
)


async def _insert_item(
    database: Database,
    *,
    search_tokens: str,
    post_type: str = "lost",
    raw_text: str = "黑色 AirPods Pro",
) -> uuid.UUID:
    item_id = uuid.uuid4()
    async with database.connection() as conn:
        await conn.execute(
            """
            INSERT INTO items
                (id, post_type, raw_text, contact_info_enc, search_tokens)
            VALUES
                (%s, %s::post_type, %s, %s, %s)
            """,
            (item_id, post_type, raw_text, "encrypted-placeholder", search_tokens),
        )
    return item_id


async def test_ensure_schema_is_idempotent(database: Database):
    await database.ensure_schema()
    await database.ensure_schema()

    async with database.connection() as conn:
        row = await (
            await conn.execute(
                "SELECT to_regclass('items') AS items, to_regclass('match_claims') AS claims"
            )
        ).fetchone()

    assert row is not None
    assert row[0] == "items"
    assert row[1] == "match_claims"


async def test_pgvector_extension_is_installed(database: Database):
    async with database.connection() as conn:
        row = await (
            await conn.execute(
                "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
            )
        ).fetchone()

    assert row is not None
    assert row[0]


async def test_search_tsv_generated_column_matches_plainto_tsquery(database: Database):
    item_id = await _insert_item(database, search_tokens="airpods 教学")

    async with database.connection() as conn:
        row = await (
            await conn.execute(
                """
                SELECT search_tsv @@ plainto_tsquery('simple', 'airpods')
                FROM items WHERE id = %s
                """,
                (item_id,),
            )
        ).fetchone()

    assert row is not None
    assert row[0] is True


async def test_search_tsv_regenerates_when_tokens_change(database: Database):
    item_id = await _insert_item(database, search_tokens="airpods 教学")

    async with database.connection() as conn:
        await conn.execute(
            "UPDATE items SET search_tokens = %s WHERE id = %s",
            ("macbook 图书馆", item_id),
        )
        old_hit, new_hit = await (
            await conn.execute(
                """
                SELECT
                    search_tsv @@ plainto_tsquery('simple', 'airpods'),
                    search_tsv @@ plainto_tsquery('simple', 'macbook')
                FROM items WHERE id = %s
                """,
                (item_id,),
            )
        ).fetchone()

    assert old_hit is False
    assert new_hit is True


async def test_tokenizer_output_is_safe_for_plainto_tsquery(database: Database):
    text = "AirPods！！！ 🎧 教学 & | (Pro)"
    safe_query = sanitize_fts_tokens(tokenize(text))

    assert safe_query == "airpods 教学 pro"
    item_id = await _insert_item(database, search_tokens=tokens_str(text))

    async with database.connection() as conn:
        hit = await (
            await conn.execute(
                """
                SELECT search_tsv @@ plainto_tsquery('simple', %s)
                FROM items WHERE id = %s
                """,
                (safe_query, item_id),
            )
        ).fetchone()
        # Emoji/punctuation-only text sanitizes to ""; plainto_tsquery must not
        # raise a tsquery syntax error.
        empty = sanitize_fts_tokens(tokenize("！！！ 😭🎧"))
        await conn.execute("SELECT plainto_tsquery('simple', %s)", (empty,))

    assert hit is not None
    assert hit[0] is True
    assert empty == ""


async def test_connections_are_autocommit(database: Database):
    item_id = uuid.uuid4()

    async with database.connection() as writer:
        await writer.execute(
            """
            INSERT INTO items
                (id, post_type, raw_text, contact_info_enc, search_tokens)
            VALUES
                (%s, %s::post_type, %s, %s, %s)
            """,
            (item_id, "found", "透明雨伞", "enc", "雨伞"),
        )
        # Still inside the writer context manager: no explicit commit happened.
        async with database.connection() as reader:
            row = await (
                await reader.execute(
                    "SELECT count(*) FROM items WHERE id = %s", (item_id,)
                )
            ).fetchone()

    assert row is not None
    assert row[0] == 1


async def test_vector_and_gin_indexes_exist(database: Database):
    async with database.connection() as conn:
        rows = await (
            await conn.execute(
                """
                SELECT indexdef FROM pg_indexes
                WHERE tablename IN ('items', 'match_claims')
                """
            )
        ).fetchall()

    definitions = "\n".join(row[0] for row in rows)
    assert "vector_cosine_ops" in definitions
    assert " hnsw " in definitions
    assert "search_tsv" in definitions
    assert " gin " in definitions


async def test_match_claims_thread_id_is_unique(database: Database):
    target_id = await _insert_item(database, search_tokens="airpods", post_type="found")
    thread_id = f"claim:{uuid.uuid4()}"
    claimant = "student_a"

    async with database.connection() as conn:
        await conn.execute(
            """
            INSERT INTO match_claims
                (id, target_item_id, claimant_demo_id, thread_id)
            VALUES
                (%s, %s, %s, %s)
            """,
            (uuid.uuid4(), target_id, claimant, thread_id),
        )

        with pytest.raises(psycopg.errors.UniqueViolation):
            await conn.execute(
                """
                INSERT INTO match_claims
                    (id, target_item_id, claimant_demo_id, thread_id)
                VALUES
                    (%s, %s, %s, %s)
                """,
                (uuid.uuid4(), target_id, claimant, thread_id),
            )


async def test_enum_types_have_contract_labels(database: Database):
    expected = {
        "post_type": {"lost", "found"},
        "item_status": {"open", "pending_claim", "resolved"},
        "claim_status": {"pending", "passed", "rejected"},
        "verification_method": {"exact", "keyword", "llm", "manual_demo"},
    }

    async with database.connection() as conn:
        rows = await (
            await conn.execute(
                """
                SELECT t.typname, e.enumlabel
                FROM pg_type t
                JOIN pg_enum e ON e.enumtypid = t.oid
                WHERE t.typname = ANY(%s)
                """,
                (list(expected),),
            )
        ).fetchall()

    labels: dict[str, set[str]] = {}
    for type_name, label in rows:
        labels.setdefault(type_name, set()).add(label)

    assert labels == expected
