"""Integration tests for the demo seed script against a real PostgreSQL.

TDD contract:
* seeding twice inserts 60 rows the first time and 0 the second time,
* contact info is stored only as Fernet ciphertext,
* public projections never leak ``secret_clue`` / contact info,
* a non-empty secret clue yields a verification question, an empty one does not.
"""
from __future__ import annotations

import json
import uuid
from pathlib import Path

import pytest
from cryptography.fernet import Fernet
from psycopg.rows import dict_row

from backend.app.db.crypto import FernetCipher
from backend.app.db.database import Database
from backend.app.db.repository import Repository
from backend.app.services.embeddings import HashingEmbedding
from scripts.seed_demo import load_demo_seed, seed_demo

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SEED_PATH = PROJECT_ROOT / "data" / "demo_seed.json"

_TEST_KEY = Fernet.generate_key().decode("ascii")


@pytest.fixture
def cipher() -> FernetCipher:
    return FernetCipher(key=_TEST_KEY)


@pytest.fixture
def embedder() -> HashingEmbedding:
    return HashingEmbedding(dimension=1024)


@pytest.fixture
async def repository(database: Database, cipher, embedder):
    async def truncate() -> None:
        async with database.connection() as conn:
            await conn.execute("TRUNCATE TABLE match_claims, items")

    await truncate()
    yield Repository(database, cipher, embedder)
    await truncate()


async def _fetch_all(database: Database, sql: str, params=()) -> list[dict]:
    async with database.connection() as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(sql, params)
            return await cur.fetchall()


async def test_seed_demo_is_idempotent_and_inserts_60_rows(
    database: Database, repository: Repository
):
    first = await seed_demo(repository, SEED_PATH)
    second = await seed_demo(repository, SEED_PATH)

    assert first == 60
    assert second == 0

    rows = await _fetch_all(
        database, "SELECT count(*) AS total FROM items"
    )
    assert rows[0]["total"] == 60

    tags = await _fetch_all(
        database, "SELECT DISTINCT dataset_tag FROM items"
    )
    # Demo rows are live data (design §5.3/§9.1): only eval runs are isolated
    # behind dataset_tag='eval', never the demo corpus.
    assert [row["dataset_tag"] for row in tags] == ["live"]


async def test_seed_demo_stores_contact_info_only_as_ciphertext(
    database: Database, repository: Repository, cipher: FernetCipher
):
    await seed_demo(repository, SEED_PATH)

    seed_items = load_demo_seed(SEED_PATH)
    expected = {
        str(uuid.UUID(item["id"])): item["contact_info"] for item in seed_items
    }

    rows = await _fetch_all(
        database, "SELECT id::text AS id, contact_info_enc FROM items"
    )
    assert len(rows) == 60

    for row in rows:
        plaintext = expected[row["id"]]
        token = row["contact_info_enc"]
        assert token != plaintext
        assert plaintext not in token
        assert cipher.decrypt(token) == plaintext


async def test_seed_demo_public_projection_leaks_no_secrets(
    repository: Repository,
):
    await seed_demo(repository, SEED_PATH)
    seed_items = load_demo_seed(SEED_PATH)

    listed = await repository.list_public_items(limit=100)
    assert len(listed) == 60

    for item in listed:
        assert "secret_clue" not in item
        assert "contact_info_enc" not in item
        assert "contact_info" not in item

    payload = json.dumps(listed, ensure_ascii=False, default=str)
    for item in seed_items:
        assert item["contact_info"] not in payload
        if (item["secret_clue"] or "").strip():
            assert item["secret_clue"] not in payload


async def test_seed_demo_maps_secret_clues_to_verification_questions(
    database: Database, repository: Repository
):
    await seed_demo(repository, SEED_PATH)

    rows = await _fetch_all(
        database,
        """
        SELECT secret_clue, verification_question
        FROM items
        WHERE post_type = 'found'
        """,
    )
    assert len(rows) == 30

    with_clue = [
        row for row in rows if (row["secret_clue"] or "").strip()
    ]
    without_clue = [
        row for row in rows if not (row["secret_clue"] or "").strip()
    ]

    assert len(with_clue) >= 20
    assert len(without_clue) >= 5
    for row in with_clue:
        assert row["verification_question"] is not None
    for row in without_clue:
        assert row["verification_question"] is None
