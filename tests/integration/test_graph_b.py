"""Integration tests for Graph B (Task 7, plan Step 4).

Real PostgreSQL (``database_url`` fixture via pgserver), a real ``Repository``
backed by a Fernet key, and a real ``AsyncPostgresSaver`` on an autocommit
connection pool.  A repo-backed fake MCP object dispatches ``call_tool`` to the
repository, so the real claim/item state transitions are exercised end to
end (opt-in item locking, retry counter, resolve/open rollback, manual demo).

Privacy assertion: no plaintext contact or ``secret_clue`` may appear in any
LangGraph checkpoint table (``checkpoints`` / ``checkpoint_blobs`` /
``checkpoint_writes``); the unlocked contact only lives in ``UnlockCache``.
"""
from __future__ import annotations

import json
import uuid
from contextlib import asynccontextmanager
from typing import Any

import pytest
from cryptography.fernet import Fernet
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.types import Command
from psycopg_pool import AsyncConnectionPool

from backend.app.config import Settings
from backend.app.db.crypto import FernetCipher
from backend.app.db.database import Database
from backend.app.db.repository import ClaimNotFound, Repository
from backend.app.graphs.claim_graph import (
    INCORRECT_ANSWER_MESSAGE,
    NO_SECRET_CLUE_MESSAGE,
    build_claim_graph,
)
from backend.app.graphs.state import GraphDeps
from backend.app.mcp_server.client import MCPToolError
from backend.app.services.embeddings import HashingEmbedding
from backend.app.services.unlock_cache import PendingSecretCache, UnlockCache

CONTACT = "integration-claim-contact-xyz-000"
SECRET_CLUE = "水杯底部贴着一只蓝色小熊贴纸"
# Keyword-match answer (>= 0.60 clue-token coverage) that is not the literal
# hidden clue: the claimant answer is state, the hidden clue must never be.
CORRECT_ANSWER = "水杯底部贴着小熊贴纸"
WRONG_ANSWER = "黑色雨伞"
WRONG_ANSWER_2 = "我猜是一把黑色雨伞"
PUBLIC_RAW_TEXT = "捡到一个蓝色保温杯，在图书馆"
PUBLIC_ATTRS = {
    "category": "生活用品",
    "color": "蓝色",
    "location_norm": "图书馆",
}


# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------


class RepoMCP:
    """MCP stand-in that dispatches both Graph B tools to the real repository."""

    def __init__(self, repo: Repository, settings: Settings) -> None:
        self.repo = repo
        self.settings = settings
        self.calls: list[tuple[str, dict[str, Any], dict[str, Any]]] = []

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        retry_transport: bool = True,
    ) -> Any:
        self.calls.append(
            (name, dict(arguments), {"retry_transport": retry_transport})
        )
        if name == "get_item_public_detail":
            detail = await self.repo.get_item_public_detail(arguments["item_id"])
            if detail is None:
                # Mirror the MCP server: a missing item is a tool-level error.
                raise MCPToolError(name, "item not found")
            return detail
        if name == "verify_and_unlock_claim":
            return await self.repo.verify_and_unlock_claim(
                claim_id=arguments["claim_id"],
                claimant_answer=arguments.get("claimant_answer") or "",
                manual_approve=bool(arguments.get("manual_approve")),
                demo_mode=self.settings.demo_mode,
            )
        raise AssertionError(f"unexpected MCP tool {name!r}")

    def names(self) -> list[str]:
        return [name for name, _args, _kwargs in self.calls]

    def verify_calls(self) -> list[dict[str, Any]]:
        return [
            dict(args)
            for name, args, _kwargs in self.calls
            if name == "verify_and_unlock_claim"
        ]

    def verify_kwargs(self) -> list[dict[str, Any]]:
        return [
            dict(kwargs)
            for name, _args, kwargs in self.calls
            if name == "verify_and_unlock_claim"
        ]


class _UntouchedExtractor:
    async def extract(self, **kwargs):  # noqa: ANN003, ARG002
        raise AssertionError("Graph B must not extract attributes")


class _NullSpan:
    def set_output(self, payload: dict[str, Any]) -> None:  # noqa: ARG002
        return None

    async def __aenter__(self) -> "_NullSpan":
        return self

    async def __aexit__(self, exc_type, exc, traceback) -> bool:  # noqa: ANN001
        return False


class _NullTracer:
    def span(self, name: str, *, metadata: dict[str, Any] | None = None):  # noqa: ARG002
        return _NullSpan()


@asynccontextmanager
async def _postgres_saver(database_url: str):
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
        yield saver
    finally:
        await pool.close()


@pytest.fixture
async def checkpointer(database_url: str):
    async with _postgres_saver(database_url) as saver:
        yield saver


@pytest.fixture(autouse=True)
async def clean_business_tables(database: Database):
    async with database.connection() as conn:
        await conn.execute("TRUNCATE TABLE match_claims, items")
    yield


def _deps(repo: Repository, settings: Settings, mcp: RepoMCP) -> GraphDeps:
    return GraphDeps(
        extractor=_UntouchedExtractor(),
        mcp=mcp,
        embedder=HashingEmbedding(dimension=1024),
        reranker=None,
        llm=None,
        vision=None,
        tracer=_NullTracer(),
        settings=settings,
        pending_secrets=PendingSecretCache(),
    )


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


async def _create_found_item(
    repo: Repository, *, secret_clue: str | None
) -> dict[str, Any]:
    return await repo.persist_item_post(
        post_type="found",
        raw_text=PUBLIC_RAW_TEXT,
        attrs=dict(PUBLIC_ATTRS),
        contact_info=CONTACT,
        secret_clue=secret_clue,
        owner_demo_id="finder_a",
    )


async def _create_claim(repo: Repository, item_id: str) -> dict[str, Any]:
    return await repo.create_claim(
        target_item_id=item_id, claimant_demo_id="student_a"
    )


def _initial_state(claim: dict[str, Any]) -> dict[str, Any]:
    return {
        "claim_id": claim["claim_id"],
        "target_item_id": claim["target_item_id"],
        "claimant_demo_id": "student_a",
    }


def _thread_config(claim_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": f"claim:{claim_id}"}}


async def _checkpoint_payloads(
    database: Database, thread_id: str
) -> tuple[int, bytes]:
    """Read every checkpoint row for one thread as raw bytes (parameterized)."""
    chunks: list[bytes] = []
    async with database.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                "SELECT checkpoint::text FROM checkpoints WHERE thread_id = %s",
                (thread_id,),
            )
            rows = await cur.fetchall()
            for row in rows:
                if row[0] is not None:
                    chunks.append(str(row[0]).encode("utf-8"))
            for table in ("checkpoint_blobs", "checkpoint_writes"):
                await cur.execute(
                    f"SELECT blob FROM {table} WHERE thread_id = %s",
                    (thread_id,),
                )
                for row in await cur.fetchall():
                    if row[0] is not None:
                        chunks.append(bytes(row[0]))
    return len(chunks), b"\x00".join(chunks)


async def _assert_no_checkpoint_leak(
    database: Database, thread_id: str
) -> None:
    count, payload = await _checkpoint_payloads(database, thread_id)
    assert count > 0, "the real checkpointer must have persisted something"
    for secret in (CONTACT, SECRET_CLUE):
        assert secret.encode("utf-8") not in payload, (
            f"{secret!r} leaked into a checkpoint row"
        )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


async def test_correct_answer_resolves_claim_and_item_and_hides_contact_from_checkpoints(
    database: Database, checkpointer: AsyncPostgresSaver
):
    repo = Repository(
        database,
        FernetCipher(key=Fernet.generate_key().decode("ascii")),
        HashingEmbedding(dimension=1024),
        llm=None,
    )
    settings = Settings(demo_mode=True)
    posted = await _create_found_item(repo, secret_clue=SECRET_CLUE)
    claim = await _create_claim(repo, posted["item_id"])
    mcp = RepoMCP(repo, settings)
    deps = _deps(repo, settings, mcp)
    unlock = UnlockCache()

    state = _initial_state(claim)
    config = _thread_config(claim["claim_id"])
    graph = build_claim_graph(deps, checkpointer, unlock_cache=unlock)

    first = await graph.ainvoke(state, config)

    assert "__interrupt__" in first
    payload = first["__interrupt__"][0].value
    assert payload["question"] == posted["verification_question"]
    assert payload["node"] == "wait_claim_confirmation"
    assert payload["has_secret_clue"] is True
    assert payload["attempt"] == 1
    assert "manual_approve" in payload["allowed_actions"]

    snapshot = await graph.aget_state(config)
    assert snapshot.next == ("wait_claim_confirmation",)
    assert snapshot.values["verification_question"] == posted["verification_question"]
    assert CONTACT not in _dump(snapshot.values)
    assert SECRET_CLUE not in _dump(snapshot.values)

    # A fresh compiled graph bound to the same AsyncPostgresSaver resumes the
    # persisted HITL checkpoint (refresh/new-process recovery).
    rebuilt = build_claim_graph(deps, checkpointer, unlock_cache=unlock)
    final = await rebuilt.ainvoke(Command(resume=CORRECT_ANSWER), config)

    assert "__interrupt__" not in final
    assert final["verification_status"] == "passed"
    assert final["verification_method"] == "keyword"
    assert final["contact_unlocked"] is True
    assert final["retry_count"] == 0
    assert final["answer"] == CORRECT_ANSWER
    assert CONTACT not in _dump(final)
    assert SECRET_CLUE not in _dump(final)

    # Unlocked contact only reaches the in-process cache.
    assert unlock.pop(claim["claim_id"]) == CONTACT
    assert unlock.pop(claim["claim_id"]) is None

    stored_claim = await repo.get_claim(claim["claim_id"])
    assert stored_claim is not None
    assert stored_claim["verification_status"] == "passed"
    assert stored_claim["verification_method"] == "keyword"
    assert stored_claim["retry_count"] == 0
    assert SECRET_CLUE not in _dump(stored_claim)

    detail = await repo.get_item_public_detail(posted["item_id"])
    assert detail is not None
    assert detail["status"] == "resolved"
    assert SECRET_CLUE not in _dump(detail)
    assert CONTACT not in _dump(detail)

    # Verification is side-effecting: the graph disables the client transport
    # retry for this call, and the detail read keeps the default.
    assert mcp.verify_kwargs() == [{"retry_transport": False}]
    assert mcp.verify_calls()[0]["claimant_answer"] == CORRECT_ANSWER

    await _assert_no_checkpoint_leak(database, f"claim:{claim['claim_id']}")


async def test_two_wrong_answers_roll_claim_and_item_back(
    database: Database, checkpointer: AsyncPostgresSaver
):
    repo = Repository(
        database,
        FernetCipher(key=Fernet.generate_key().decode("ascii")),
        HashingEmbedding(dimension=1024),
        llm=None,
    )
    settings = Settings(demo_mode=True)
    posted = await _create_found_item(repo, secret_clue=SECRET_CLUE)
    claim = await _create_claim(repo, posted["item_id"])
    mcp = RepoMCP(repo, settings)
    deps = _deps(repo, settings, mcp)
    unlock = UnlockCache()
    config = _thread_config(claim["claim_id"])

    graph = build_claim_graph(deps, checkpointer, unlock_cache=unlock)
    await graph.ainvoke(_initial_state(claim), config)

    after_first_wrong = await graph.ainvoke(Command(resume=WRONG_ANSWER), config)

    assert "__interrupt__" in after_first_wrong
    retry_payload = after_first_wrong["__interrupt__"][0].value
    assert retry_payload["attempt"] == 2
    expected_retry_question = (
        f"{INCORRECT_ANSWER_MESSAGE}{posted['verification_question']}"
    )
    assert retry_payload["question"] == expected_retry_question
    snapshot = await graph.aget_state(config)
    assert snapshot.values["verification_status"] == "pending"
    assert snapshot.values["retry_count"] == 1
    # The pause checkpoint itself carries the full question shown to the client,
    # so a refresh (GET /threads) can restore it without re-running the node.
    assert snapshot.values["pending_question"] == expected_retry_question
    assert unlock.pop(claim["claim_id"]) is None

    pending_claim = await repo.get_claim(claim["claim_id"])
    assert pending_claim is not None
    assert pending_claim["verification_status"] == "pending"
    assert pending_claim["retry_count"] == 1

    final = await graph.ainvoke(Command(resume=WRONG_ANSWER_2), config)

    assert "__interrupt__" not in final
    assert final["verification_status"] == "rejected"
    assert final["retry_count"] == 2
    assert final["contact_unlocked"] is False
    assert unlock.pop(claim["claim_id"]) is None
    assert CONTACT not in _dump(final)

    rejected_claim = await repo.get_claim(claim["claim_id"])
    assert rejected_claim is not None
    assert rejected_claim["verification_status"] == "rejected"
    assert rejected_claim["retry_count"] == 2

    # The found item is released back into the public matching pool.
    detail = await repo.get_item_public_detail(posted["item_id"])
    assert detail is not None
    assert detail["status"] == "open"
    assert SECRET_CLUE not in _dump(detail)

    await _assert_no_checkpoint_leak(database, f"claim:{claim['claim_id']}")


async def test_no_secret_clue_reinterrupts_without_verify_then_manual_approval_passes(
    database: Database, checkpointer: AsyncPostgresSaver
):
    repo = Repository(
        database,
        FernetCipher(key=Fernet.generate_key().decode("ascii")),
        HashingEmbedding(dimension=1024),
        llm=None,
    )
    settings = Settings(demo_mode=True)
    posted = await _create_found_item(repo, secret_clue=None)
    claim = await _create_claim(repo, posted["item_id"])
    mcp = RepoMCP(repo, settings)
    deps = _deps(repo, settings, mcp)
    unlock = UnlockCache()
    config = _thread_config(claim["claim_id"])
    graph = build_claim_graph(deps, checkpointer, unlock_cache=unlock)

    first = await graph.ainvoke(_initial_state(claim), config)

    assert "__interrupt__" in first
    payload = first["__interrupt__"][0].value
    assert payload["question"] == NO_SECRET_CLUE_MESSAGE
    assert payload["has_secret_clue"] is False
    assert "manual_approve" in payload["allowed_actions"]
    assert posted["verification_question"] is None
    assert PUBLIC_RAW_TEXT not in payload["question"]

    # A normal answer is not sent to the verification tool and consumes no retry.
    after_answer = await graph.ainvoke(Command(resume="普通答案"), config)

    assert "__interrupt__" in after_answer
    assert after_answer["__interrupt__"][0].value["question"] == NO_SECRET_CLUE_MESSAGE
    assert mcp.verify_calls() == []
    snapshot = await graph.aget_state(config)
    assert snapshot.values["retry_count"] == 0
    assert snapshot.values["has_secret_clue"] is False
    assert unlock.pop(claim["claim_id"]) is None

    still_pending = await repo.get_claim(claim["claim_id"])
    assert still_pending is not None
    assert still_pending["verification_status"] == "pending"
    assert still_pending["retry_count"] == 0

    # Demo-mode manual approval is the only way forward for a clue-less item.
    final = await graph.ainvoke(Command(resume={"manual_approve": True}), config)

    assert "__interrupt__" not in final
    assert final["verification_status"] == "passed"
    assert final["verification_method"] == "manual_demo"
    assert final["contact_unlocked"] is True
    assert unlock.pop(claim["claim_id"]) == CONTACT
    assert CONTACT not in _dump(final)

    passed_claim = await repo.get_claim(claim["claim_id"])
    assert passed_claim is not None
    assert passed_claim["verification_status"] == "passed"
    assert passed_claim["verification_method"] == "manual_demo"
    detail = await repo.get_item_public_detail(posted["item_id"])
    assert detail is not None
    assert detail["status"] == "resolved"

    assert mcp.verify_kwargs() == [{"retry_transport": False}]
    await _assert_no_checkpoint_leak(database, f"claim:{claim['claim_id']}")


async def test_missing_item_is_surfaced_as_claim_not_found(
    database: Database, checkpointer: AsyncPostgresSaver
):
    repo = Repository(
        database,
        FernetCipher(key=Fernet.generate_key().decode("ascii")),
        HashingEmbedding(dimension=1024),
        llm=None,
    )
    settings = Settings(demo_mode=True)
    mcp = RepoMCP(repo, settings)
    deps = _deps(repo, settings, mcp)
    config = {"configurable": {"thread_id": f"claim:{uuid.uuid4()}"}}
    graph = build_claim_graph(deps, checkpointer, unlock_cache=UnlockCache())

    with pytest.raises(ClaimNotFound):
        await graph.ainvoke(
            {
                "claim_id": str(uuid.uuid4()),
                "target_item_id": str(uuid.uuid4()),
                "claimant_demo_id": "student_a",
            },
            config,
        )
