"""Integration tests for the standalone streamable-http MCP server and client (TDD).

A real ``MCPServer`` is started as an asyncio task on a free ephemeral port and
driven through ``MCPClient``; the repository underneath is the shared pgserver
``database`` fixture.  Every test gets a clean pair of tables.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import socket
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import pytest
from cryptography.fernet import Fernet

from backend.app.config import Settings
from backend.app.db.crypto import FernetCipher
from backend.app.db.database import Database
from backend.app.db.repository import Repository
from backend.app.mcp_server import (
    MCPClient,
    MCPToolError,
    MCPTransportError,
    create_mcp_server,
)
from backend.app.services.embeddings import HashingEmbedding
from backend.app.services.tokenizer import tokenize, tokens_str

EXPECTED_TOOL_NAMES = {
    "persist_item_post",
    "vector_recall",
    "keyword_recall",
    "get_item_public_detail",
    "verify_and_unlock_claim",
}

CONTACT = "13800138000 / 微信 wxid_cup"
SECRET_CLUE = "水杯底部贴着一只蓝色小熊贴纸"


# ---------------------------------------------------------------------------
# Harness: server task + real client, entered/exited in the test's own task
# ---------------------------------------------------------------------------


@dataclass
class MCPHarness:
    repo: Repository
    cipher: FernetCipher
    embedder: HashingEmbedding
    settings: Settings
    client: MCPClient
    port: int


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


async def _wait_for_port(
    port: int, server_task: asyncio.Task, timeout: float = 10.0
) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if server_task.done():
            pytest.fail(
                "MCP server task exited before accepting connections: "
                f"{server_task.exception()!r}"
            )
        try:
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
        except OSError:
            await asyncio.sleep(0.05)
            continue
        writer.close()
        with contextlib.suppress(Exception):
            await writer.wait_closed()
        return
    raise AssertionError(
        f"MCP server did not listen on port {port} within {timeout:.1f}s"
    )


@asynccontextmanager
async def _run_mcp_harness(database: Database, *, demo_mode: bool = True):
    settings = Settings(demo_mode=demo_mode)
    cipher = FernetCipher(key=Fernet.generate_key().decode("ascii"))
    embedder = HashingEmbedding(dimension=1024)
    repo = Repository(database, cipher, embedder)
    server = create_mcp_server(repo, settings)

    port = _free_port()
    server_task = asyncio.create_task(
        server.run_streamable_http_async(
            host="127.0.0.1", port=port, streamable_http_path="/mcp"
        )
    )
    client = MCPClient(f"http://127.0.0.1:{port}/mcp", timeout=30.0)
    try:
        await _wait_for_port(port, server_task)
        await client.connect(retries=20, delay=0.05)
        yield MCPHarness(
            repo=repo,
            cipher=cipher,
            embedder=embedder,
            settings=settings,
            client=client,
            port=port,
        )
    finally:
        await client.close()
        server_task.cancel()
        with contextlib.suppress(asyncio.CancelledError, ExceptionGroup):
            await server_task


@pytest.fixture(autouse=True)
async def clean_tables(database: Database):
    async with database.connection() as conn:
        await conn.execute("TRUNCATE TABLE match_claims, items")
    yield


@pytest.fixture
def mcp_harness(database: Database):
    """Factory so a test can pick demo_mode and keeps lifecycle in its own task."""

    def factory(*, demo_mode: bool = True):
        return _run_mcp_harness(database, demo_mode=demo_mode)

    return factory


async def _persist(harness: MCPHarness, **overrides) -> dict:
    arguments = {
        "post_type": "found",
        "raw_text": "捡到一个蓝色保温杯",
        "attrs": {"category": "生活用品", "color": "蓝色"},
        "contact_info": "contact-default",
    }
    arguments.update(overrides)
    return await harness.client.call_tool("persist_item_post", arguments)


# ---------------------------------------------------------------------------
# Tools contract
# ---------------------------------------------------------------------------


async def test_server_exposes_exactly_five_tools(mcp_harness):
    async with mcp_harness() as harness:
        names = await harness.client.list_tools()
        assert isinstance(names, list)
        assert len(names) == 5
        assert set(names) == EXPECTED_TOOL_NAMES


async def test_persist_found_with_clue_public_detail_hides_secret_and_contact(
    mcp_harness,
):
    async with mcp_harness() as harness:
        posted = await _persist(
            harness,
            raw_text="捡到一个蓝色保温杯",
            contact_info=CONTACT,
            secret_clue=SECRET_CLUE,
            owner_demo_id="finder_a",
        )
        assert set(posted) == {
            "item_id",
            "verification_question",
            "has_secret_clue",
            "search_summary",
        }
        assert posted["has_secret_clue"] is True
        question = posted["verification_question"]
        assert isinstance(question, str) and question
        # The question must never echo the clue (text or tokens).
        assert SECRET_CLUE not in question
        assert set(tokenize(question)) & set(tokenize(SECRET_CLUE)) == set()

        detail = await harness.client.call_tool(
            "get_item_public_detail", {"item_id": posted["item_id"]}
        )
        assert detail["id"] == posted["item_id"]
        assert detail["post_type"] == "found"
        assert detail["status"] == "open"
        assert detail["has_secret_clue"] is True
        assert detail["verification_question"] == question
        assert "secret_clue" not in detail
        assert "contact_info" not in detail
        assert "contact_info_enc" not in detail
        dumped = json.dumps(detail, ensure_ascii=False, default=str)
        assert SECRET_CLUE not in dumped
        assert CONTACT not in dumped
        assert "wxid_cup" not in dumped


async def test_persist_accepts_visual_caption_and_stores_it_in_attrs(mcp_harness):
    caption = "白色耳机盒，盒盖边缘有一道浅划痕，贴着一颗星星贴纸"
    async with mcp_harness() as harness:
        posted = await _persist(
            harness,
            raw_text="捡到白色耳机",
            attrs={"category": "电子数码", "color": "白色"},
            visual_caption=caption,
        )
        assert caption in posted["search_summary"]

        detail = await harness.client.call_tool(
            "get_item_public_detail", {"item_id": posted["item_id"]}
        )
        assert detail["structured_attrs"]["visual_caption"] == caption
        assert detail["structured_attrs"]["category"] == "电子数码"
        assert detail["structured_attrs"]["color"] == "白色"


async def test_persist_accepts_a_trusted_demo_image(mcp_harness):
    demo_image = "data/demo_images/item_01.png"
    async with mcp_harness() as harness:
        posted = await _persist(harness, image_path=demo_image)
        detail = await harness.client.call_tool(
            "get_item_public_detail", {"item_id": posted["item_id"]}
        )
        assert detail["image_path"] == demo_image


async def test_persist_rejects_non_upload_image_paths(mcp_harness):
    async with mcp_harness() as harness:
        for bad in (
            "/proc/self/environ",
            "C:/Windows/System32/config/SAM",
            f"uploads/../{uuid.uuid4().hex}.png",
            "uploads/not-a-hex-name.png",
            f"other-dir/{uuid.uuid4().hex}.png",
        ):
            with pytest.raises(MCPToolError, match="image_path"):
                await _persist(harness, image_path=bad)
        assert await harness.repo.list_public_items() == []

        # An actual upload produced by the API shape is still accepted.
        upload_dir = Path(harness.settings.upload_dir)
        upload_dir.mkdir(parents=True, exist_ok=True)
        filename = f"{uuid.uuid4().hex}.png"
        valid = upload_dir / filename
        valid.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 8)
        try:
            expected_image_path = f"{harness.settings.upload_dir}/{filename}"
            posted = await _persist(harness, image_path=expected_image_path)
            detail = await harness.client.call_tool(
                "get_item_public_detail", {"item_id": posted["item_id"]}
            )
            assert detail["image_path"] == expected_image_path
        finally:
            valid.unlink(missing_ok=True)


async def test_persist_same_item_id_twice_is_idempotent(
    mcp_harness, database: Database
):
    item_id = str(uuid.uuid4())
    async with mcp_harness() as harness:
        first = await _persist(
            harness,
            item_id=item_id,
            raw_text="第一次：蓝色保温杯",
            secret_clue=SECRET_CLUE,
        )
        second = await _persist(
            harness,
            item_id=item_id,
            raw_text="第二次：完全不同的描述",
            secret_clue="另一条暗语",
        )

        assert first["item_id"] == second["item_id"] == item_id
        # Replay returns the committed row's public summary, never a duplicate.
        assert second == first
        async with database.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute("SELECT count(*) FROM items WHERE id = %s", (item_id,))
                row = await cur.fetchone()
        assert int(row[0]) == 1


@pytest.mark.parametrize("empty_clue", [None, "", "   "])
async def test_persist_without_clue_has_no_question(mcp_harness, empty_clue):
    async with mcp_harness() as harness:
        posted = await _persist(
            harness,
            raw_text="捡到一把黑色雨伞",
            contact_info="contact-no-clue",
            secret_clue=empty_clue,
        )
        assert posted["has_secret_clue"] is False
        assert posted["verification_question"] is None

        detail = await harness.client.call_tool(
            "get_item_public_detail", {"item_id": posted["item_id"]}
        )
        assert detail["has_secret_clue"] is False
        assert detail["verification_question"] is None
        dumped = json.dumps(detail, ensure_ascii=False, default=str)
        assert "contact-no-clue" not in dumped
        assert "secret_clue" not in detail


async def test_recall_returns_lists_and_excludes_self_and_opposite(mcp_harness):
    async with mcp_harness() as harness:
        cup = await _persist(
            harness,
            raw_text="捡到蓝色保温杯，在图书馆",
            attrs={
                "category": "生活用品",
                "color": "蓝色",
                "distinctive_features": "杯底有贴纸",
                "location_norm": "图书馆",
            },
            contact_info="c-cup",
        )
        umbrella = await _persist(
            harness,
            raw_text="捡到黑色雨伞，在教学楼A栋",
            attrs={"category": "雨具", "color": "黑色"},
            contact_info="c-umbrella",
        )
        lost = await _persist(
            harness,
            post_type="lost",
            raw_text="丢失蓝色保温杯",
            attrs={"category": "生活用品", "color": "蓝色"},
            contact_info="c-lost",
        )

        query_vector = await harness.embedder.embed_one("蓝色保温杯 图书馆")

        vector_rows = await harness.client.call_tool(
            "vector_recall",
            {
                "target_post_type": "found",
                "query_vector": query_vector,
                "top_k": 5,
            },
        )
        assert isinstance(vector_rows, list)
        assert {row["id"] for row in vector_rows} == {
            cup["item_id"],
            umbrella["item_id"],
        }
        assert lost["item_id"] not in {row["id"] for row in vector_rows}

        vector_excluded = await harness.client.call_tool(
            "vector_recall",
            {
                "target_post_type": "found",
                "query_vector": query_vector,
                "exclude_id": cup["item_id"],
                "top_k": 5,
            },
        )
        assert isinstance(vector_excluded, list)
        assert cup["item_id"] not in {row["id"] for row in vector_excluded}
        assert umbrella["item_id"] in {row["id"] for row in vector_excluded}

        keyword_rows = await harness.client.call_tool(
            "keyword_recall",
            {
                "target_post_type": "found",
                "tokens_str": tokens_str("蓝色保温杯"),
                "top_k": 5,
            },
        )
        assert isinstance(keyword_rows, list)
        assert [row["id"] for row in keyword_rows] == [cup["item_id"]]

        keyword_excluded = await harness.client.call_tool(
            "keyword_recall",
            {
                "target_post_type": "found",
                "tokens_str": tokens_str("蓝色保温杯"),
                "exclude_id": cup["item_id"],
                "top_k": 5,
            },
        )
        assert keyword_excluded == []


# ---------------------------------------------------------------------------
# Verification over MCP
# ---------------------------------------------------------------------------


async def test_verify_wrong_then_correct_and_repeat_does_not_reunlock(mcp_harness):
    async with mcp_harness() as harness:
        posted = await _persist(
            harness,
            raw_text="捡到蓝色保温杯",
            contact_info=CONTACT,
            secret_clue=SECRET_CLUE,
        )
        claim = await harness.repo.create_claim(
            target_item_id=posted["item_id"], claimant_demo_id="student_a"
        )

        wrong = await harness.client.call_tool(
            "verify_and_unlock_claim",
            {"claim_id": claim["claim_id"], "claimant_answer": "黑色雨伞"},
        )
        # Task 3's contract: the first wrong answer is retry 1 and stays
        # pending; final rejection happens on the second wrong answer.
        assert wrong["passed"] is False
        assert wrong["verification_status"] == "pending"
        assert wrong["retry_count"] == 1
        assert wrong["contact_info"] is None
        assert CONTACT not in json.dumps(wrong, ensure_ascii=False, default=str)
        assert SECRET_CLUE not in json.dumps(wrong, ensure_ascii=False, default=str)

        correct = await harness.client.call_tool(
            "verify_and_unlock_claim",
            {"claim_id": claim["claim_id"], "claimant_answer": SECRET_CLUE},
        )
        assert correct["passed"] is True
        assert correct["verification_status"] == "passed"
        assert correct["verification_method"] in {"exact", "keyword"}
        assert correct["contact_info"] == CONTACT
        assert CONTACT in json.dumps(correct, ensure_ascii=False, default=str)

        repeat = await harness.client.call_tool(
            "verify_and_unlock_claim",
            {"claim_id": claim["claim_id"], "claimant_answer": SECRET_CLUE},
        )
        assert repeat["passed"] is False
        assert repeat["contact_info"] is None
        assert repeat["reason"]
        assert CONTACT not in json.dumps(repeat, ensure_ascii=False, default=str)


async def test_manual_approve_is_mcp_error_when_demo_mode_disabled(mcp_harness):
    async with mcp_harness(demo_mode=False) as harness:
        posted = await _persist(harness, raw_text="捡到一把黑色雨伞")
        claim = await harness.repo.create_claim(
            target_item_id=posted["item_id"], claimant_demo_id="student_a"
        )

        with pytest.raises(MCPToolError):
            # demo_mode is a server setting: a client cannot smuggle it in.
            await harness.client.call_tool(
                "verify_and_unlock_claim",
                {
                    "claim_id": claim["claim_id"],
                    "claimant_answer": "",
                    "manual_approve": True,
                    "demo_mode": True,
                },
            )

        stored = await harness.repo.get_claim(claim["claim_id"])
        assert stored is not None
        assert stored["verification_status"] == "pending"
        assert stored["retry_count"] == 0


# ---------------------------------------------------------------------------
# Client lifecycle
# ---------------------------------------------------------------------------


async def test_connect_is_idempotent_and_works_after_close(mcp_harness):
    async with mcp_harness() as harness:
        posted = await _persist(harness, raw_text="捡到蓝色保温杯")
        # connect() twice keeps the original persistent session.
        await harness.client.connect(retries=5, delay=0.05)
        detail = await harness.client.call_tool(
            "get_item_public_detail", {"item_id": posted["item_id"]}
        )
        assert detail["id"] == posted["item_id"]

        await harness.client.close()
        await harness.client.connect(retries=5, delay=0.05)
        detail_again = await harness.client.call_tool(
            "get_item_public_detail", {"item_id": posted["item_id"]}
        )
        assert detail_again["id"] == posted["item_id"]


async def test_connect_call_and_close_from_different_tasks(mcp_harness):
    """Enter, use and exit the MCP session from three separate tasks."""
    async with mcp_harness() as harness:
        posted = await _persist(harness, raw_text="捡到蓝色保温杯")

        # A second client so this test controls its own lifecycle end to end.
        client = MCPClient(
            f"http://127.0.0.1:{harness.port}/mcp", timeout=30.0
        )
        # Task A: connect (the owner task enters all AnyIO cancel scopes).
        await asyncio.create_task(client.connect(retries=20, delay=0.05))
        owner_task = client._owner.task
        assert owner_task is not None and not owner_task.done()
        assert client.connected is True

        # Task B: consume the session.
        detail = await asyncio.create_task(
            client.call_tool(
                "get_item_public_detail", {"item_id": posted["item_id"]}
            )
        )
        assert detail["id"] == posted["item_id"]

        # Task C: shut everything down; no cross-task cancel-scope error and
        # no owner task left behind.
        await asyncio.create_task(client.close())
        assert client._owner is None
        assert client.connected is False
        assert owner_task.done()
        assert owner_task.cancelled() is False


async def test_tool_error_does_not_reconnect(mcp_harness):
    """An ``is_error`` result is a well-formed response, not a transport failure."""
    async with mcp_harness(demo_mode=False) as harness:
        posted = await _persist(harness, raw_text="捡到一把黑色雨伞")
        claim = await harness.repo.create_claim(
            target_item_id=posted["item_id"], claimant_demo_id="student_a"
        )
        owner = harness.client._owner
        assert owner is not None
        session_before = owner.session

        with pytest.raises(MCPToolError):
            await harness.client.call_tool(
                "verify_and_unlock_claim",
                {
                    "claim_id": claim["claim_id"],
                    "claimant_answer": "",
                    "manual_approve": True,
                },
            )

        # Same owner task, same session: no close/reopen happened.
        assert harness.client.connected is True
        assert harness.client._owner is owner
        assert owner.session is session_before

        detail = await harness.client.call_tool(
            "get_item_public_detail", {"item_id": posted["item_id"]}
        )
        assert detail["id"] == posted["item_id"]


async def test_call_tool_can_disable_the_owner_task_transport_retry(mcp_harness):
    """``retry_transport=False`` must not reconnect/retry after a transport error."""
    async with mcp_harness() as harness:
        posted = await _persist(harness, raw_text="捡到蓝色保温杯")
        owner = harness.client._owner
        assert owner is not None and owner.session is not None
        real_session = owner.session

        class _TransportFailureSession:
            """The next call raises a transport error (simulated outage)."""

            def __init__(self) -> None:
                self.calls = 0

            async def call_tool(self, name: str, arguments: dict) -> None:  # noqa: ARG002
                self.calls += 1
                raise MCPTransportError("simulated transport outage")

        # retry_transport=False: surface the error after exactly one attempt and
        # keep the existing owner session (no close/reopen).
        failing = _TransportFailureSession()
        owner.session = failing
        with pytest.raises(MCPTransportError, match="simulated transport outage"):
            await harness.client.call_tool(
                "get_item_public_detail",
                {"item_id": posted["item_id"]},
                retry_transport=False,
            )
        assert failing.calls == 1
        assert owner.session is failing
        assert owner.session is not real_session

        # The default (retry_transport=True) reconnects once and completes the
        # same call against a freshly opened real session.
        reopened = _TransportFailureSession()
        owner.session = reopened
        detail = await harness.client.call_tool(
            "get_item_public_detail", {"item_id": posted["item_id"]}
        )
        assert detail["id"] == posted["item_id"]
        assert reopened.calls == 1
        assert owner.session is not reopened
        assert owner.session is not real_session
