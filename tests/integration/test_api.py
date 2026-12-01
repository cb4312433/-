"""Integration tests for the FastAPI asynchronous gateway (Task 8, TDD).

A real streamable-http MCP server runs as an asyncio task on a free ephemeral
port against the shared pgserver ``database``; the API app is built with
``create_app(settings, database=database)`` and its lifespan is entered manually
(no ``TestClient`` magic), then driven with
``httpx.AsyncClient(transport=ASGITransport(app))``.  SSE bodies are parsed line
by line.  No mocks: repository, MCP transport and LangGraph checkpointer are all
real.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import re
import socket
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from cryptography.fernet import Fernet
from httpx import ASGITransport, AsyncClient

from backend.app.api import create_app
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

CONTACT = "13800138000 / 微信 wxid_cup"
CLUE = "水杯底部贴着一只蓝色小熊贴纸"
CORRECT_ANSWER = "水杯底部贴着小熊贴纸"
WRONG_ANSWER = "黑色雨伞"
FERNET_KEY = Fernet.generate_key().decode("ascii")

PUBLIC_ATTRS = {
    "category": "生活用品",
    "color": "蓝色",
    "location_norm": "教学楼B栋-3楼",
}
PUBLIC_RAW_TEXT = "捡到一个蓝色保温杯，在教学楼B栋-3楼"

# Post text with a missing key field (color) -> Graph A interrupts.
CLARIFY_TEXT = "我的耳机丢在教学楼B栋-3楼了"


# ---------------------------------------------------------------------------
# Harness: real MCP server task + real app lifespan + ASGI client
# ---------------------------------------------------------------------------


@dataclass
class ApiHarness:
    settings: Settings
    app: Any
    http: AsyncClient
    seed: MCPClient
    repo: Repository
    database: Database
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
async def _run_api_harness(
    database: Database, database_url: str, tmp_path: Path, *, demo_mode: bool = True
):
    port = _free_port()
    settings = Settings(
        demo_mode=demo_mode,
        database_url=database_url,
        mcp_url=f"http://127.0.0.1:{port}/mcp",
        fernet_key=FERNET_KEY,
        upload_dir="uploads",
        trace_log_path=str(tmp_path / "traces.jsonl"),
    )
    repo = Repository(
        database, FernetCipher(key=FERNET_KEY), HashingEmbedding(dimension=1024)
    )
    server = create_mcp_server(repo, settings)
    server_task = asyncio.create_task(
        server.run_streamable_http_async(
            host="127.0.0.1", port=port, streamable_http_path="/mcp"
        )
    )
    seed = MCPClient(f"http://127.0.0.1:{port}/mcp", timeout=30.0)
    app = create_app(settings, database=database)
    try:
        await _wait_for_port(port, server_task)
        await seed.connect(retries=20, delay=0.05)
        async with app.router.lifespan_context(app):
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as http:
                yield ApiHarness(
                    settings=settings,
                    app=app,
                    http=http,
                    seed=seed,
                    repo=repo,
                    database=database,
                    port=port,
                )
    finally:
        await seed.close()
        server_task.cancel()
        with contextlib.suppress(asyncio.CancelledError, ExceptionGroup):
            await server_task


@pytest.fixture(autouse=True)
async def clean_business_tables(database: Database):
    async with database.connection() as conn:
        await conn.execute("TRUNCATE TABLE match_claims, items")
    yield


@pytest.fixture
def api_harness(database: Database, database_url: str, tmp_path: Path):
    """Factory so a test can pick ``demo_mode``; lifecycle stays in the test task."""

    def factory(*, demo_mode: bool = True):
        return _run_api_harness(
            database, database_url, tmp_path, demo_mode=demo_mode
        )

    return factory


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _parse_sse(text: str) -> list[dict[str, Any]]:
    """Parse ``event:``/``data:`` blocks; ignore comments and blank data."""
    events: list[dict[str, Any]] = []
    event_name: str | None = None
    data_lines: list[str] = []
    for raw in text.splitlines():
        if raw.startswith("event:"):
            event_name = raw[len("event:") :].strip()
        elif raw.startswith("data:"):
            data_lines.append(raw[len("data:") :].strip())
        elif not raw.strip():
            if event_name is not None:
                payload = "\n".join(data_lines)
                events.append(
                    {
                        "event": event_name,
                        "data": json.loads(payload) if payload else None,
                    }
                )
            event_name = None
            data_lines = []
    if event_name is not None:  # tolerate a body without the trailing blank line
        payload = "\n".join(data_lines)
        events.append(
            {"event": event_name, "data": json.loads(payload) if payload else None}
        )
    return events


async def _post_sse(harness: ApiHarness, payload: dict[str, Any]) -> list[dict]:
    response = await harness.http.post("/posts", json=payload)
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["x-accel-buffering"] == "no"
    return _parse_sse(response.text)


async def _resume_sse(
    harness: ApiHarness, thread_id: str, payload: dict[str, Any]
) -> list[dict]:
    response = await harness.http.post(
        f"/threads/{thread_id}/resume", json=payload
    )
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["x-accel-buffering"] == "no"
    return _parse_sse(response.text)


def _event(events: list[dict], name: str) -> dict[str, Any] | None:
    for event in events:
        if event["event"] == name:
            return event["data"]
    return None


def _node_names(events: list[dict]) -> list[str]:
    return [
        str(event["data"]["node"])
        for event in events
        if event["event"] == "node"
    ]


async def _seed_found(harness: ApiHarness, *, clue: str | None) -> dict[str, Any]:
    arguments: dict[str, Any] = {
        "post_type": "found",
        "raw_text": PUBLIC_RAW_TEXT,
        "attrs": dict(PUBLIC_ATTRS),
        "contact_info": CONTACT,
        "owner_demo_id": "finder_a",
    }
    if clue is not None:
        arguments["secret_clue"] = clue
    result = await harness.seed.call_tool("persist_item_post", arguments)
    assert isinstance(result, dict) and result.get("item_id")
    return result


async def _claim_count(database: Database, target_item_id: str) -> int:
    async with database.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                "SELECT count(*) FROM match_claims WHERE target_item_id = %s",
                (target_item_id,),
            )
            row = await cur.fetchone()
    return int(row[0])


async def _thread_state(harness: ApiHarness, thread_id: str) -> dict[str, Any]:
    response = await harness.http.get(f"/threads/{thread_id}")
    assert response.status_code == 200, response.text
    return response.json()


async def _snapshot_values(
    harness: ApiHarness, graph_name: str, thread_id: str
) -> dict[str, Any]:
    graph = getattr(harness.app.state, graph_name)
    snapshot = await graph.aget_state({"configurable": {"thread_id": thread_id}})
    return dict(snapshot.values)


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


async def test_health_reports_modes_and_mcp(api_harness):
    async with api_harness() as harness:
        response = await harness.http.get("/health")
        assert response.status_code == 200
        body = response.json()
        assert set(body) == {
            "status",
            "demo_mode",
            "text_llm",
            "vision_llm",
            "mcp",
        }
        assert body["status"] == "ok"
        assert body["demo_mode"] is True
        assert body["text_llm"] == "mock"
        assert body["vision_llm"] == "disabled"
        assert body["mcp"] == "connected"
        # No secrets/keys leak through the health payload.
        assert "fernet" not in _dump(body).lower()
        assert CLUE not in _dump(body)
        assert CONTACT not in _dump(body)


async def test_m0_extract_endpoint_keeps_working_through_create_app(api_harness):
    async with api_harness() as harness:
        response = await harness.http.post(
            "/agent/extract",
            json={"text": "我的黑色AirPods Pro 掉在教学楼B栋-3楼"},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["method"] == "rule"
        assert body["raw_text"] == "我的黑色AirPods Pro 掉在教学楼B栋-3楼"


async def test_post_missing_color_interrupts_and_resume_finishes_with_matches(api_harness):
    async with api_harness() as harness:
        await _seed_found(harness, clue=CLUE)

        events = await _post_sse(
            harness,
            {
                "post_type": "lost",
                "raw_text": CLARIFY_TEXT,
                "contact_info": CONTACT,
                "secret_clue": CLUE,
                "demo_user_id": "student_a",
            },
        )
        start = _event(events, "start")
        assert start is not None and start["thread_id"].startswith("post:student_a:")
        thread_id = start["thread_id"]
        assert CONTACT not in _dump(events)
        assert CLUE not in _dump(events)

        interrupt = _event(events, "interrupt")
        assert interrupt is not None
        assert interrupt["thread_id"] == thread_id
        assert interrupt["node"] == "ask_clarification"
        assert interrupt["question"] == "请问它是什么颜色？"
        assert interrupt["allowed_actions"] == ["resume"]

        state = await _thread_state(harness, thread_id)
        assert state["status"] == "interrupted"
        assert state["node"] == "ask_clarification"
        assert state["question"] == "请问它是什么颜色？"
        assert state["allowed_actions"] == ["resume"]
        assert "extract_attributes" in _node_names(events)

        resumed = await _resume_sse(harness, thread_id, {"answer": "黑色"})
        assert "persist_item" in _node_names(resumed)
        done = _event(resumed, "done")
        assert done is not None
        assert done["thread_id"] == thread_id
        assert done["status"] == "completed"
        assert done["item_id"]
        matches = done["matches"]
        assert isinstance(matches, list) and matches, "done must carry ordered matches"
        scores = [float(match["score"]) for match in matches]
        assert scores == sorted(scores, reverse=True)
        assert all(match["item_id"] for match in matches)
        assert CLUE not in _dump(resumed)
        assert CONTACT not in _dump(resumed)

        state = await _thread_state(harness, thread_id)
        assert state["status"] == "completed"
        assert state["question"] is None
        assert state["allowed_actions"] == []

        values = await _snapshot_values(harness, "post_graph", thread_id)
        assert values.get("current_item_id") == done["item_id"]
        assert CONTACT not in _dump(values)
        assert CLUE not in _dump(values)

        # The persisted post is publicly listed without its staged secrets.
        response = await harness.http.get("/items", params={"post_type": "lost"})
        assert response.status_code == 200
        listing = response.json()
        assert CLUE not in _dump(listing)
        assert CONTACT not in _dump(listing)


async def test_items_listing_and_detail_never_expose_secrets(api_harness):
    async with api_harness() as harness:
        events = await _post_sse(
            harness,
            {
                "post_type": "found",
                "raw_text": PUBLIC_RAW_TEXT,
                "contact_info": CONTACT,
                "secret_clue": CLUE,
                "demo_user_id": "finder_a",
            },
        )
        assert _event(events, "interrupt") is None
        done = _event(events, "done")
        assert done is not None and done["item_id"]
        item_id = done["item_id"]
        assert CLUE not in _dump(events)
        assert CONTACT not in _dump(events)

        response = await harness.http.get(
            "/items", params={"post_type": "found", "status": "open", "limit": 10}
        )
        assert response.status_code == 200
        listing = response.json()
        assert any(item["id"] == item_id for item in listing)
        entry = next(item for item in listing if item["id"] == item_id)
        assert entry["post_type"] == "found"
        assert entry["status"] == "open"
        assert entry["has_secret_clue"] is True
        assert entry["verification_question"]
        assert "secret_clue" not in entry
        assert "contact_info" not in entry
        assert "contact_info_enc" not in entry
        assert CLUE not in _dump(listing)
        assert CONTACT not in _dump(listing)

        response = await harness.http.get(f"/items/{item_id}")
        assert response.status_code == 200
        detail = response.json()
        assert detail["id"] == item_id
        assert detail["has_secret_clue"] is True
        assert "secret_clue" not in detail
        assert "contact_info" not in detail
        assert CLUE not in _dump(detail)
        assert CONTACT not in _dump(detail)

        response = await harness.http.get(f"/items/{uuid.uuid4()}")
        assert response.status_code == 404


async def test_concurrent_claims_one_passes_and_one_conflicts(api_harness):
    async with api_harness() as harness:
        posted = await _seed_found(harness, clue=CLUE)

        responses = await asyncio.gather(
            *[
                harness.http.post(
                    "/claims",
                    json={
                        "target_item_id": posted["item_id"],
                        "claimant_demo_id": f"student_{index}",
                    },
                )
                for index in range(2)
            ]
        )
        codes = sorted(response.status_code for response in responses)
        assert codes == [200, 409], [
            (response.status_code, response.text) for response in responses
        ]

        won = next(response for response in responses if response.status_code == 200)
        lost = next(response for response in responses if response.status_code == 409)
        body = won.json()
        assert body["claim_id"]
        assert body["thread_id"] == f"claim:{body['claim_id']}"
        assert body["status"] == "interrupted"
        assert body["has_secret_clue"] is True
        assert body["verification_question"] == posted["verification_question"]
        assert body["allowed_actions"] == ["resume", "manual_approve"]
        assert CLUE not in _dump(body)
        assert CONTACT not in _dump(body)
        assert "detail" in lost.json()

        thread = await _thread_state(harness, body["thread_id"])
        assert thread["status"] == "interrupted"
        assert thread["node"] == "wait_claim_confirmation"
        assert thread["question"] == posted["verification_question"]
        assert thread["claim_id"] == body["claim_id"]
        assert thread["has_secret_clue"] is True
        assert thread["allowed_actions"] == ["resume", "manual_approve"]


class _FailingClaimGraph:
    """Claim graph stub whose start always fails (compensation regression)."""

    async def ainvoke(self, *args: Any, **kwargs: Any) -> None:
        raise RuntimeError("claim graph failed to start")


async def test_claim_graph_start_failure_rolls_back_claim_and_reopens_item(api_harness):
    async with api_harness() as harness:
        posted = await _seed_found(harness, clue=CLUE)
        gateway = harness.app.state.gateway
        original_graph = gateway.claim_graph
        gateway.claim_graph = _FailingClaimGraph()
        try:
            response = await harness.http.post(
                "/claims",
                json={
                    "target_item_id": posted["item_id"],
                    "claimant_demo_id": "student_a",
                },
            )
            assert response.status_code == 500, response.text
            assert response.headers["content-type"].startswith("application/json")
            body = response.json()
            assert body["claim_id"]
            assert body["status"] == "rejected"
            assert "claim graph failed" in body["detail"]
            assert CONTACT not in response.text
            assert CLUE not in response.text
        finally:
            gateway.claim_graph = original_graph

        # No stuck pending_claim: the item is claimable again immediately.
        detail = await harness.http.get(f"/items/{posted['item_id']}")
        assert detail.status_code == 200
        assert detail.json()["status"] == "open"

        async with harness.database.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    SELECT verification_status::text
                    FROM match_claims
                    WHERE target_item_id = %s
                    """,
                    (posted["item_id"],),
                )
                statuses = [str(row[0]) for row in await cur.fetchall()]
        assert statuses == ["rejected"]

        # A retry now starts a fresh claim instead of returning 409.
        retried = await harness.http.post(
            "/claims",
            json={
                "target_item_id": posted["item_id"],
                "claimant_demo_id": "student_b",
            },
        )
        assert retried.status_code == 200, retried.text
        assert retried.json()["status"] == "interrupted"


async def test_lifespan_checkpointer_uses_injected_database_url(database, tmp_path):
    """An injected DB must drive the checkpointer pool, not settings.database_url."""
    settings = Settings(
        database_url="postgresql://never:never@127.0.0.1:1/campus_never",
        mcp_url="http://127.0.0.1:1/mcp",
        fernet_key=FERNET_KEY,
        upload_dir="uploads",
        trace_log_path=str(tmp_path / "traces.jsonl"),
    )
    app = create_app(
        settings, database=database, mcp_client=SimpleNamespace(connected=False)
    )
    async with app.router.lifespan_context(app):
        pool = app.state.checkpointer_pool
        assert database.url in str(pool.conninfo)
        assert "campus_never" not in str(pool.conninfo)
    assert app.state.gateway is None


async def test_unknown_threads_return_404(api_harness):
    async with api_harness() as harness:
        for thread_id in (
            f"post:demo:{uuid.uuid4().hex[:8]}",
            f"claim:{uuid.uuid4()}",
            "not-a-thread",
        ):
            response = await harness.http.get(f"/threads/{thread_id}")
            assert response.status_code == 404, response.text


async def test_uploads_accept_images_and_reject_bad_type_and_size(api_harness):
    async with api_harness() as harness:
        payload = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
        response = await harness.http.post(
            "/uploads", files={"file": ("photo.png", payload, "image/png")}
        )
        assert response.status_code == 200, response.text
        body = response.json()
        image_path = body["image_path"]
        assert re.fullmatch(r"uploads/[0-9a-f]{32}\.png", image_path), image_path
        saved = Path(image_path)
        assert saved.is_file()
        assert saved.read_bytes() == payload
        saved.unlink()

        response = await harness.http.post(
            "/uploads", files={"file": ("notes.txt", b"hello", "text/plain")}
        )
        assert response.status_code == 415

        from backend.app.api import routes as api_routes

        too_big = b"\x00" * (api_routes.MAX_UPLOAD_BYTES + 1)
        response = await harness.http.post(
            "/uploads", files={"file": ("big.png", too_big, "image/png")}
        )
        assert response.status_code == 413


async def test_claim_without_secret_clue_non_demo_is_422_and_creates_no_claim(api_harness):
    async with api_harness(demo_mode=False) as harness:
        posted = await _seed_found(harness, clue=None)
        assert posted["has_secret_clue"] is False

        response = await harness.http.post(
            "/claims",
            json={"target_item_id": posted["item_id"], "claimant_demo_id": "student_a"},
        )
        assert response.status_code == 422, response.text
        assert await _claim_count(harness.database, posted["item_id"]) == 0

        # The item must remain claimable (no permanently pending claim).
        detail = await harness.http.get(f"/items/{posted['item_id']}")
        assert detail.status_code == 200
        assert detail.json()["status"] == "open"


async def test_manual_approve_non_demo_is_403_before_the_graph(api_harness):
    async with api_harness(demo_mode=False) as harness:
        posted = await _seed_found(harness, clue=CLUE)
        response = await harness.http.post(
            "/claims",
            json={"target_item_id": posted["item_id"], "claimant_demo_id": "student_a"},
        )
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["allowed_actions"] == ["resume"]

        response = await harness.http.post(
            f"/threads/{body['thread_id']}/resume",
            json={"answer": "", "manual_approve": True},
        )
        assert response.status_code == 403, response.text

        thread = await _thread_state(harness, body["thread_id"])
        assert thread["status"] == "interrupted"
        assert thread["question"] == posted["verification_question"]

        async with harness.database.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    "SELECT verification_status::text, retry_count "
                    "FROM match_claims WHERE target_item_id = %s",
                    (posted["item_id"],),
                )
                row = await cur.fetchone()
        assert row is not None
        assert row[0] == "pending"
        assert int(row[1]) == 0


async def test_claim_wrong_then_right_returns_contact_only_in_done(api_harness):
    async with api_harness() as harness:
        from backend.app.graphs.claim_graph import INCORRECT_ANSWER_MESSAGE

        posted = await _seed_found(harness, clue=CLUE)
        response = await harness.http.post(
            "/claims",
            json={"target_item_id": posted["item_id"], "claimant_demo_id": "student_a"},
        )
        assert response.status_code == 200, response.text
        claim = response.json()
        thread_id = claim["thread_id"]
        assert claim["verification_question"] == posted["verification_question"]

        thread = await _thread_state(harness, thread_id)
        assert thread["status"] == "interrupted"
        assert thread["question"] == posted["verification_question"]

        wrong = await _resume_sse(harness, thread_id, {"answer": WRONG_ANSWER})
        interrupt = _event(wrong, "interrupt")
        assert interrupt is not None
        assert interrupt["node"] == "wait_claim_confirmation"
        expected_retry = f"{INCORRECT_ANSWER_MESSAGE}{posted['verification_question']}"
        assert interrupt["question"] == expected_retry
        assert interrupt["allowed_actions"] == ["resume", "manual_approve"]
        assert CONTACT not in _dump(wrong)
        assert CLUE not in _dump(wrong)

        thread = await _thread_state(harness, thread_id)
        assert thread["status"] == "interrupted"
        assert thread["question"] == expected_retry

        right = await _resume_sse(harness, thread_id, {"answer": CORRECT_ANSWER})
        done = _event(right, "done")
        assert done is not None
        assert done["thread_id"] == thread_id
        assert done["status"] == "passed"
        assert done["contact_info"] == CONTACT
        assert CLUE not in _dump(right)
        # Contact must not appear anywhere except the single done event.
        assert _dump(right).count(CONTACT) == 1

        thread = await _thread_state(harness, thread_id)
        assert thread["status"] == "completed"
        assert thread["node"] == "verify_claim"
        assert thread["question"] is None
        assert thread["allowed_actions"] == []

        detail = await harness.http.get(f"/items/{posted['item_id']}")
        assert detail.status_code == 200
        assert detail.json()["status"] == "resolved"
        assert CONTACT not in _dump(detail)
        assert CLUE not in _dump(detail)

        values = await _snapshot_values(harness, "claim_graph", thread_id)
        assert values.get("contact_unlocked") is True
        assert values.get("verification_status") == "passed"
        assert CONTACT not in _dump(values)
        assert CLUE not in _dump(values)


async def test_eval_report_404_and_serves_file_when_present(api_harness, tmp_path, monkeypatch):
    missing_report = tmp_path / "missing-report.json"
    async with api_harness() as harness:
        from backend.app.api import routes as api_routes

        # Task 10 commits eval/report.json, so simulate a missing report instead
        # of relying on the repository never having produced one.
        monkeypatch.setattr(api_routes, "EVAL_REPORT_PATH", missing_report)
        response = await harness.http.get("/eval/report")
        assert response.status_code == 404

        report = {"meta": {"dataset_size": 3}, "groups": {"A": {"hit@1": 0.5}}}
        tmp_report = tmp_path / "report.json"
        tmp_report.write_text(json.dumps(report), encoding="utf-8")
        monkeypatch.setattr(api_routes, "EVAL_REPORT_PATH", tmp_report)
        response = await harness.http.get("/eval/report")
        assert response.status_code == 200
        assert response.json() == report


async def test_claim_and_resume_guards(api_harness):
    async with api_harness() as harness:
        # A lost post can never be claimed (400), and a missing item is 404.
        lost = await harness.seed.call_tool(
            "persist_item_post",
            {
                "post_type": "lost",
                "raw_text": "我的蓝色保温杯丢在教学楼B栋-3楼了",
                "attrs": {"category": "生活用品", "color": "蓝色"},
                "contact_info": CONTACT,
            },
        )
        response = await harness.http.post(
            "/claims",
            json={"target_item_id": lost["item_id"], "claimant_demo_id": "student_a"},
        )
        assert response.status_code == 400, response.text

        response = await harness.http.post(
            "/claims",
            json={"target_item_id": str(uuid.uuid4()), "claimant_demo_id": "student_a"},
        )
        assert response.status_code == 404, response.text

        # An interrupted post refuses an empty answer before starting the graph.
        events = await _post_sse(
            harness,
            {
                "post_type": "lost",
                "raw_text": CLARIFY_TEXT,
                "contact_info": CONTACT,
            },
        )
        thread_id = _event(events, "start")["thread_id"]
        response = await harness.http.post(
            f"/threads/{thread_id}/resume", json={"answer": "   "}
        )
        assert response.status_code == 422, response.text

        # Complete the thread and prove a second resume is a state conflict.
        await _resume_sse(harness, thread_id, {"answer": "黑色"})
        response = await harness.http.post(
            f"/threads/{thread_id}/resume", json={"answer": "再试"}
        )
        assert response.status_code == 409, response.text

        # Resume on a thread that never existed is a 404.
        response = await harness.http.post(
            f"/threads/post:demo:{uuid.uuid4().hex[:8]}/resume",
            json={"answer": "黑色"},
        )
        assert response.status_code == 404, response.text


async def test_run_api_serves_on_api_host_and_port(monkeypatch):
    import backend.app.run_api as run_api_module

    captured: dict[str, Any] = {}

    class _FakeServer:
        def __init__(self, config: Any) -> None:
            captured["config"] = config

        async def serve(self) -> None:
            captured["served"] = True

    def _fake_run(coro: Any) -> None:
        coro.close()

    monkeypatch.setenv("API_HOST", "127.0.0.1")
    monkeypatch.setenv("API_PORT", "8199")
    monkeypatch.setattr(run_api_module, "get_settings", lambda: Settings())
    monkeypatch.setattr(run_api_module.uvicorn, "Server", _FakeServer)
    monkeypatch.setattr(run_api_module.asyncio, "run", _fake_run)

    run_api_module.run_api()

    config = captured["config"]
    assert config.host == "127.0.0.1"
    assert config.port == 8199


async def test_resume_after_staged_secrets_gone_is_410(api_harness):
    """A consumed/expired pending post must fail with 410 *before* the stream."""
    async with api_harness() as harness:
        events = await _post_sse(
            harness,
            {"post_type": "lost", "raw_text": CLARIFY_TEXT, "contact_info": CONTACT},
        )
        thread_id = _event(events, "start")["thread_id"]
        cache = harness.app.state.pending_secrets
        assert cache.has(thread_id) is True
        assert cache.pop(thread_id) == (CONTACT, None)
        assert cache.has(thread_id) is False

        response = await harness.http.post(
            f"/threads/{thread_id}/resume", json={"answer": "黑色"}
        )
        assert response.status_code == 410, response.text
        assert response.headers["content-type"].startswith("application/json")
        body = response.json()
        assert isinstance(body.get("detail"), str)
        assert CONTACT not in response.text
        assert CLUE not in response.text

        # The graph never ran: no lost item was persisted.
        listing = await harness.http.get("/items", params={"post_type": "lost"})
        assert listing.status_code == 200
        assert listing.json() == []


async def test_post_rejects_non_upload_image_paths(api_harness):
    async with api_harness() as harness:
        base = {
            "post_type": "lost",
            "raw_text": CLARIFY_TEXT,
            "contact_info": CONTACT,
        }
        missing_valid_shape = f"uploads/{uuid.uuid4().hex}.png"
        outside = f"uploads2/{uuid.uuid4().hex}.png"
        for bad in (
            "../../etc/passwd",
            "C:/Windows/System32/secret.png",
            "/tmp/secret.png",
            "uploads/../secret.png",
            "uploads/not-a-hex-name.png",
            outside,
            missing_valid_shape,
        ):
            response = await harness.http.post(
                "/posts", json={**base, "image_path": bad}
            )
            assert response.status_code == 422, (bad, response.text)
            assert response.headers["content-type"].startswith("application/json")
            assert CONTACT not in response.text
            assert CLUE not in response.text

        # A path actually produced by POST /uploads is accepted.
        image = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
        uploaded = await harness.http.post(
            "/uploads", files={"file": ("photo.png", image, "image/png")}
        )
        assert uploaded.status_code == 200
        image_path = uploaded.json()["image_path"]
        try:
            events = await _post_sse(harness, {**base, "image_path": image_path})
            assert _event(events, "start") is not None
            assert _event(events, "interrupt") is not None
            assert CONTACT not in _dump(events)
        finally:
            Path(image_path).unlink(missing_ok=True)


async def test_claims_rejects_non_uuid_source_item_id(api_harness):
    async with api_harness() as harness:
        posted = await _seed_found(harness, clue=CLUE)
        response = await harness.http.post(
            "/claims",
            json={
                "target_item_id": posted["item_id"],
                "claimant_demo_id": "student_a",
                "source_item_id": "not-a-uuid",
            },
        )
        assert response.status_code == 422, response.text
        assert await _claim_count(harness.database, posted["item_id"]) == 0


async def test_unhandled_errors_return_structured_json(api_harness, monkeypatch):
    async with api_harness() as harness:

        async def _boom(*args: Any, **kwargs: Any) -> None:
            raise RuntimeError(f"boom {CLUE} {CONTACT}")

        monkeypatch.setattr(harness.app.state.repo, "list_public_items", _boom)
        # ASGITransport re-raises after the error handler wrote the response;
        # disable that so the actual wire response can be asserted.
        transport = ASGITransport(app=harness.app, raise_app_exceptions=False)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.get("/items")
        assert response.status_code == 500
        assert response.headers["content-type"].startswith("application/json")
        assert response.json() == {"detail": "internal error"}
        assert "RuntimeError" not in response.text
        assert "boom" not in response.text
        assert CONTACT not in response.text
        assert CLUE not in response.text


class _FailingMCP:
    """Stub data-plane client used to simulate MCP outages/protocol failures."""

    connected = False

    def __init__(self, factory: Any) -> None:
        self._factory = factory
        self.calls: list[str] = []

    async def call_tool(self, name: str, arguments: dict[str, Any], **kwargs: Any):
        self.calls.append(name)
        raise self._factory()


async def test_mcp_outage_and_protocol_failures_are_503(api_harness):
    async with api_harness() as harness:
        posted = await _seed_found(harness, clue=CLUE)
        original = harness.app.state.gateway.mcp
        cases = (
            lambda: MCPTransportError(f"transport down {CLUE} {CONTACT}"),
            lambda: MCPToolError(
                "get_item_public_detail", "tool returned invalid JSON"
            ),
            lambda: RuntimeError(f"protocol exploded {CLUE} {CONTACT}"),
        )
        try:
            for factory in cases:
                stub = _FailingMCP(factory)
                harness.app.state.gateway.mcp = stub
                harness.app.state.mcp = stub
                health = await harness.http.get("/health")
                assert health.json()["mcp"] == "disconnected"

                detail = await harness.http.get(f"/items/{posted['item_id']}")
                assert detail.status_code == 503, detail.text
                assert detail.headers["content-type"].startswith("application/json")
                assert detail.json()["detail"]
                assert CONTACT not in detail.text
                assert CLUE not in detail.text

                claim = await harness.http.post(
                    "/claims",
                    json={
                        "target_item_id": posted["item_id"],
                        "claimant_demo_id": "student_a",
                    },
                )
                assert claim.status_code == 503, claim.text
                assert await _claim_count(harness.database, posted["item_id"]) == 0

                # Repository-backed listing never depends on MCP, so it stays up.
                listing = await harness.http.get("/items")
                assert listing.status_code == 200
        finally:
            harness.app.state.gateway.mcp = original
            harness.app.state.mcp = original


class _ExplodingGraph:
    """Graph stub whose very first stream step raises a secret-bearing error."""

    async def astream(self, graph_input: Any, config: Any, stream_mode: str = "updates"):
        raise RuntimeError(f"provider leaked {CLUE} {CONTACT}")
        yield {}  # pragma: no cover - makes this an async generator

    async def aget_state(self, config: Any):  # pragma: no cover - never reached
        raise AssertionError("aget_state must not be called after a stream error")


async def test_sse_error_event_is_safe(api_harness):
    async with api_harness() as harness:
        original = harness.app.state.gateway.post_graph
        harness.app.state.gateway.post_graph = _ExplodingGraph()
        try:
            response = await harness.http.post(
                "/posts",
                json={
                    "post_type": "lost",
                    "raw_text": CLARIFY_TEXT,
                    "contact_info": CONTACT,
                },
            )
            assert response.status_code == 200
            assert response.headers["content-type"].startswith("text/event-stream")
            events = _parse_sse(response.text)
            assert events[0]["event"] == "start"
            error = _event(events, "error")
            assert error is not None
            assert error["code"] == "RuntimeError"
            assert "provider" not in _dump(error)
            assert "leaked" not in _dump(error)
            assert CONTACT not in response.text
            assert CLUE not in response.text
        finally:
            harness.app.state.gateway.post_graph = original


async def test_post_execution_mode_agent_routes_to_agent_graph_and_threads(api_harness):
    async with api_harness() as harness:
        events = await _post_sse(
            harness,
            {
                "post_type": "lost",
                "execution_mode": "agent",
                "raw_text": "黑色双肩包掉在实验实训中心",
                "contact_info": CONTACT,
            },
        )
        start = _event(events, "start")
        done = _event(events, "done")
        assert start is not None
        assert str(start["thread_id"]).startswith("agent:")
        assert done is not None
        assert isinstance(done.get("agent_steps"), list)
        assert done["agent_steps"]

        state = await _thread_state(harness, str(start["thread_id"]))
        assert state["status"] == "completed"
