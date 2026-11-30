"""End-to-end journey test for the M1-M5 demo (Task 8).

Everything is real: pgserver-backed PostgreSQL, a streamable-http MCP server
task, the FastAPI app lifespan (AsyncPostgresSaver + Graph A/Graph B), and an
ASGI httpx client.  The test follows one user journey and re-reads
``GET /threads/{id}`` between every step, so refresh recovery is exercised
exactly as the Streamlit console (Task 9) will use it:

1. a finder posts a found blue thermos with a hidden clue,
2. a student posts the matching lost thermos (no clarification needed) and gets
   ordered matches,
3. the student claims the found item, gets the verification question,
4. a refresh restores the same question,
5. a wrong answer re-interrupts with the retry question,
6. the correct answer unlocks the contact, resolves both items,
7. another refresh shows the completed thread.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import socket
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from cryptography.fernet import Fernet
from httpx import ASGITransport, AsyncClient

from backend.app.api import create_app
from backend.app.config import Settings
from backend.app.db.crypto import FernetCipher
from backend.app.db.database import Database
from backend.app.db.repository import Repository
from backend.app.graphs.claim_graph import INCORRECT_ANSWER_MESSAGE
from backend.app.mcp_server import MCPClient, create_mcp_server
from backend.app.services.embeddings import HashingEmbedding

CONTACT = "13800138000 / 微信 wxid_cup"
CLUE = "水杯底部贴着一只蓝色小熊贴纸"
CORRECT_ANSWER = "水杯底部贴着小熊贴纸"
WRONG_ANSWER = "黑色雨伞"
FERNET_KEY = Fernet.generate_key().decode("ascii")

FOUND_RAW_TEXT = "捡到一个蓝色保温杯，在教学楼B栋-3楼"
FOUND_ATTRS = {
    "category": "生活用品",
    "color": "蓝色",
    "location_norm": "教学楼B栋-3楼",
}
LOST_RAW_TEXT = "我的蓝色保温杯丢在教学楼B栋-3楼了"
LOST_CONTACT = "lost-owner-private@example"


@dataclass
class E2EHarness:
    settings: Settings
    app: Any
    http: AsyncClient
    seed: MCPClient
    database: Database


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
async def _run_e2e_harness(database: Database, database_url: str, tmp_path: Path):
    port = _free_port()
    settings = Settings(
        demo_mode=True,
        database_url=database_url,
        mcp_url=f"http://127.0.0.1:{port}/mcp",
        fernet_key=FERNET_KEY,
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
                yield E2EHarness(
                    settings=settings, app=app, http=http, seed=seed, database=database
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
async def harness(database: Database, database_url: str, tmp_path: Path):
    async with _run_e2e_harness(database, database_url, tmp_path) as value:
        yield value


# ---------------------------------------------------------------------------
# Local helpers (kept tiny; the integration file owns the full API contract)
# ---------------------------------------------------------------------------


def _parse_sse(text: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    event_name: str | None = None
    data_lines: list[str] = []
    for raw in text.splitlines():
        if raw.startswith("event:"):
            event_name = raw[len("event:") :].strip()
        elif raw.startswith("data:"):
            data_lines.append(raw[len("data:") :].strip())
        elif not raw.strip() and event_name is not None:
            payload = "\n".join(data_lines)
            events.append(
                {"event": event_name, "data": json.loads(payload) if payload else None}
            )
            event_name = None
            data_lines = []
    if event_name is not None:
        payload = "\n".join(data_lines)
        events.append(
            {"event": event_name, "data": json.loads(payload) if payload else None}
        )
    return events


def _event(events: list[dict[str, Any]], name: str) -> dict[str, Any] | None:
    for event in events:
        if event["event"] == name:
            return event["data"]
    return None


async def _post_stream(harness: E2EHarness, payload: dict[str, Any]) -> tuple[str, list[dict]]:
    response = await harness.http.post("/posts", json=payload)
    assert response.status_code == 200, response.text
    return response.text, _parse_sse(response.text)


async def _resume_stream(
    harness: E2EHarness, thread_id: str, payload: dict[str, Any]
) -> tuple[str, list[dict]]:
    response = await harness.http.post(
        f"/threads/{thread_id}/resume", json=payload
    )
    assert response.status_code == 200, response.text
    return response.text, _parse_sse(response.text)


async def _thread(harness: E2EHarness, thread_id: str) -> dict[str, Any]:
    response = await harness.http.get(f"/threads/{thread_id}")
    assert response.status_code == 200, response.text
    return response.json()


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


# ---------------------------------------------------------------------------
# The journey
# ---------------------------------------------------------------------------


async def test_full_lost_and_found_journey_with_refresh_between_steps(harness):
    # 1. A finder posts the found blue thermos with a hidden clue (real MCP).
    found = await harness.seed.call_tool(
        "persist_item_post",
        {
            "post_type": "found",
            "raw_text": FOUND_RAW_TEXT,
            "attrs": dict(FOUND_ATTRS),
            "contact_info": CONTACT,
            "secret_clue": CLUE,
            "owner_demo_id": "finder_a",
        },
    )
    assert isinstance(found, dict) and found["item_id"]
    found_id = found["item_id"]
    found_question = found["verification_question"]
    assert found["has_secret_clue"] is True

    # 2. The student posts the matching lost thermos: complete text, no
    #    clarification interrupt.  A stale secret_clue on a lost post is
    #    discarded by the API and never guessed.
    stream_text, events = await _post_stream(
        harness,
        {
            "post_type": "lost",
            "raw_text": LOST_RAW_TEXT,
            "contact_info": LOST_CONTACT,
            "secret_clue": CLUE,
            "demo_user_id": "student_a",
        },
    )
    start = _event(events, "start")
    assert start is not None
    lost_thread = start["thread_id"]
    assert lost_thread.startswith("post:student_a:")
    assert _event(events, "interrupt") is None, "complete post must not interrupt"
    assert CLUE not in stream_text
    assert LOST_CONTACT not in stream_text

    done = _event(events, "done")
    assert done is not None
    assert done["status"] == "completed"
    lost_id = done["item_id"]
    assert lost_id
    matches = done["matches"]
    assert isinstance(matches, list) and matches, "ordered matches must be non-empty"
    scores = [float(match["score"]) for match in matches]
    assert scores == sorted(scores, reverse=True)
    assert found_id in [match["item_id"] for match in matches]
    assert CONTACT not in stream_text

    # Refresh after the post: completed thread + public item without secrets.
    thread = await _thread(harness, lost_thread)
    assert thread["status"] == "completed"
    assert thread["question"] is None

    lost_detail = await harness.http.get(f"/items/{lost_id}")
    assert lost_detail.status_code == 200
    lost_body = lost_detail.json()
    assert lost_body["post_type"] == "lost"
    assert lost_body["has_secret_clue"] is False  # lost posts never keep a clue
    assert CLUE not in _dump(lost_body)
    assert LOST_CONTACT not in _dump(lost_body)

    # 3. The student claims the found item: interrupt with the public question.
    claim_response = await harness.http.post(
        "/claims",
        json={
            "target_item_id": found_id,
            "source_item_id": lost_id,
            "claimant_demo_id": "student_a",
        },
    )
    assert claim_response.status_code == 200, claim_response.text
    claim = claim_response.json()
    claim_id = claim["claim_id"]
    claim_thread = claim["thread_id"]
    assert claim_thread == f"claim:{claim_id}"
    assert claim["status"] == "interrupted"
    assert claim["has_secret_clue"] is True
    assert claim["verification_question"] == found_question
    assert "manual_approve" in claim["allowed_actions"]
    assert CONTACT not in _dump(claim)
    assert CLUE not in _dump(claim)

    # 4. Refresh: the same question comes back from the checkpoint.
    thread = await _thread(harness, claim_thread)
    assert thread["status"] == "interrupted"
    assert thread["node"] == "wait_claim_confirmation"
    assert thread["question"] == found_question
    assert thread["claim_id"] == claim_id
    assert thread["has_secret_clue"] is True
    assert thread["allowed_actions"] == ["resume", "manual_approve"]

    # 5. Wrong answer: pending retry interrupt, still no contact anywhere.
    wrong_text, wrong_events = await _resume_stream(
        harness, claim_thread, {"answer": WRONG_ANSWER}
    )
    retry = _event(wrong_events, "interrupt")
    assert retry is not None
    assert retry["question"] == f"{INCORRECT_ANSWER_MESSAGE}{found_question}"
    assert retry["allowed_actions"] == ["resume", "manual_approve"]
    assert CONTACT not in wrong_text
    assert CLUE not in wrong_text

    thread = await _thread(harness, claim_thread)
    assert thread["status"] == "interrupted"
    assert thread["question"] == f"{INCORRECT_ANSWER_MESSAGE}{found_question}"

    # 6. Correct answer: the decrypted contact appears exactly once, in done.
    right_text, right_events = await _resume_stream(
        harness, claim_thread, {"answer": CORRECT_ANSWER}
    )
    done = _event(right_events, "done")
    assert done is not None
    assert done["thread_id"] == claim_thread
    assert done["status"] == "passed"
    assert done["contact_info"] == CONTACT
    assert right_text.count(CONTACT) == 1, "contact must appear only in the done event"
    assert CLUE not in right_text

    # 7. Final refreshes: completed claim thread, both items resolved, no leak.
    thread = await _thread(harness, claim_thread)
    assert thread["status"] == "completed"
    assert thread["question"] is None
    assert thread["allowed_actions"] == []

    for item_id in (found_id, lost_id):
        detail = await harness.http.get(f"/items/{item_id}")
        assert detail.status_code == 200
        body = detail.json()
        assert body["status"] == "resolved"
        assert CLUE not in _dump(body)
        assert CONTACT not in _dump(body)

    claim_values = await harness.app.state.claim_graph.aget_state(
        {"configurable": {"thread_id": claim_thread}}
    )
    assert claim_values.values.get("contact_unlocked") is True
    assert CLUE not in _dump(claim_values.values)
    assert CONTACT not in _dump(claim_values.values)

    post_values = await harness.app.state.post_graph.aget_state(
        {"configurable": {"thread_id": lost_thread}}
    )
    assert post_values.values.get("current_item_id") == lost_id
    assert CLUE not in _dump(post_values.values)
    assert LOST_CONTACT not in _dump(post_values.values)
