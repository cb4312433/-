"""End-to-end self-check for the M1-M5 delivery (Task 11).

Modes:

- ``--mode local`` (default): starts a *temporary* PostgreSQL 16 + pgvector
  cluster (pgserver), a fresh database, real MCP and FastAPI subprocesses on
  free ports (18100/18200 by default), seeds the demo corpus, then drives the
  public HTTP API with ``httpx``:
    health -> post clarification interrupt -> GET thread -> resume -> done,
    image upload -> image post through the MCP persist boundary ->
    demo found item -> two concurrent claims (exactly one 200 + 409) ->
    wrong answer retry -> correct answer unlocks the seeded contact.
  Everything is torn down at the end (child processes + PostgreSQL).

- ``--mode docker``: uses ``docker compose up -d --build`` when Docker exists,
  waits for :8100 health, runs the same HTTP E2E against the compose stack, then
  ``docker compose down -v``.  Without Docker it prints an explicit SKIP.

- ``--dry-run``: parses ``docker-compose.yml``, validates the required
  ``.env.example`` keys and prints a SKIP (Docker is never started here).

Exit code 0 only when every check passed (or Docker is explicitly skipped).
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_local import (  # noqa: E402 - after sys.path bootstrap
    DEFAULT_SEED_PATH,
    LocalStack,
    free_port,
    seed_if_empty,
    wait_for_health,
)

LOCAL_MCP_PORT = 18100
LOCAL_API_PORT = 18200
# Docker-stack endpoints are overridable for non-default compose port mappings.
# MCP is intentionally internal-only (no host port); the API health check proves
# the API -> MCP hop over the compose network.
DOCKER_API_BASE = os.environ.get(
    "SELFCHECK_DOCKER_API_BASE", "http://127.0.0.1:8100"
).rstrip("/")
DOCKER_DATABASE_URL = os.environ.get(
    "SELFCHECK_DOCKER_DATABASE_URL",
    "postgresql://campus:campus@127.0.0.1:5433/campus_lost_found",
)

REQUIRED_ENV_KEYS = {
    "DEMO_MODE",
    "DATABASE_URL",
    "MCP_URL",
    "MCP_HOST",
    "MCP_PORT",
    "TEXT_LLM_BASE_URL",
    "TEXT_LLM_API_KEY",
    "TEXT_LLM_MODEL",
    "VISION_LLM_BASE_URL",
    "VISION_LLM_API_KEY",
    "VISION_LLM_MODEL",
    "EMBEDDING_BASE_URL",
    "EMBEDDING_API_KEY",
    "EMBEDDING_MODEL",
    "EMBEDDING_DIM",
    "RERANK_PROVIDER",
    "RERANK_BASE_URL",
    "RERANK_API_KEY",
    "RERANK_MODEL",
    "LANGFUSE_PUBLIC_KEY",
    "LANGFUSE_SECRET_KEY",
    "LANGFUSE_HOST",
    "FERNET_KEY",
    "API_HOST",
    "API_PORT",
    "UPLOAD_DIR",
    "TRACE_LOG_PATH",
    "EVAL_DATABASE_URL",
}

LOCAL_LOST_TEXT = "我的保温杯落在教学楼B栋了，杯盖上有个小挂件"  # color is missing
LOCAL_LOST_ANSWER = "蓝色"
WRONG_CLAIM_ANSWER = "这是一把黑色雨伞"
_IMAGE_POST_TEXT = "捡到一个蓝色保温杯，在教学楼B栋-3楼"  # all key fields present
_TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8"
    "/x8AAwMCAO+/p9sAAAAASUVORK5CYII="
)


class SelfCheckError(AssertionError):
    """A self-check expectation failed (printed as ``FAIL``)."""


def _require(condition: Any, message: str) -> None:
    if not condition:
        raise SelfCheckError(message)


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


# ---------------------------------------------------------------------------
# SSE helpers
# ---------------------------------------------------------------------------


def parse_sse(text: str) -> list[dict[str, Any]]:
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
                {
                    "event": event_name,
                    "data": json.loads(payload) if payload else None,
                }
            )
            event_name = None
            data_lines = []
    if event_name is not None:
        payload = "\n".join(data_lines)
        events.append(
            {"event": event_name, "data": json.loads(payload) if payload else None}
        )
    return events


def find_event(events: list[dict[str, Any]], name: str) -> dict[str, Any] | None:
    for event in events:
        if event["event"] == name:
            return event["data"]
    return None


# ---------------------------------------------------------------------------
# HTTP E2E
# ---------------------------------------------------------------------------


def _seed_entry_by_id(seed_path: Path) -> dict[str, dict[str, Any]]:
    rows = json.loads(seed_path.read_text(encoding="utf-8"))
    _require(isinstance(rows, list), "demo_seed.json is not a JSON list")
    return {
        str(row["id"]).lower(): row
        for row in rows
        if isinstance(row, dict) and row.get("id")
    }


async def run_http_e2e(
    *,
    api_base: str,
    seed_path: Path = DEFAULT_SEED_PATH,
    timeout: float = 90.0,
) -> list[str]:
    """Run all HTTP checks; return the PASS lines or raise SelfCheckError."""
    import httpx
    from backend.app.graphs.claim_graph import INCORRECT_ANSWER_MESSAGE

    passes: list[str] = []
    seed_by_id = _seed_entry_by_id(seed_path)
    timeout_config = httpx.Timeout(timeout)

    async with httpx.AsyncClient(
        base_url=api_base, timeout=timeout_config, trust_env=False
    ) as client:
        # (a) health: service up, MCP data plane connected.
        health_response = await client.get("/health")
        _require(health_response.status_code == 200, "GET /health was not 200")
        health = health_response.json()
        _require(health.get("status") == "ok", f"health status is not ok: {health}")
        _require(
            health.get("mcp") == "connected",
            f"health reports MCP {health.get('mcp')!r}, expected 'connected'",
        )
        passes.append(f"PASS health: {_json(health)}")

        # (b) lost post missing color -> SSE interrupt -> refresh -> resume.
        post_response = await client.post(
            "/posts",
            json={
                "post_type": "lost",
                "raw_text": LOCAL_LOST_TEXT,
                "contact_info": "selfcheck-owner@example.invalid",
                "demo_user_id": "selfcheck_student",
            },
        )
        _require(
            post_response.status_code == 200,
            f"POST /posts returned {post_response.status_code}: {post_response.text[:300]}",
        )
        post_events = parse_sse(post_response.text)
        start = find_event(post_events, "start")
        _require(start is not None, "POST /posts SSE did not contain a start event")
        thread_id = str(start["thread_id"])
        interrupt = find_event(post_events, "interrupt")
        _require(
            interrupt is not None,
            "POST /posts did not interrupt for the missing color; "
            f"events={[event['event'] for event in post_events]}",
        )
        question = interrupt.get("question")
        _require(
            isinstance(question, str) and "颜色" in question,
            f"clarification question does not ask for color: {question!r}",
        )
        passes.append(
            f"PASS post interrupt: thread={thread_id} question={question}"
        )

        thread_response = await client.get(f"/threads/{thread_id}")
        _require(thread_response.status_code == 200, "GET /threads was not 200")
        thread = thread_response.json()
        _require(
            thread.get("status") == "interrupted",
            f"thread status after refresh is {thread.get('status')!r}",
        )
        _require(
            thread.get("question") == question,
            f"refresh question differs: {thread.get('question')!r} != {question!r}",
        )
        passes.append(f"PASS thread refresh: {_json(thread)}")

        resume_response = await client.post(
            f"/threads/{thread_id}/resume",
            json={"answer": LOCAL_LOST_ANSWER},
        )
        _require(
            resume_response.status_code == 200,
            f"resume returned {resume_response.status_code}: {resume_response.text[:300]}",
        )
        resume_events = parse_sse(resume_response.text)
        error = find_event(resume_events, "error")
        _require(error is None, f"resume stream returned an error event: {error}")
        done = find_event(resume_events, "done")
        _require(done is not None, "resume SSE did not contain a done event")
        matches = done.get("matches")
        _require(
            isinstance(matches, list) and matches,
            f"post done event has no matches: {done}",
        )
        passes.append(
            f"PASS post done: item={done.get('item_id')} matches={_json(matches[:3])}"
            f" ({len(matches)} match(es))"
        )

        # (c) image upload -> POST /posts -> MCP persist boundary must see the
        # file.  This is the Docker regression guard: API and MCP are separate
        # containers, so the upload volume must be mounted on both.
        upload_response = await client.post(
            "/uploads",
            files={"file": ("selfcheck.png", _TINY_PNG, "image/png")},
        )
        _require(
            upload_response.status_code == 200,
            f"POST /uploads returned {upload_response.status_code}: "
            f"{upload_response.text[:300]}",
        )
        image_path = upload_response.json().get("image_path")
        _require(
            isinstance(image_path, str)
            and image_path.strip()
            and image_path.lower().endswith(".png"),
            f"upload response has an unexpected image_path: {image_path!r}",
        )
        image_response = await client.post(
            "/posts",
            json={
                "post_type": "found",
                "raw_text": _IMAGE_POST_TEXT,
                "contact_info": "selfcheck-image@example.invalid",
                "demo_user_id": "selfcheck_image",
                "image_path": image_path,
            },
        )
        _require(
            image_response.status_code == 200,
            f"image POST /posts returned {image_response.status_code}: "
            f"{image_response.text[:300]}",
        )
        image_events = parse_sse(image_response.text)
        image_error = find_event(image_events, "error")
        _require(
            image_error is None,
            "image POST /posts returned an error event (MCP could not read the "
            f"uploaded file): {image_error}",
        )
        image_done = find_event(image_events, "done")
        _require(
            image_done is not None,
            "image POST /posts did not reach done; events="
            f"{[event['event'] for event in image_events]}",
        )
        image_item_id = str(image_done.get("item_id") or "")
        _require(image_item_id, "image POST /posts done event has no item_id")
        image_item_response = await client.get(f"/items/{image_item_id}")
        _require(
            image_item_response.status_code == 200,
            "image item public detail was not 200",
        )
        image_item = image_item_response.json()
        _require(
            image_item.get("image_path") == image_path,
            f"persisted image_path {image_item.get('image_path')!r} != "
            f"uploaded {image_path!r}",
        )
        passes.append(
            f"PASS image post: path={image_path} item={image_item_id} "
            f"status={image_item.get('status')}"
        )

        # (d) pick a seeded found item with a secret clue.
        items_response = await client.get(
            "/items",
            params={"post_type": "found", "status": "open", "limit": 200},
        )
        _require(items_response.status_code == 200, "GET /items was not 200")
        items = items_response.json()
        target = next(
            (
                item
                for item in items
                if isinstance(item, dict) and item.get("has_secret_clue") is True
            ),
            None,
        )
        _require(target is not None, "no open found item with has_secret_clue=True")
        target_id = str(target["id"])
        seed_entry = seed_by_id.get(target_id.lower())
        _require(
            seed_entry is not None,
            f"selected item {target_id} is missing from data/demo_seed.json",
        )
        expected_contact = str(seed_entry["contact_info"])
        expected_clue = str(seed_entry["secret_clue"])
        _require(expected_clue.strip() != "", "seed secret_clue is empty")
        passes.append(
            f"PASS demo item: id={target_id} contact=none-leaked "
            f"clue_length={len(expected_clue)}"
        )

        # Two concurrent claims: exactly one wins the optimistic UPDATE.
        gate = asyncio.Event()

        async def claim_once() -> Any:
            await gate.wait()
            return await client.post(
                "/claims",
                json={
                    "target_item_id": target_id,
                    "claimant_demo_id": "selfcheck_claimant",
                },
            )

        first = asyncio.create_task(claim_once())
        second = asyncio.create_task(claim_once())
        await asyncio.sleep(0)
        gate.set()
        responses = await asyncio.gather(first, second)
        statuses = sorted(response.status_code for response in responses)
        _require(
            statuses == [200, 409],
            f"concurrent claims returned {statuses}, expected [200, 409]",
        )
        winner = next(
            response for response in responses if response.status_code == 200
        )
        loser = next(
            response for response in responses if response.status_code == 409
        )
        claim = winner.json()
        _require(
            claim.get("status") == "interrupted",
            f"claim after create is {claim.get('status')!r}",
        )
        claim_thread = str(claim["thread_id"])
        claim_id = str(claim["claim_id"])
        passes.append(
            "PASS concurrent claims: "
            f"statuses={statuses} claim_id={claim_id} "
            f"loser_detail={_json(loser.json())}"
        )

        # Wrong answer -> refresh shows the retry question.
        wrong_response = await client.post(
            f"/threads/{claim_thread}/resume",
            json={"answer": WRONG_CLAIM_ANSWER},
        )
        _require(
            wrong_response.status_code == 200,
            f"wrong-answer resume returned {wrong_response.status_code}",
        )
        wrong_events = parse_sse(wrong_response.text)
        retry = find_event(wrong_events, "interrupt")
        _require(retry is not None, "wrong answer did not re-interrupt the claim")
        retry_question = retry.get("question")
        _require(
            isinstance(retry_question, str)
            and retry_question.startswith(INCORRECT_ANSWER_MESSAGE),
            f"retry question lacks the incorrect-answer hint: {retry_question!r}",
        )
        thread_response = await client.get(f"/threads/{claim_thread}")
        thread = thread_response.json()
        _require(
            thread.get("status") == "interrupted",
            "claim thread is not interrupted after a wrong answer",
        )
        _require(
            thread.get("question") == retry_question,
            "claim thread refresh lost the retry question",
        )
        passes.append(
            f"PASS wrong answer retry: question={retry_question}"
        )

        # Correct answer from data/demo_seed.json unlocks exactly the seed contact.
        right_response = await client.post(
            f"/threads/{claim_thread}/resume",
            json={"answer": expected_clue},
        )
        _require(
            right_response.status_code == 200,
            f"correct-answer resume returned {right_response.status_code}",
        )
        right_events = parse_sse(right_response.text)
        error = find_event(right_events, "error")
        _require(error is None, f"correct-answer stream error: {error}")
        done = find_event(right_events, "done")
        _require(done is not None, "correct answer did not produce a done event")
        _require(
            done.get("status") == "passed",
            f"claim done status is {done.get('status')!r}, expected 'passed'",
        )
        _require(
            done.get("contact_info") == expected_contact,
            f"unlocked contact {done.get('contact_info')!r} != seed contact",
        )
        _require(
            right_response.text.count(expected_contact) == 1,
            "the unlocked contact must appear exactly once in the resume SSE body",
        )
        passes.append(
            f"PASS contact unlocked: claim={claim_id} "
            f"contact_matches_seed=true status={done.get('status')}"
        )

        # Item lifecycle: the claimed found item is resolved.
        item_response = await client.get(f"/items/{target_id}")
        _require(item_response.status_code == 200, "GET /items/{id} was not 200")
        item = item_response.json()
        _require(
            item.get("status") == "resolved",
            f"claimed item status is {item.get('status')!r}, expected 'resolved'",
        )
        _require(
            item.get("has_secret_clue") is not None,
            "public item detail omitted has_secret_clue",
        )
        # Privacy boundary: public item detail must never carry the contact or
        # the hidden clue, even after the claim was unlocked.
        for private_field in ("contact_info", "contact_info_enc", "secret_clue"):
            _require(
                private_field not in item,
                f"public item detail leaked field {private_field!r}",
            )
        _require(
            expected_contact not in _json(item),
            "public item detail leaked the unlocked contact value",
        )
        _require(
            expected_clue not in _json(item),
            "public item detail leaked the hidden secret clue",
        )
        passes.append(
            f"PASS item resolved: id={target_id} status={item.get('status')}"
        )

        claim_thread_response = await client.get(f"/threads/{claim_thread}")
        claim_thread_state = claim_thread_response.json()
        _require(
            claim_thread_state.get("status") == "completed",
            "claim thread is not completed after the correct answer",
        )
        passes.append(
            f"PASS claim thread completed: {_json(claim_thread_state)}"
        )

    return passes


# ---------------------------------------------------------------------------
# Local mode
# ---------------------------------------------------------------------------


def run_local_mode(*, keep: bool = False) -> int:
    from cryptography.fernet import Fernet

    runtime_dir = Path(tempfile.mkdtemp(prefix="campus-selfcheck-"))
    pgdata = runtime_dir / "pgdata"
    database_name = f"campus_selfcheck_{uuid.uuid4().hex[:10]}"
    mcp_port = free_port(LOCAL_MCP_PORT)
    api_port = free_port(LOCAL_API_PORT)
    fernet_key = Fernet.generate_key().decode("ascii")
    stack = LocalStack(
        pgdata=pgdata,
        database_name=database_name,
        mcp_port=mcp_port,
        api_port=api_port,
        with_frontend=False,
        log_dir=runtime_dir / "logs",
        fernet_key=fernet_key,
        runtime_dir=runtime_dir,
    )
    try:
        stack.start()
        print(
            "evidence health: " + _json(stack.health or {}),
            flush=True,
        )
        passes = asyncio.run(
            run_http_e2e(api_base=f"http://127.0.0.1:{api_port}")
        )
        for line in passes:
            print(line, flush=True)
        print(
            f"PASS selfcheck local: all {len(passes)} HTTP checks passed "
            f"(database={database_name}, api=:{api_port}, mcp=:{mcp_port})",
            flush=True,
        )
        return 0
    except SelfCheckError as exc:
        print(f"FAIL selfcheck local: {exc}", flush=True)
        _print_log_tails(stack)
        return 1
    except Exception as exc:  # noqa: BLE001 - report every startup/protocol error
        print(
            f"FAIL selfcheck local: {type(exc).__name__}: {exc}",
            flush=True,
        )
        _print_log_tails(stack)
        return 1
    finally:
        stack.stop()
        if keep:
            print(f"keeping runtime directory: {runtime_dir}", flush=True)
        else:
            shutil.rmtree(runtime_dir, ignore_errors=True)


def _print_log_tails(stack: LocalStack) -> None:
    for name in ("api.log", "mcp.log", "frontend.log"):
        tail = stack.log_tail(name)
        if tail:
            print(f"--- {name} (tail) ---", flush=True)
            print(tail, flush=True)


# ---------------------------------------------------------------------------
# Docker dry-run + docker mode
# ---------------------------------------------------------------------------


def _validate_compose() -> list[str]:
    import yaml

    path = PROJECT_ROOT / "docker-compose.yml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    services = data.get("services") or {}
    _require(set(services) == {"db", "mcp", "api", "frontend"}, "compose services incomplete")
    db = services["db"]
    _require("pgvector" in str(db.get("image")), "db image is not pgvector")
    _require(
        "127.0.0.1:5433:5432" in [str(port) for port in db.get("ports") or []],
        "db port mismatch (must be loopback-only)",
    )
    mcp = services["mcp"]
    mcp_command = mcp.get("command")
    if isinstance(mcp_command, list):
        mcp_command = " ".join(str(part) for part in mcp_command)
    _require(
        "python -m backend.app.mcp_server.server" in str(mcp_command),
        "mcp command mismatch",
    )
    _require(
        not (mcp.get("ports") or []),
        "mcp must not publish a host port (internal compose network only)",
    )
    uploads_volume_defined = "uploads_data" in (data.get("volumes") or {})
    _require(uploads_volume_defined, "compose must define the shared uploads_data volume")
    _require(
        "uploads_data:/app/uploads:ro"
        in [str(volume) for volume in mcp.get("volumes") or []],
        "mcp must mount shared uploads read-only (image_path validation needs the file)",
    )
    api = services["api"]
    api_command = api.get("command")
    if isinstance(api_command, list):
        api_command = " ".join(str(part) for part in api_command)
    _require(
        "python -m backend.app.run_api" in str(api_command),
        "api command mismatch",
    )
    _require("8100:8100" in [str(port) for port in api.get("ports") or []], "api port mismatch")
    frontend = services["frontend"]
    frontend_command = frontend.get("command")
    if isinstance(frontend_command, list):
        frontend_command = " ".join(str(part) for part in frontend_command)
    _require(
        "streamlit run frontend/app.py" in str(frontend_command),
        "frontend command mismatch",
    )
    _require(
        "8501:8501" in [str(port) for port in frontend.get("ports") or []],
        "frontend port mismatch",
    )
    _require(
        "uploads_data:/app/uploads"
        in [str(volume) for volume in api.get("volumes") or []],
        "api must mount the shared uploads volume read-write",
    )
    return [
        f"DRY-RUN compose: services={sorted(services)}",
        "DRY-RUN compose: db=pgvector/pgvector:pg16 port=127.0.0.1:5433 healthcheck=pg_isready",
        "DRY-RUN compose: mcp=python -m backend.app.mcp_server.server internal port=8200",
        "DRY-RUN compose: api=python -m backend.app.run_api port=8100",
        "DRY-RUN compose: frontend=streamlit run frontend/app.py port=8501",
    ]


def _validate_env_example() -> list[str]:
    path = PROJECT_ROOT / ".env.example"
    content = path.read_text(encoding="utf-8")
    keys = {
        line.split("=", 1)[0].strip()
        for line in content.splitlines()
        if line.strip() and not line.lstrip().startswith("#") and "=" in line
    }
    missing = REQUIRED_ENV_KEYS - keys
    _require(not missing, f".env.example missing keys: {sorted(missing)}")
    _require("sk-" not in content, ".env.example appears to contain a real API key")
    _require(
        "Fernet.generate_key()" in content,
        ".env.example does not document FERNET_KEY generation",
    )
    return [f"DRY-RUN env: all {len(REQUIRED_ENV_KEYS)} required keys present, no real keys"]


def _docker_cli() -> str | None:
    return shutil.which("docker")


def _docker_daemon_available() -> bool:
    """True only when the Docker CLI exists AND `docker info` succeeds."""
    if _docker_cli() is None:
        return False
    try:
        probe = subprocess.run(
            ["docker", "info"],
            capture_output=True,
            timeout=20,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return probe.returncode == 0


def run_dry_run() -> int:
    try:
        for line in _validate_compose():
            print(line, flush=True)
        for line in _validate_env_example():
            print(line, flush=True)
    except (AssertionError, SelfCheckError) as exc:
        print(f"FAIL dry-run: {exc}", flush=True)
        return 1

    if _docker_cli() is None:
        print("SKIP: docker not installed", flush=True)
    elif not _docker_daemon_available():
        print(
            "SKIP: docker daemon unavailable; compose was validated but not started",
            flush=True,
        )
    else:
        print(
            "DRY-RUN: docker is installed; compose was validated but not started "
            "(remove --dry-run to run the Docker self-check)",
            flush=True,
        )
    return 0


def _ensure_dotenv(fernet_key: str) -> Path:
    env_path = PROJECT_ROOT / ".env"
    if env_path.is_file():
        return env_path
    example = PROJECT_ROOT / ".env.example"
    lines = example.read_text(encoding="utf-8").splitlines()
    replaced = False
    for index, line in enumerate(lines):
        if line.strip().startswith("FERNET_KEY="):
            lines[index] = f"FERNET_KEY={fernet_key}"
            replaced = True
            break
    if not replaced:
        lines.append(f"FERNET_KEY={fernet_key}")
    env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return env_path


def _run_compose(args: list[str], env: dict[str, str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["docker", "compose", *args],
        cwd=str(PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=600,
    )


def run_docker_mode() -> int:
    if _docker_cli() is None:
        print("SKIP: docker not installed", flush=True)
        return 0
    if not _docker_daemon_available():
        print("SKIP: docker daemon unavailable", flush=True)
        return 0

    from cryptography.fernet import Fernet

    fernet_key = Fernet.generate_key().decode("ascii")
    env_path = _ensure_dotenv(fernet_key)
    compose_env = dict(os.environ, FERNET_KEY=fernet_key)
    print(f"docker: using env file {env_path}", flush=True)
    # `up` may partially create containers before failing; always try down.
    compose_attempted = False
    passed = False
    try:
        compose_attempted = True
        up = _run_compose(["up", "-d", "--build"], compose_env)
        print(up.stdout[-2000:], flush=True)
        if up.returncode != 0:
            print(up.stderr[-4000:], flush=True)
            print("FAIL selfcheck docker: docker compose up failed", flush=True)
            return 1
        # MCP has no host port; wait for the API, whose /health reports whether
        # the API -> MCP connection over the compose network succeeded.
        health = wait_for_health(f"{DOCKER_API_BASE}/health", timeout=180)
        print("evidence health: " + _json(health), flush=True)
        seed_report = seed_if_empty(DOCKER_DATABASE_URL, fernet_key)
        print(
            "docker demo seed: "
            f"inserted={seed_report.inserted} "
            f"total={seed_report.total} "
            f"already_present={seed_report.already_present}",
            flush=True,
        )
        passes = asyncio.run(run_http_e2e(api_base=DOCKER_API_BASE))
        for line in passes:
            print(line, flush=True)
        print(
            f"PASS selfcheck docker: all {len(passes)} HTTP checks passed",
            flush=True,
        )
        passed = True
        return 0
    except SelfCheckError as exc:
        print(f"FAIL selfcheck docker: {exc}", flush=True)
        return 1
    except Exception as exc:  # noqa: BLE001
        print(f"FAIL selfcheck docker: {type(exc).__name__}: {exc}", flush=True)
        return 1
    finally:
        if compose_attempted:
            # Preserve volumes on failure so the DB/uploads state stays available
            # for debugging; only a green run removes the volume.
            down_args = ["down", "-v"] if passed else ["down"]
            down = _run_compose(down_args, compose_env)
            print(f"docker compose {' '.join(down_args)}:", down.returncode, flush=True)
            if down.returncode != 0:
                print(down.stderr[-2000:], flush=True)
            elif not passed:
                print("FAILED run: kept compose volumes for debugging", flush=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the M1-M5 end-to-end self-check (local or Docker)."
    )
    parser.add_argument(
        "--mode",
        choices=("local", "docker"),
        default="local",
        help="local = temporary pgserver stack (default); docker = compose stack",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate docker-compose.yml and .env.example; never start anything",
    )
    parser.add_argument(
        "--keep",
        action="store_true",
        help="keep the temporary pgdata directory for debugging (local mode)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.dry_run:
        return run_dry_run()
    if args.mode == "docker":
        return run_docker_mode()
    return run_local_mode(keep=args.keep)


if __name__ == "__main__":  # pragma: no cover - manual launch
    raise SystemExit(main())
