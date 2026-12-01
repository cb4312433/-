"""Shared pytest fixtures.

The selector event-loop policy MUST be installed before pytest-asyncio creates
any event loop, otherwise psycopg's async connections fail on Windows.
"""
from __future__ import annotations

import uuid

import pgserver
import psycopg
import pytest

from backend.app.config import Settings, get_settings
from backend.app.db.database import Database
from backend.app.loop import install_selector_event_loop_policy

install_selector_event_loop_policy()


@pytest.fixture(autouse=True)
def _isolate_settings_from_dotenv(monkeypatch):
    """Never let a developer's local .env (real API keys) leak into tests."""
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()

# One fresh database name per test session; the pgserver cluster itself lives in
# a session-scoped tmp dir (cleanup_mode=None, so we stop it explicitly below).
TEST_DATABASE_NAME = f"campus_test_{uuid.uuid4().hex[:12]}"


@pytest.fixture(scope="session")
def pg_server(tmp_path_factory):
    """Start a real PostgreSQL 16 + pgvector server via pgserver."""
    pgdata = tmp_path_factory.mktemp("pgserver") / "pgdata"
    server = pgserver.get_server(pgdata, cleanup_mode=None)

    with psycopg.connect(server.get_uri(database="postgres"), autocommit=True) as conn:
        conn.execute(f'CREATE DATABASE "{TEST_DATABASE_NAME}"')

    yield server

    # cleanup_mode=None intentionally leaves the server alone, so stop it here.
    try:
        pgserver.pg_ctl(["-w", "stop"], pgdata=pgdata)
    except Exception:  # pragma: no cover - safety net for CI/teardown races
        postmaster = getattr(server, "_postmaster_info", None)
        process = getattr(postmaster, "process", None)
        if process is not None and process.is_running():
            process.terminate()


@pytest.fixture(scope="session")
def database_url(pg_server) -> str:
    """Connection URL for the isolated test database."""
    return pg_server.get_uri(database=TEST_DATABASE_NAME)


@pytest.fixture(scope="session")
async def database(database_url: str):
    """Opened async pool with the full schema applied once per session."""
    db = Database(database_url)
    await db.open()
    await db.ensure_schema()
    try:
        yield db
    finally:
        await db.close()
