"""Integration tests for the idempotent schema/checkpoint initializer.

These run against the real pgserver fixture.  ``init_db`` must apply the
``items``/``match_claims`` DDL *and* create the LangGraph checkpoint tables by
calling ``AsyncPostgresSaver.setup()``; running it twice must be a no-op.  The
returned summary is printed by the CLI, so it must never contain credentials.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import psycopg

from backend.app.db.init_db import init_db, redact_database_url

PROJECT_ROOT = Path(__file__).resolve().parents[2]


async def _table_names(database_url: str) -> set[str]:
    async with await psycopg.AsyncConnection.connect(database_url) as conn:
        cursor = await conn.execute(
            "SELECT tablename FROM pg_tables WHERE schemaname = 'public'"
        )
        rows = await cursor.fetchall()
    return {str(row[0]) for row in rows}


async def test_init_db_is_idempotent_and_reports_required_tables(database_url: str):
    first = await init_db(database_url=database_url)
    second = await init_db(database_url=database_url)

    assert first == second
    assert first["database_url"] == redact_database_url(database_url)
    assert first["items_table"] is True
    assert first["claims_table"] is True
    assert first["checkpoint_tables"], "AsyncPostgresSaver.setup() created no tables"
    assert "checkpoints" in first["checkpoint_tables"]
    assert "checkpoint_migrations" in first["checkpoint_tables"]

    tables = await _table_names(database_url)
    assert {"items", "match_claims", "checkpoints"} <= tables


def test_redact_database_url_hides_passwords_in_urls_and_dsn_strings():
    url = (
        "postgresql://campus:pa55w0rd@db.example.com:5432/campus"
        "?sslmode=require&password=also-secret"
    )
    redacted = redact_database_url(url)

    assert "pa55w0rd" not in redacted
    assert "also-secret" not in redacted
    assert "campus:***@db.example.com:5432" in redacted
    assert "sslmode=require" in redacted

    dsn = (
        "host=db.example.com port=5432 dbname=campus user=campus "
        "password=dsn-secret"
    )
    assert "dsn-secret" not in redact_database_url(dsn)


def _run_cli(*extra: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(PROJECT_ROOT)
    return subprocess.run(
        [sys.executable, "-m", "backend.app.db.init_db", *extra],
        cwd=str(PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_cli_prints_json_summary_and_remains_idempotent(database_url: str):
    first = _run_cli("--database-url", database_url)
    second = _run_cli("--database-url", database_url)

    assert first.returncode == 0, first.stderr
    assert second.returncode == 0, second.stderr
    summary = json.loads(first.stdout)
    assert summary["database_url"] == redact_database_url(database_url)
    assert summary["items_table"] is True
    assert summary["claims_table"] is True
    assert "checkpoints" in summary["checkpoint_tables"]
    assert json.loads(second.stdout) == summary


def test_cli_reports_unreachable_database_without_leaking_password():
    secret = "super-secret-password"
    result = _run_cli(
        "--database-url",
        f"postgresql://demo:{secret}@127.0.0.1:1/campus",
    )
    output = result.stdout + result.stderr

    assert result.returncode != 0
    assert "DATABASE_URL" in output
    assert "cannot connect" in output.lower() or "unreachable" in output.lower()
    assert secret not in output
