"""Idempotent PostgreSQL schema + LangGraph checkpoint initialization.

Both the API/MCP services and the local launchers need the same prerequisite:
the pgvector extension, the ``items`` / ``match_claims`` tables and indexes
(``ddl.sql``), plus the LangGraph checkpoint tables created by
``AsyncPostgresSaver.setup()``.  This module applies all of them in one
idempotent call and returns a small, credential-free summary.

Run as a script to initialize a database before first boot::

    python -m backend.app.db.init_db
    python -m backend.app.db.init_db --database-url postgresql://...

The summary intentionally redacts the password; it is safe to print in CI logs
or paste into a bug report.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from contextlib import suppress
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import psycopg
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg_pool import AsyncConnectionPool

from backend.app.config import Settings, get_settings
from backend.app.db.database import Database
from backend.app.loop import install_selector_event_loop_policy

#: Tables that must exist for repository/search operations to work.
REQUIRED_TABLES: tuple[str, ...] = ("items", "match_claims")

#: ``password=...`` inside a query string or a libpq keyword DSN.
_PASSWORD_PATTERN = re.compile(r"(?i)(password|passfile)=([^;&\s]+)")


def redact_database_url(database_url: str) -> str:
    """Return ``database_url`` with any password replaced by ``***``.

    Handles both URL DSNs (``postgresql://user:secret@host/db``) and libpq
    keyword DSNs (``host=... password=secret``).  The rest of the DSN is kept
    so the summary still identifies the target host/database.
    """
    if not database_url:
        return database_url

    parts = None
    with suppress(ValueError):
        parts = urlsplit(database_url)
    if parts is not None and parts.scheme and parts.netloc:
        netloc = parts.netloc
        if "@" in netloc:
            userinfo, _, hostinfo = netloc.rpartition("@")
            if ":" in userinfo:
                user, _, _password = userinfo.partition(":")
                netloc = f"{user}:***@{hostinfo}"
        query = _PASSWORD_PATTERN.sub(r"\1=***", parts.query)
        return urlunsplit((parts.scheme, netloc, parts.path, query, parts.fragment))

    return _PASSWORD_PATTERN.sub(r"\1=***", database_url)


async def check_database_connection(database_url: str) -> None:
    """Fail fast with an actionable error when PostgreSQL cannot be reached."""
    try:
        async with await psycopg.AsyncConnection.connect(
            database_url, connect_timeout=5
        ) as conn:
            await conn.execute("SELECT 1")
    except Exception as exc:  # noqa: BLE001 - every connect failure becomes guidance
        raise RuntimeError(
            f"cannot connect to PostgreSQL at {redact_database_url(database_url)} "
            f"({type(exc).__name__}); verify DATABASE_URL "
            "(host, port, database name, credentials) and network access "
            "(cloud databases may require a VPN or IP allowlist)"
        ) from exc


async def _schema_summary(
    pool: AsyncConnectionPool, database_url: str
) -> dict[str, Any]:
    """Inspect ``public`` after setup and return the CLI/API-facing summary."""
    async with pool.connection() as conn:
        cursor = await conn.execute(
            "SELECT tablename FROM pg_tables WHERE schemaname = 'public'"
        )
        tables = {str(row[0]) for row in await cursor.fetchall()}

    return {
        "database_url": redact_database_url(database_url),
        "items_table": "items" in tables,
        "claims_table": "match_claims" in tables,
        "checkpoint_tables": sorted(
            table for table in tables if table.startswith("checkpoint")
        ),
    }


async def init_db(
    *,
    database_url: str | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Create/upgrade schema and checkpoint tables; safe to run repeatedly.

    Args:
        database_url: Explicit DSN.  When omitted ``settings.database_url`` is
            used (``Settings`` reads ``.env`` and process environment).
        settings: Optional already-loaded settings object; useful for scripts
            and tests that must not rely on the module-level cached instance.

    Returns:
        ``{"database_url": <redacted>, "items_table": bool,
        "claims_table": bool, "checkpoint_tables": [...]}``.
    """
    resolved_settings = settings if settings is not None else get_settings()
    url = (database_url or resolved_settings.database_url or "").strip()
    if not url:
        raise ValueError(
            "database_url is empty; set DATABASE_URL or pass database_url"
        )

    # Probe first so an unreachable database fails in seconds with a clear
    # message instead of waiting for the pool's 30s open timeout.
    await check_database_connection(url)

    database = Database(url)
    await database.open()
    pool: AsyncConnectionPool | None = None
    try:
        await database.ensure_schema()

        pool = AsyncConnectionPool(
            url,
            min_size=1,
            max_size=4,
            kwargs={"autocommit": True},
            open=False,
        )
        await pool.open(wait=True, timeout=30)
        checkpointer = AsyncPostgresSaver(pool)
        await checkpointer.setup()

        return await _schema_summary(pool, url)
    finally:
        if pool is not None:
            with suppress(Exception):  # teardown must not mask the real error
                await pool.close()
        await database.close()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Apply the items/match_claims DDL and LangGraph checkpoint tables "
            "to PostgreSQL (idempotent)."
        )
    )
    parser.add_argument(
        "--database-url",
        default=None,
        help="PostgreSQL DSN; defaults to Settings.database_url / DATABASE_URL",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: print a redacted JSON summary on success."""
    args = _build_parser().parse_args(argv)
    install_selector_event_loop_policy()
    try:
        summary = asyncio.run(init_db(database_url=args.database_url))
    except Exception as exc:  # noqa: BLE001 - CLI renders one actionable line
        print(f"init_db failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
