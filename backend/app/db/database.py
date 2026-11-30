"""Async Postgres connection pool + schema bootstrap.

One pool per process, always ``autocommit=True`` because repository operations
wrap explicit ``conn.transaction()`` blocks for multi-statement invariants
(claim lock + state transitions).  Schema lives in ``ddl.sql`` and is applied
idempotently by :meth:`Database.ensure_schema`.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from psycopg import AsyncConnection
from psycopg_pool import AsyncConnectionPool

_DEFAULT_DDL_PATH = Path(__file__).resolve().with_name("ddl.sql")


class Database:
    """Async connection pool facade used by repository/MCP/graphs."""

    def __init__(
        self,
        url: str,
        *,
        min_size: int = 1,
        max_size: int = 10,
        ddl_path: str | Path | None = None,
    ) -> None:
        self.url = url
        self.min_size = min_size
        self.max_size = max_size
        self.ddl_path = Path(ddl_path) if ddl_path is not None else _DEFAULT_DDL_PATH
        self._pool: AsyncConnectionPool | None = None

    async def open(self) -> None:
        """Open the pool and wait until its minimum connections are ready."""
        if self._pool is not None:
            return

        pool = AsyncConnectionPool(
            self.url,
            min_size=self.min_size,
            max_size=self.max_size,
            kwargs={"autocommit": True},
            open=False,
        )
        await pool.open(wait=True, timeout=30)
        self._pool = pool

    async def close(self) -> None:
        """Close the pool (no-op if never opened)."""
        if self._pool is None:
            return
        await self._pool.close()
        self._pool = None

    @asynccontextmanager
    async def connection(self) -> AsyncIterator[AsyncConnection]:
        """Yield an autocommit connection from the pool."""
        if self._pool is None:
            raise RuntimeError("Database is not open; call await database.open() first")

        async with self._pool.connection() as conn:
            yield conn

    async def ensure_schema(self) -> None:
        """Execute ``ddl.sql`` (guarded DDL), safe to run on every boot/test."""
        ddl = self.ddl_path.read_text(encoding="utf-8")
        async with self.connection() as conn:
            await conn.execute(ddl)
