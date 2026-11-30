"""Persistent streamable-http MCP client used by the graph layer.

One client owns one long-lived ``ClientSession`` inside an ``AsyncExitStack``
so every ``call_tool`` reuses the same MCP session.  A transport failure closes
the broken session and reconnects once before retrying; tool-level failures
(``is_error``) raise :class:`MCPToolError` and never trigger a reconnect.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
from contextlib import AsyncExitStack
from typing import Any

import httpx2
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client


class MCPClientError(RuntimeError):
    """Client-level failure (not connected, unparsable payload, ...)."""


class MCPToolError(MCPClientError):
    """An MCP tool returned ``is_error=True``; ``message`` is its text content."""

    def __init__(self, tool_name: str, message: str) -> None:
        super().__init__(f"MCP tool {tool_name!r} failed: {message}")
        self.tool_name = tool_name
        self.message = message


class MCPClient:
    """Persistent MCP session against one streamable-http endpoint."""

    def __init__(self, url: str, *, timeout: float = 30.0) -> None:
        self.url = url
        self.timeout = timeout
        self._stack: AsyncExitStack | None = None
        self._session: ClientSession | None = None
        self._lock = asyncio.Lock()

    # -- public lifecycle -------------------------------------------------

    async def connect(self, retries: int = 20, delay: float = 0.5) -> None:
        """Connect once and stay connected; repeated calls are no-ops."""
        async with self._lock:
            if self._session is not None:
                return
            await self._open_with_retries(retries, delay)

    async def close(self) -> None:
        """Close the session (idempotent); cancellation is never swallowed."""
        async with self._lock:
            await self._close_locked()

    async def list_tools(self) -> list[str]:
        """Return the tool names advertised by the server."""
        async with self._lock:
            session = await self._ensure_session_locked()
            try:
                result = await session.list_tools()
            except Exception:
                session = await self._reconnect_locked()
                result = await session.list_tools()
            return [tool.name for tool in result.tools]

    async def call_tool(
        self, name: str, arguments: dict[str, Any]
    ) -> dict[str, Any] | list[Any]:
        """Call one tool, reconnect once on transport failure, parse JSON.

        Persistence/detail/verification tools return JSON objects, while the
        recall tools return JSON arrays; both are returned decoded.
        """
        if not isinstance(name, str) or not name.strip():
            raise ValueError("tool name must be a non-empty string")
        arguments = dict(arguments or {})

        async with self._lock:
            session = await self._ensure_session_locked()
            try:
                result = await session.call_tool(name, arguments)
            except Exception:
                # Transport/session failure: one reconnect, one retry.
                session = await self._reconnect_locked()
                result = await session.call_tool(name, arguments)

            if getattr(result, "is_error", False):
                raise MCPToolError(name, self._result_text(result))
            return self._decode_result(name, result)

    # -- internals (all called with the lock held) ------------------------

    async def _ensure_session_locked(self) -> ClientSession:
        if self._session is None:
            await self._open_with_retries(retries=1, delay=0.0)
        return self._require_session()

    async def _reconnect_locked(self) -> ClientSession:
        await self._close_locked()
        await self._open_with_retries(retries=1, delay=0.0)
        return self._require_session()

    async def _open_with_retries(self, retries: int, delay: float) -> None:
        attempts = max(1, int(retries))
        last_error: Exception | None = None
        for attempt in range(attempts):
            try:
                await self._open_once()
                return
            except Exception as exc:  # noqa: BLE001 - retried, then re-raised
                last_error = exc
                if attempt + 1 < attempts and delay > 0:
                    await asyncio.sleep(delay)
        assert last_error is not None
        raise last_error

    async def _open_once(self) -> None:
        stack = AsyncExitStack()
        http_client = httpx2.AsyncClient(timeout=httpx2.Timeout(self.timeout))
        try:
            read_stream, write_stream = await stack.enter_async_context(
                streamable_http_client(self.url, http_client=http_client)
            )
            session = await stack.enter_async_context(
                ClientSession(read_stream, write_stream)
            )
            await session.initialize()
        except BaseException:
            with contextlib.suppress(Exception):
                await stack.aclose()
            raise
        self._stack = stack
        self._session = session

    async def _close_locked(self) -> None:
        stack, self._stack = self._stack, None
        self._session = None
        if stack is not None:
            with contextlib.suppress(Exception):
                await stack.aclose()

    def _require_session(self) -> ClientSession:
        if self._session is None:
            raise MCPClientError(
                "MCP client is not connected; call await connect() first"
            )
        return self._session

    @staticmethod
    def _result_text(result: Any) -> str:
        content = getattr(result, "content", None) or []
        if not content:
            return "tool returned no content"
        text = getattr(content[0], "text", None)
        return text if isinstance(text, str) else "tool returned non-text content"

    @classmethod
    def _decode_result(
        cls, tool_name: str, result: Any
    ) -> dict[str, Any] | list[Any]:
        content = getattr(result, "content", None) or []
        if not content:
            raise MCPToolError(tool_name, "tool returned no content")
        text = getattr(content[0], "text", None)
        if not isinstance(text, str):
            raise MCPToolError(tool_name, "tool returned non-text content")
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise MCPToolError(tool_name, "tool returned invalid JSON") from exc
        if not isinstance(payload, (dict, list)):
            raise MCPToolError(
                tool_name, "tool returned a non-object, non-array JSON payload"
            )
        return payload
