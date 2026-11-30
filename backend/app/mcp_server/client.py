"""Persistent streamable-http MCP client used by the graph layer.

One client owns exactly one *owner task*: that task enters the HTTP client,
the streamable-http transport and the ``ClientSession`` (inside one
``AsyncExitStack``), signals readiness, then serves call requests from a queue
until it is told to stop.  Every AnyIO cancel scope is therefore entered and
exited by the same task even when ``connect``/``call_tool``/``close`` are
invoked from different FastAPI/ASGI tasks.

Failure policy:

- Tool-level failures (``is_error=True``) raise :class:`MCPToolError` and never
  reconnect.
- Transport/session failures close and reopen the session once (inside the
  owner task) and retry the pending call once; a second transport failure for
  the same call is surfaced to the caller.  Callers invoking a side-effecting
  tool that must not be replayed can pass ``retry_transport=False`` to their
  own call only (``MCPClient.call_tool(..., retry_transport=False)``).
- Side-effecting tools are not idempotent across a transport-failure retry.  A
  caller that wants safe retries must supply ``item_id`` (the demo graph does),
  which keeps a replayed ``persist_item_post`` from creating a second row.
  Graph B's ``verify_and_unlock_claim`` therefore disables the transport retry
  explicitly.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from contextlib import AsyncExitStack
from dataclasses import dataclass
from typing import Any

import anyio
import httpx2
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

logger = logging.getLogger(__name__)


class MCPClientError(RuntimeError):
    """Client-level failure (not connected, unparsable payload, ...)."""


class MCPTransportError(MCPClientError):
    """Transport/session-level failure that may be recovered by one reconnect."""


class MCPToolError(MCPClientError):
    """An MCP tool returned ``is_error=True``; never triggers a reconnect."""

    def __init__(self, tool_name: str, message: str) -> None:
        super().__init__(f"MCP tool {tool_name!r} failed: {message}")
        self.tool_name = tool_name
        self.message = message


_TRANSPORT_ERROR_TYPES: tuple[type[BaseException], ...] = (
    httpx2.TransportError,
    anyio.BrokenResourceError,
    anyio.ClosedResourceError,
    anyio.EndOfStream,
    asyncio.IncompleteReadError,
    ConnectionError,
)


def _is_transport_error(exc: BaseException) -> bool:
    """True for connection/session failures worth one automatic reconnect."""
    if isinstance(exc, MCPToolError):
        return False
    return isinstance(exc, MCPTransportError) or isinstance(
        exc, _TRANSPORT_ERROR_TYPES
    )


@dataclass(slots=True)
class _Request:
    kind: str  # "call_tool" | "list_tools"
    name: str | None
    arguments: dict[str, Any] | None
    future: asyncio.Future
    retry_transport: bool = True


@dataclass
class _OwnerState:
    task: asyncio.Task | None = None
    queue: asyncio.Queue | None = None
    ready: asyncio.Event | None = None
    session: ClientSession | None = None
    stack: AsyncExitStack | None = None
    error: Exception | None = None
    closed: bool = False


class MCPClient:
    """Persistent MCP session against one streamable-http endpoint."""

    def __init__(self, url: str, *, timeout: float = 30.0) -> None:
        self.url = url
        self.timeout = timeout
        self._owner: _OwnerState | None = None
        self._connect_lock = asyncio.Lock()

    # -- public API -------------------------------------------------------

    @property
    def connected(self) -> bool:
        """True while the owner task holds a live, initialized session."""
        return self._ready_owner() is not None

    async def connect(self, retries: int = 20, delay: float = 0.5) -> None:
        """Start the owner task and wait until it is connected; idempotent."""
        async with self._connect_lock:
            if self._ready_owner() is not None:
                return
            if self._owner is not None:
                await self._shutdown_owner(self._owner)

            attempts = max(1, int(retries))
            last_error: Exception | None = None
            for attempt in range(attempts):
                owner = _OwnerState(
                    queue=asyncio.Queue(),
                    ready=asyncio.Event(),
                )
                owner.task = asyncio.create_task(
                    self._owner_main(owner), name="mcp-client-owner"
                )
                self._owner = owner

                await owner.ready.wait()
                if owner.error is None and not owner.task.done():
                    return

                last_error = owner.error or MCPTransportError(
                    "MCP owner task exited during startup"
                )
                logger.warning(
                    "MCP connect attempt %d/%d failed (%s)",
                    attempt + 1,
                    attempts,
                    type(last_error).__name__,
                )
                await self._shutdown_owner(owner)

                if attempt + 1 < attempts and delay > 0:
                    await asyncio.sleep(delay)

            if last_error is None:  # pragma: no cover - defensive
                raise MCPTransportError("MCP client could not connect")
            raise last_error

    async def close(self) -> None:
        """Stop the owner task and close every entered context; idempotent."""
        async with self._connect_lock:
            owner = self._owner
            self._owner = None
            if owner is not None:
                await self._shutdown_owner(owner)

    async def list_tools(self) -> list[str]:
        """Return the tool names advertised by the server."""
        owner = await self._ensure_owner()
        return await self._submit(
            owner, kind="list_tools", name=None, arguments=None
        )

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        retry_transport: bool = True,
    ) -> dict[str, Any] | list[Any]:
        """Call one tool, optionally reconnect once on transport failure, parse JSON.

        ``retry_transport=True`` (the default) keeps the historical behaviour:
        one reconnect + one automatic replay after a transport/session failure.
        Pass ``retry_transport=False`` for a side-effecting tool that must never
        be replayed automatically (e.g. claim verification); the transport error
        is then surfaced to the caller immediately, without reconnecting.

        Persistence/detail/verification tools return JSON objects, while the
        recall tools return JSON arrays; both are returned decoded.
        """
        if not isinstance(name, str) or not name.strip():
            raise ValueError("tool name must be a non-empty string")
        owner = await self._ensure_owner()
        return await self._submit(
            owner,
            kind="call_tool",
            name=name,
            arguments=dict(arguments or {}),
            retry_transport=bool(retry_transport),
        )

    # -- owner/lifecycle internals ---------------------------------------

    def _ready_owner(self) -> _OwnerState | None:
        owner = self._owner
        if owner is None or owner.task is None:
            return None
        if owner.error is not None or owner.task.done() or not owner.ready.is_set():
            return None
        return owner

    async def _ensure_owner(self) -> _OwnerState:
        owner = self._ready_owner()
        if owner is not None:
            return owner
        await self.connect()
        owner = self._ready_owner()
        if owner is None:  # pragma: no cover - connect() only returns when ready
            raise MCPTransportError("MCP client is not connected")
        return owner

    async def _submit(
        self,
        owner: _OwnerState,
        *,
        kind: str,
        name: str | None,
        arguments: dict[str, Any] | None,
        retry_transport: bool = True,
    ) -> Any:
        future: asyncio.Future = asyncio.get_running_loop().create_future()
        request = _Request(
            kind=kind,
            name=name,
            arguments=arguments,
            future=future,
            retry_transport=retry_transport,
        )
        await owner.queue.put(request)
        # The owner may have closed between our readiness check and this put;
        # never wait on a request that no task will consume.
        if owner.closed and not future.done():
            future.set_exception(self._closed_error(owner))
        return await future

    @staticmethod
    def _closed_error(owner: _OwnerState) -> MCPTransportError:
        detail = (
            f" ({type(owner.error).__name__})" if owner.error is not None else ""
        )
        return MCPTransportError(f"MCP connection closed{detail}")

    async def _shutdown_owner(self, owner: _OwnerState) -> None:
        if self._owner is owner:
            self._owner = None
        task = owner.task
        if task is None:
            return
        if not task.done():
            owner.queue.put_nowait(None)
        try:
            await task
        except asyncio.CancelledError:
            raise

    # -- owner task -------------------------------------------------------

    async def _owner_main(self, owner: _OwnerState) -> None:
        try:
            await self._open_connection(owner)
            owner.ready.set()
            await self._consume(owner)
        except asyncio.CancelledError:
            owner.error = MCPTransportError("MCP client owner task was cancelled")
            self._fail_queue(owner, owner.error)
            raise
        except Exception as exc:  # noqa: BLE001 - surfaced to queued callers
            owner.error = exc
            self._fail_queue(owner, exc)
        finally:
            owner.session = None
            owner.closed = True
            await self._close_connection(owner)
            owner.ready.set()

    async def _consume(self, owner: _OwnerState) -> None:
        while True:
            request = await owner.queue.get()
            if request is None:
                return
            if request.future.cancelled():
                continue
            try:
                payload = await self._invoke(owner, request)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - reported to that caller
                self._set_exception(request.future, exc)
            else:
                self._set_result(request.future, payload)

    async def _invoke(self, owner: _OwnerState, request: _Request) -> Any:
        attempts = 0
        while True:
            session = owner.session
            try:
                if session is None:
                    raise MCPTransportError("MCP session is closed")
                if request.kind == "list_tools":
                    result = await session.list_tools()
                else:
                    result = await session.call_tool(
                        request.name or "", request.arguments or {}
                    )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - classified below
                if (
                    not request.retry_transport
                    or not _is_transport_error(exc)
                    or attempts >= 1
                ):
                    raise
                attempts += 1
                logger.warning(
                    "MCP transport call failed (%s); reconnecting once",
                    type(exc).__name__,
                )
                await self._reopen(owner)
                continue
            break

        if request.kind == "list_tools":
            return [tool.name for tool in result.tools]
        if getattr(result, "is_error", False):
            # Tool-level error: a well-formed response, never a reconnect.
            raise MCPToolError(request.name, self._result_text(result))
        return self._decode_result(request.name, result)

    async def _open_connection(self, owner: _OwnerState) -> ClientSession:
        stack = AsyncExitStack()
        http_client = httpx2.AsyncClient(timeout=httpx2.Timeout(self.timeout))
        try:
            # The SDK only closes clients it created itself, so enter ours into
            # the same stack (LIFO: it is closed after the transport/session).
            await stack.enter_async_context(http_client)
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
        owner.stack = stack
        owner.session = session
        return session

    async def _close_connection(self, owner: _OwnerState) -> None:
        stack, owner.stack = owner.stack, None
        owner.session = None
        if stack is None:
            return
        try:
            await stack.aclose()
        except Exception as exc:  # noqa: BLE001 - teardown is best effort
            logger.debug("MCP teardown raised %s", type(exc).__name__)

    async def _reopen(self, owner: _OwnerState) -> ClientSession:
        await self._close_connection(owner)
        try:
            return await self._open_connection(owner)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - surfaced as transport error
            raise MCPTransportError(
                f"MCP reconnect failed ({type(exc).__name__})"
            ) from exc

    # -- result helpers ---------------------------------------------------

    @staticmethod
    def _set_result(future: asyncio.Future, payload: Any) -> None:
        if not future.done():
            future.set_result(payload)

    @staticmethod
    def _set_exception(future: asyncio.Future, exc: Exception) -> None:
        if not future.done():
            future.set_exception(exc)

    @classmethod
    def _fail_queue(cls, owner: _OwnerState, exc: Exception) -> None:
        while True:
            try:
                request = owner.queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            if request is not None:
                cls._set_exception(request.future, exc)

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
