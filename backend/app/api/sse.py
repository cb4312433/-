"""Server-Sent Events primitives for the async gateway (Task 8).

The gateway hand-writes the SSE framing instead of using ``sse-starlette`` so
the wire format is fully under our control (design §7.1: ``event: start`` / ``node``
/ ``interrupt`` / ``done`` / ``error`` with one JSON ``data:`` line per event).

Privacy rule: only public payloads are ever formatted here; the decrypted claim
contact is placed in exactly one ``done`` event and nowhere else.
"""
from __future__ import annotations

import json
from collections.abc import AsyncIterator, Mapping
from typing import Any

from fastapi.responses import StreamingResponse

SSE_HEADERS: dict[str, str] = {
    "Cache-Control": "no-cache",
    "X-Accel-Buffering": "no",
}

# Only exception *classes* are mapped to safe, fixed messages.  Exception
# messages are never forwarded because provider/graph text may echo user input
# (and therefore secrets) in an unbounded, unredactable way.
SAFE_ERROR_MESSAGES: dict[str, str] = {
    "PendingPostExpired": "发帖内容已过期，请重新发帖。",
    "ManualApprovalForbidden": "该操作仅在演示模式下可用。",
    "ClaimNotFound": "目标物品不存在或已被删除。",
    "ClaimConflict": "该物品已被他人抢先认领。",
}


def format_sse(event: str, data: Mapping[str, Any] | None = None) -> str:
    """Format one SSE event (``json.dumps`` keeps newlines escaped)."""
    payload = json.dumps(
        dict(data) if data is not None else {},
        ensure_ascii=False,
        default=str,
        separators=(",", ":"),
    )
    return f"event: {event}\ndata: {payload}\n\n"


def safe_error_payload(exc: BaseException) -> dict[str, str]:
    """Return a secret-free error payload keyed only by exception class."""
    name = type(exc).__name__
    return {
        "code": name,
        "message": SAFE_ERROR_MESSAGES.get(name, "请求处理失败，请稍后重试。"),
    }


def sse_response(events: AsyncIterator[str]) -> StreamingResponse:
    """Wrap an event generator in the SSE response with proxy-buffering headers."""
    return StreamingResponse(
        events,
        media_type="text/event-stream",
        headers=dict(SSE_HEADERS),
    )


__all__ = [
    "SAFE_ERROR_MESSAGES",
    "SSE_HEADERS",
    "format_sse",
    "safe_error_payload",
    "sse_response",
]
