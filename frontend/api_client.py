"""Synchronous REST/SSE client for the Task 8 FastAPI gateway (Task 9).

Import safety: importing this module creates no HTTP client and reads no
network resource.  ``BACKEND_URL`` is resolved only when a
:class:`BackendClient` is constructed, so Streamlit can import the console
without a reachable backend.
"""
from __future__ import annotations

import json
import os
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

import httpx

DEFAULT_BACKEND_URL = "http://127.0.0.1:8100"
DEFAULT_TIMEOUT_SECONDS = 30.0


@dataclass(frozen=True, slots=True)
class SSEEvent:
    """One parsed server-sent event (``event:`` name + JSON ``data:`` object)."""

    event: str
    data: dict[str, Any]


class BackendError(RuntimeError):
    """Documented HTTP failure from the backend (status + parsed ``detail``)."""

    def __init__(self, status_code: int, detail: str, *, url: str = "") -> None:
        self.status_code = status_code
        self.detail = detail
        self.url = url
        super().__init__(f"HTTP {status_code}: {detail}")


def _decode_event(event_name: str, data_lines: list[str]) -> SSEEvent | None:
    """Join ``data:`` lines, JSON-decode, and ignore malformed/non-object data."""
    payload = "\n".join(data_lines)
    name = event_name or "message"
    if not payload:
        return None
    try:
        decoded = json.loads(payload)
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(decoded, dict):
        return None
    return SSEEvent(event=name, data=decoded)


def parse_sse_lines(lines: Iterable[str]) -> Iterator[SSEEvent]:
    """Parse the gateway's ``event:``/``data:`` SSE framing line by line.

    Handles multiple ``data:`` lines (joined with ``\\n`` before JSON decoding),
    heartbeat/comment lines (``: ping``), unknown fields (``id:``/``retry:``),
    blank-line event separators and a final unterminated block.  Malformed or
    non-object JSON is skipped rather than raising, so one bad frame cannot
    break the whole stream.
    """
    event_name = ""
    data_lines: list[str] = []

    def take_event() -> SSEEvent | None:
        nonlocal event_name, data_lines
        parsed = _decode_event(event_name, data_lines)
        event_name = ""
        data_lines = []
        return parsed

    for raw_line in lines:
        line = raw_line.rstrip("\r\n")
        if not line:
            parsed = take_event()
            if parsed is not None:
                yield parsed
            continue
        if line.startswith(":"):
            continue
        field, separator, value = line.partition(":")
        if not separator:
            continue
        if value.startswith(" "):
            value = value[1:]
        if field == "event":
            event_name = value
        elif field == "data":
            data_lines.append(value)
        # Unknown fields (id/retry/...) are deliberately ignored.

    parsed = take_event()
    if parsed is not None:
        yield parsed


def _error_detail(response: httpx.Response) -> str:
    """Turn FastAPI's ``{"detail": ...}`` body into one readable string."""
    try:
        payload = response.json()
    except ValueError:
        payload = None
    detail = payload.get("detail") if isinstance(payload, dict) else None
    if isinstance(detail, str) and detail:
        return detail
    if isinstance(detail, list):
        parts: list[str] = []
        for item in detail:
            if isinstance(item, dict):
                loc = ".".join(
                    str(part)
                    for part in item.get("loc", ())
                    if str(part) not in {"body", "query", "path"}
                )
                message = str(item.get("msg") or item.get("type") or "invalid value")
                parts.append(f"{loc}: {message}" if loc else message)
            else:
                parts.append(str(item))
        if parts:
            return "; ".join(parts)
    if detail is not None:
        return json.dumps(detail, ensure_ascii=False)
    text = response.text.strip()
    if text:
        return text[:300]
    return f"HTTP {response.status_code} {response.reason_phrase}"


class BackendClient:
    """Thin synchronous wrapper over the gateway REST/SSE endpoints.

    ``client`` is an injection seam for tests (``httpx.MockTransport``); when
    omitted the client owns a real :class:`httpx.Client`.  Requests are built
    with absolute URLs, so an injected client needs no ``base_url``.
    """

    def __init__(
        self, base_url: str | None = None, *, client: httpx.Client | None = None
    ) -> None:
        resolved = (
            base_url or os.getenv("BACKEND_URL") or DEFAULT_BACKEND_URL
        ).strip()
        self.base_url = resolved.rstrip("/") or DEFAULT_BACKEND_URL
        # The console talks to a local demo backend, so never inherit host
        # proxy settings (a malformed NO_PROXY entry otherwise breaks client
        # construction before any request is made).
        self._client = client if client is not None else httpx.Client(
            timeout=httpx.Timeout(DEFAULT_TIMEOUT_SECONDS, connect=5.0),
            trust_env=False,
        )

    # -- lifecycle ---------------------------------------------------------

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> BackendClient:
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.close()

    # -- internals ---------------------------------------------------------

    def _url(self, path: str) -> str:
        return f"{self.base_url}{path}"

    @staticmethod
    def _ensure_ok(response: httpx.Response, url: str) -> None:
        if 200 <= response.status_code < 300:
            return
        raise BackendError(
            response.status_code, _error_detail(response), url=url
        )

    def _json(self, response: httpx.Response, url: str, *, expected: type) -> Any:
        self._ensure_ok(response, url)
        try:
            payload = response.json()
        except ValueError as exc:
            raise BackendError(
                response.status_code, "backend returned invalid JSON", url=url
            ) from exc
        if not isinstance(payload, expected):
            raise BackendError(
                response.status_code, "backend returned an unexpected payload", url=url
            )
        return payload

    def _stream(self, path: str, payload: dict[str, Any]) -> Iterator[SSEEvent]:
        url = self._url(path)
        with self._client.stream(
            "POST", url, json=payload, timeout=None
        ) as response:
            if not (200 <= response.status_code < 300):
                response.read()
                raise BackendError(
                    response.status_code, _error_detail(response), url=url
                )
            yield from parse_sse_lines(response.iter_lines())

    # -- endpoints ---------------------------------------------------------

    def post_stream(self, payload: dict) -> Iterator[SSEEvent]:
        """``POST /posts``: stream Graph A events until interrupt/done/error."""
        return self._stream("/posts", payload)

    def resume_stream(
        self, thread_id: str, answer: str, manual_approve: bool = False
    ) -> Iterator[SSEEvent]:
        """``POST /threads/{id}/resume``: stream the resumed graph's events."""
        path = f"/threads/{quote(str(thread_id), safe=':')}/resume"
        return self._stream(
            path,
            {"answer": answer, "manual_approve": bool(manual_approve)},
        )

    def claim(self, payload: dict) -> dict:
        """``POST /claims``; 409/404/422/403 become :class:`BackendError`."""
        url = self._url("/claims")
        response = self._client.post(url, json=payload, timeout=DEFAULT_TIMEOUT_SECONDS)
        return self._json(response, url, expected=dict)

    def thread(self, thread_id: str) -> dict:
        """``GET /threads/{thread_id}`` (refresh-safe recovery)."""
        url = self._url(f"/threads/{quote(str(thread_id), safe=':')}")
        response = self._client.get(url, timeout=DEFAULT_TIMEOUT_SECONDS)
        return self._json(response, url, expected=dict)

    def items(
        self,
        post_type: str | None = None,
        status: str | None = None,
        limit: int = 50,
        *,
        q: str | None = None,
        category: str | None = None,
    ) -> list[dict]:
        """``GET /items`` with optional filters; returns public item dicts."""
        params: dict[str, Any] = {"limit": limit}
        if post_type is not None:
            params["post_type"] = post_type
        if status is not None:
            params["status"] = status
        if q is not None and q.strip():
            params["q"] = q.strip()
        if category is not None and category.strip():
            params["category"] = category.strip()
        url = self._url("/items")
        response = self._client.get(
            url, params=params, timeout=DEFAULT_TIMEOUT_SECONDS
        )
        return self._json(response, url, expected=list)

    def get_item(self, item_id: str) -> dict:
        """``GET /items/{item_id}`` public detail (never contains secrets)."""
        url = self._url(f"/items/{quote(str(item_id), safe='')}")
        response = self._client.get(url, timeout=DEFAULT_TIMEOUT_SECONDS)
        return self._json(response, url, expected=dict)

    def eval_report(self) -> dict | None:
        """``GET /eval/report``; 404 means the Task 10 report was never generated."""
        url = self._url("/eval/report")
        response = self._client.get(url, timeout=DEFAULT_TIMEOUT_SECONDS)
        if response.status_code == 404:
            return None
        return self._json(response, url, expected=dict)

    def upload_image(
        self, filename: str, data: bytes, content_type: str
    ) -> str:
        """``POST /uploads`` multipart; returns the ``image_path`` for ``/posts``."""
        url = self._url("/uploads")
        response = self._client.post(
            url,
            files={
                "file": (
                    filename,
                    data,
                    content_type or "application/octet-stream",
                )
            },
            timeout=DEFAULT_TIMEOUT_SECONDS,
        )
        payload = self._json(response, url, expected=dict)
        image_path = payload.get("image_path")
        if not isinstance(image_path, str) or not image_path:
            raise BackendError(
                response.status_code, "upload response has no image_path", url=url
            )
        return image_path


__all__ = [
    "BackendClient",
    "BackendError",
    "DEFAULT_BACKEND_URL",
    "SSEEvent",
    "parse_sse_lines",
]
