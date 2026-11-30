"""In-process TTL caches for secrets that must never reach a checkpoint.

Design §5.1 / §7.1 hard privacy boundary:

- Graph A state only carries a random ``pending_ref``.  The API keeps the
  plaintext ``contact_info`` / ``secret_clue`` in :class:`PendingSecretCache`
  and ``persist_item`` pops them exactly once right before the MCP persistence
  call, so neither value can be serialized by LangGraph.
- Graph B (Task 7) will keep the unlocked contact in :class:`UnlockCache` and
  only expose it to the SSE client after a passed verification.

Both caches use a monotonic clock (wall-clock changes never extend a TTL) and a
``threading.Lock`` so reads/writes are safe from the API, graph and SSE tasks.
"""
from __future__ import annotations

import threading
from time import monotonic

_DEFAULT_SECRET_TTL_SECONDS = 600
_DEFAULT_UNLOCK_TTL_SECONDS = 120


class PendingPostExpired(RuntimeError):
    """The pending contact/clue is gone (TTL expired or already consumed).

    Graph A raises this from ``persist_item`` when the API-staged secrets are
    absent; callers should surface a clear "please repost" error instead of
    retrying the same thread.
    """


class _TTLCache:
    """Thread-safe ``key -> value`` cache with a monotonic TTL."""

    def __init__(self, ttl_seconds: float) -> None:
        if float(ttl_seconds) <= 0:
            raise ValueError("ttl_seconds must be positive")
        self.ttl_seconds = float(ttl_seconds)
        self._lock = threading.Lock()
        self._entries: dict[str, tuple[object, float]] = {}

    def put_value(self, key: str, value: object) -> None:
        expires_at = monotonic() + self.ttl_seconds
        with self._lock:
            self._entries[str(key)] = (value, expires_at)

    def pop_value(self, key: str) -> object | None:
        """Remove and return the value; expired entries behave as missing."""
        lookup = str(key)
        with self._lock:
            entry = self._entries.pop(lookup, None)
        if entry is None:
            return None
        value, expires_at = entry
        if monotonic() >= expires_at:
            return None
        return value

    def has_value(self, key: str) -> bool:
        """True when the key exists and has not expired (never consumes)."""
        lookup = str(key)
        with self._lock:
            entry = self._entries.get(lookup)
        if entry is None:
            return False
        return monotonic() < entry[1]

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


class PendingSecretCache(_TTLCache):
    """Holds one post's contact/clue between ``POST /posts`` and ``persist_item``."""

    def __init__(self, ttl_seconds: float = _DEFAULT_SECRET_TTL_SECONDS) -> None:
        super().__init__(ttl_seconds)

    def put(
        self,
        ref: str,
        contact_info: str,
        secret_clue: str | None = None,
    ) -> None:
        """Stage one post's secrets under its random ``pending_ref``."""
        self.put_value(ref, (str(contact_info), secret_clue))

    def pop(self, ref: str) -> tuple[str, str | None] | None:
        """Consume the staged secrets once; ``None`` once expired/consumed."""
        value = self.pop_value(ref)
        if not isinstance(value, tuple) or len(value) != 2:
            return None
        contact_info, secret_clue = value
        return str(contact_info), secret_clue

    def has(self, ref: str) -> bool:
        """True while the staged secrets are still available (non-consuming).

        The API uses this before resuming a paused Graph A thread: a consumed or
        expired ref can only fail inside ``persist_item`` with
        ``PendingPostExpired`` after the SSE stream already started, so the
        resume endpoint must return HTTP 410 up front instead.
        """
        return self.has_value(ref)


class UnlockCache(_TTLCache):
    """Holds a passed claim's plaintext contact for at most ``ttl_seconds``.

    Task 6 only creates the class; Graph B (Task 7) is the writer/consumer.
    """

    def __init__(self, ttl_seconds: float = _DEFAULT_UNLOCK_TTL_SECONDS) -> None:
        super().__init__(ttl_seconds)

    def put(self, claim_id: str, contact: str) -> None:
        """Stage the unlocked contact for one passed claim."""
        self.put_value(claim_id, str(contact))

    def pop(self, claim_id: str) -> str | None:
        """Consume the unlocked contact once; ``None`` once expired/consumed."""
        value = self.pop_value(claim_id)
        if value is None:
            return None
        return str(value)
