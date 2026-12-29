"""Tracing facade: Langfuse when configured, sanitized local JSONL always.

Design §9.2 requires tracing to be fail-open: no keys / no network / SDK error
must never interrupt the agent flow.  Two rules keep that promise:

1. every local JSONL write is best-effort (filesystem errors are swallowed);
2. Langfuse export is wrapped in ``try/except`` per span/event, and any SDK
   problem simply leaves the JSONL record as the trace of record.

``safe_payload`` recursively drops the private fields that must never leave the
process (``secret_clue`` / ``contact_info`` / ``contact_info_enc`` /
``api_key`` / ``authorization``) and truncates long strings.
"""
from __future__ import annotations

import json
import logging
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..config import Settings

try:  # Langfuse is optional at runtime (tracing must never block boot).
    from langfuse import Langfuse
except Exception:  # pragma: no cover - depends on installed extras
    Langfuse = None  # type: ignore[assignment,misc]

try:  # LangGraph HITL pause signal; control flow, not a span error.
    from langgraph.errors import GraphBubbleUp as _GraphBubbleUp
except Exception:  # pragma: no cover
    _GraphBubbleUp = None  # type: ignore[assignment,misc]

logger = logging.getLogger(__name__)

_SENSITIVE_KEYS = {
    "secret_clue",
    "contact_info",
    "contact_info_enc",
    "api_key",
    "authorization",
}
_MAX_STRING = 500
_MAX_ERROR_STRING = 200
_DEFAULT_TRACE_LOG_PATH = "logs/traces.jsonl"

# Exception/validation messages can echo private values ("contact_info=...",
# "secret_clue=...").  Redact the whole key=value fragment before the text is
# written to JSONL or exported to Langfuse.
_SENSITIVE_ASSIGNMENT = re.compile(
    r"(?i)(contact_info_enc|contact_info|secret_clue|authorization|api_key)"
    r"['\"]?\s*[=:]\s*"
    r"(?:'[^']*'|\"[^\"]*\"|[^\n,;)\]}]*)"
)


def _redact_text(value: Any, *, max_string: int = _MAX_ERROR_STRING) -> str:
    """Redact ``sensitive_key=value`` fragments, then truncate like safe_payload."""
    redacted = _SENSITIVE_ASSIGNMENT.sub(
        lambda match: f"{match.group(1)}<redacted>", str(value)
    )
    sanitized = safe_payload(redacted, max_string=max_string)
    return sanitized if isinstance(sanitized, str) else str(sanitized)[:max_string]


def _is_sensitive(key: Any) -> bool:
    return str(key).strip().lower() in _SENSITIVE_KEYS


def safe_payload(value: Any, *, max_string: int = _MAX_STRING) -> Any:
    """Recursively drop private keys and truncate long strings."""
    if isinstance(value, dict):
        return {
            key: safe_payload(item, max_string=max_string)
            for key, item in value.items()
            if not _is_sensitive(key)
        }
    if isinstance(value, (list, tuple, set)):
        return [safe_payload(item, max_string=max_string) for item in value]
    if isinstance(value, str):
        return value[:max_string]
    if value is None or isinstance(value, (bool, int, float)):
        return value

    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        try:
            return safe_payload(model_dump(), max_string=max_string)
        except Exception:  # pragma: no cover - defensive for odd objects
            return None

    try:
        return str(value)[:max_string]
    except Exception:  # pragma: no cover - defensive for odd objects
        return None


def _is_graph_interrupt(exc_type: Any, exc: Any) -> bool:
    if exc_type is None:
        return False
    if _GraphBubbleUp is not None and isinstance(exc, _GraphBubbleUp):
        return True
    return exc_type.__name__ in {"GraphInterrupt", "GraphBubbleUp"}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class _SpanContext:
    def __init__(self, tracer: "Tracer", name: str, metadata: dict[str, Any] | None):
        self._tracer = tracer
        self._name = name
        self._metadata = safe_payload(metadata or {})
        self._output: Any = None
        self._started_at = 0.0
        self._langfuse_cm: Any = None
        self._langfuse_span: Any = None

    def set_output(self, payload: dict[str, Any]) -> None:
        """Attach a sanitized output payload to the span."""
        self._output = safe_payload(payload)
        if self._langfuse_span is None:
            return
        try:
            self._langfuse_span.update(output=self._output)
        except Exception as exc:  # pragma: no cover - SDK/network issue
            logger.warning("Langfuse span output export failed: %s", exc)

    async def __aenter__(self) -> "_SpanContext":
        self._started_at = time.perf_counter()
        if self._tracer.langfuse_client is not None:
            try:
                self._langfuse_cm = (
                    self._tracer.langfuse_client.start_as_current_observation(
                        as_type="span",
                        name=self._name,
                        input=self._metadata,
                    )
                )
                self._langfuse_span = self._langfuse_cm.__enter__()
            except Exception as exc:
                logger.warning(
                    "Langfuse span start failed; falling back to JSONL only: %s", exc
                )
                self._langfuse_cm = None
                self._langfuse_span = None
        return self

    async def __aexit__(self, exc_type, exc, traceback) -> bool:
        latency_ms = round((time.perf_counter() - self._started_at) * 1000, 3)
        interrupted = _is_graph_interrupt(exc_type, exc)
        is_error = exc_type is not None and not interrupted
        raw_error = f"{exc_type.__name__}: {exc}" if is_error else None
        error = _redact_text(raw_error) if raw_error is not None else None
        output = (
            self._output
            if self._output is not None or not interrupted
            else {"interrupted": True}
        )

        if self._langfuse_span is not None:
            try:
                if is_error:
                    self._langfuse_span.update(
                        level="ERROR",
                        status_message=_redact_text(str(exc)),
                    )
                elif interrupted and self._output is None:
                    self._langfuse_span.update(output=output)
                exit_args = (exc_type, exc, traceback) if is_error else (None, None, None)
                self._langfuse_cm.__exit__(*exit_args)
            except Exception as export_error:  # pragma: no cover - SDK issue
                logger.warning("Langfuse span export failed: %s", export_error)

        self._tracer._write_record(
            {
                "type": "span",
                "name": self._name,
                "metadata": self._metadata,
                "output": output,
                "latency_ms": latency_ms,
                "error": error,
            }
        )
        return False


class Tracer:
    """Trace writer used by every graph node (``async with tracer.span(...)``)."""

    def __init__(
        self,
        *,
        trace_log_path: str | Path = _DEFAULT_TRACE_LOG_PATH,
        langfuse_client: Any = None,
        trace_id: str | None = None,
    ) -> None:
        self.trace_id = trace_id or str(uuid.uuid4())
        self.trace_log_path = Path(trace_log_path) if trace_log_path else Path(
            _DEFAULT_TRACE_LOG_PATH
        )
        self.langfuse_client = langfuse_client

    def span(
        self, name: str, *, metadata: dict[str, Any] | None = None
    ) -> _SpanContext:
        """Return an async context manager recording latency/output locally."""
        return _SpanContext(self, name, metadata)

    def event(self, name: str, payload: dict[str, Any] | None = None) -> None:
        """Record a point-in-time event (best-effort Langfuse + JSONL)."""
        safe = safe_payload(payload or {})
        if self.langfuse_client is not None:
            try:
                self.langfuse_client.create_event(name=name, input=safe)
            except Exception as exc:
                logger.warning(
                    "Langfuse event export failed; JSONL record kept: %s", exc
                )
        self._write_record({"type": "event", "name": name, "payload": safe})

    def _write_record(self, record: dict[str, Any]) -> None:
        row = {
            "trace_id": self.trace_id,
            "timestamp": _utc_now(),
            **record,
        }
        try:
            self.trace_log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.trace_log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        except Exception as exc:  # pragma: no cover - filesystem failure
            logger.warning(
                "local trace write failed (%s): %s", self.trace_log_path, exc
            )


def build_tracer(settings: Settings) -> Tracer:
    """Build a tracer; never raises, Langfuse remains strictly optional."""
    log_path = settings.trace_log_path or _DEFAULT_TRACE_LOG_PATH
    langfuse_client: Any = None

    try:
        if (
            Langfuse is not None
            and settings.langfuse_public_key.strip()
            and settings.langfuse_secret_key.strip()
        ):
            langfuse_client = Langfuse(
                public_key=settings.langfuse_public_key,
                secret_key=settings.langfuse_secret_key,
                host=settings.langfuse_host or "https://cloud.langfuse.com",
            )
    except Exception as exc:
        logger.warning(
            "Langfuse initialization failed; using local JSONL tracing: %s", exc
        )
        langfuse_client = None

    try:
        return Tracer(trace_log_path=log_path, langfuse_client=langfuse_client)
    except Exception:  # pragma: no cover - defensive, Path cannot realistically fail
        return Tracer(langfuse_client=None)
