"""TDD tests for the tracing facade (Task 2).

The tracer must always write sanitized JSONL locally, never leak
``secret_clue``/``contact_info`` values, and never raise even when Langfuse or
the filesystem fails.
"""
from __future__ import annotations

import json

import pytest

from backend.app.config import Settings
from backend.app.services.tracing import Tracer, build_tracer, safe_payload


def _records(path) -> list[dict]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


class _FakeSpan:
    def __init__(self):
        self.updates: list[dict] = []

    def update(self, **kwargs):
        self.updates.append(kwargs)


class _FakeContextManager:
    def __init__(self, span: _FakeSpan):
        self.span = span

    def __enter__(self) -> _FakeSpan:
        return self.span

    def __exit__(self, *exc_info) -> bool:
        return False


class _FakeLangfuse:
    def __init__(self):
        self.observations: list[dict] = []
        self.events: list[dict] = []
        self.spans: list[_FakeSpan] = []

    def start_as_current_observation(self, **kwargs):
        self.observations.append(kwargs)
        span = _FakeSpan()
        self.spans.append(span)
        return _FakeContextManager(span)

    def create_event(self, **kwargs):
        self.events.append(kwargs)


class _BrokenLangfuse:
    def start_as_current_observation(self, **kwargs):
        raise RuntimeError("langfuse unavailable")

    def create_event(self, **kwargs):
        raise RuntimeError("langfuse unavailable")


async def test_span_writes_jsonl_with_latency_and_sanitized_output(tmp_path):
    log_path = tmp_path / "traces.jsonl"
    tracer = Tracer(trace_log_path=str(log_path), trace_id="trace-span")

    async with tracer.span(
        "extract_attributes",
        metadata={
            "raw_text": "黑色耳机",
            "secret_clue": "金色贴纸",
            "contact_info": "13800001111",
        },
    ) as span:
        span.set_output(
            {
                "category": "电子数码",
                "secret_clue": "金色贴纸",
                "contact_info_enc": "ciphertext-value",
                "api_key": "sk-live-value",
            }
        )

    raw = log_path.read_text(encoding="utf-8")
    assert "金色贴纸" not in raw
    assert "13800001111" not in raw
    assert "ciphertext-value" not in raw
    assert "sk-live-value" not in raw
    assert "secret_clue" not in raw
    assert "contact_info" not in raw

    records = _records(log_path)
    assert len(records) == 1
    record = records[0]
    assert record["trace_id"] == "trace-span"
    assert record["type"] == "span"
    assert record["name"] == "extract_attributes"
    assert record["metadata"]["raw_text"] == "黑色耳机"
    assert record["output"] == {"category": "电子数码"}
    assert isinstance(record["latency_ms"], float)
    assert record["latency_ms"] >= 0.0
    assert isinstance(record["timestamp"], str)


def test_event_writes_sanitized_jsonl_record(tmp_path):
    log_path = tmp_path / "traces.jsonl"
    tracer = Tracer(trace_log_path=str(log_path), trace_id="trace-event")

    tracer.event(
        "match_candidates",
        {
            "count": 2,
            "secret_clue": "蓝色贴纸",
            "contact_info": "13800001111",
        },
    )

    raw = log_path.read_text(encoding="utf-8")
    assert "蓝色贴纸" not in raw
    assert "13800001111" not in raw

    records = _records(log_path)
    assert len(records) == 1
    assert records[0]["type"] == "event"
    assert records[0]["name"] == "match_candidates"
    assert records[0]["payload"] == {"count": 2}


def test_safe_payload_drops_nested_secrets_and_truncates_long_strings():
    payload = safe_payload(
        {
            "secret_clue": "金色贴纸",
            "contact_info": {"phone": "13800001111"},
            "contact_info_enc": "ciphertext",
            "api_key": "sk-live",
            "authorization": "Bearer sk-live",
            "nested": {"secret_clue": "nested-secret", "visible": "ok"},
            "items": [{"contact_info": "13800001111"}, {"ok": True}],
            "long": "x" * 600,
        }
    )

    assert "secret_clue" not in payload
    assert "contact_info" not in payload
    assert "contact_info_enc" not in payload
    assert "api_key" not in payload
    assert "authorization" not in payload
    assert payload["nested"] == {"visible": "ok"}
    assert payload["items"] == [{}, {"ok": True}]
    assert payload["long"] == "x" * 500


async def test_langfuse_failure_falls_back_to_jsonl_without_raising(tmp_path):
    log_path = tmp_path / "traces.jsonl"
    tracer = Tracer(
        trace_log_path=str(log_path),
        trace_id="trace-fallback",
        langfuse_client=_BrokenLangfuse(),
    )

    async with tracer.span("extract_attributes", metadata={"raw_text": "黑色耳机"}) as span:
        span.set_output({"category": "电子数码"})
    tracer.event("match_candidates", {"count": 1})

    records = _records(log_path)
    assert len(records) == 2
    assert records[0]["trace_id"] == "trace-fallback"
    assert records[1]["type"] == "event"


async def test_jsonl_write_failure_never_raises(tmp_path):
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("x", encoding="utf-8")
    tracer = Tracer(trace_log_path=str(blocker / "traces.jsonl"))

    async with tracer.span("extract_attributes") as span:
        span.set_output({"category": "电子数码"})
    tracer.event("match_candidates", {"count": 1})


async def test_langfuse_span_export_receives_sanitized_payload(tmp_path):
    fake = _FakeLangfuse()
    tracer = Tracer(
        trace_log_path=str(tmp_path / "traces.jsonl"),
        trace_id="trace-langfuse",
        langfuse_client=fake,
    )

    async with tracer.span(
        "extract_attributes", metadata={"raw_text": "黑色耳机", "secret_clue": "金色贴纸"}
    ) as span:
        span.set_output({"category": "电子数码", "contact_info": "13800001111"})
    tracer.event("match_candidates", {"count": 1, "api_key": "sk-live"})

    assert fake.observations[0]["as_type"] == "span"
    assert fake.observations[0]["name"] == "extract_attributes"
    assert fake.observations[0]["input"] == {"raw_text": "黑色耳机"}
    assert fake.spans[0].updates[-1]["output"] == {"category": "电子数码"}
    assert fake.events[0]["input"] == {"count": 1}


async def test_exception_text_is_redacted_in_jsonl_and_langfuse(tmp_path):
    fake = _FakeLangfuse()
    log_path = tmp_path / "traces.jsonl"
    tracer = Tracer(
        trace_log_path=str(log_path),
        trace_id="trace-redact",
        langfuse_client=fake,
    )

    class BoomError(Exception):
        pass

    with pytest.raises(BoomError):
        async with tracer.span("extract_attributes", metadata={}):
            raise BoomError(
                "validation failed: contact_info=13800001111, "
                "secret_clue=金色贴纸"
            )

    raw = log_path.read_text(encoding="utf-8")
    assert "13800001111" not in raw
    assert "金色贴纸" not in raw

    record = _records(log_path)[0]
    assert record["error"].startswith("BoomError: ")
    assert "13800001111" not in record["error"]
    assert "金色贴纸" not in record["error"]
    assert len(record["error"]) <= 200

    status_updates = [
        update for update in fake.spans[0].updates if "status_message" in update
    ]
    assert status_updates
    status_message = status_updates[-1]["status_message"]
    assert "13800001111" not in status_message
    assert "金色贴纸" not in status_message
    assert len(status_message) <= 200


def test_build_tracer_returns_tracer_without_langfuse_keys(tmp_path):
    tracer = build_tracer(Settings(trace_log_path=str(tmp_path / "traces.jsonl")))

    assert isinstance(tracer, Tracer)


def test_build_tracer_never_raises_when_langfuse_init_fails(tmp_path, monkeypatch):
    import backend.app.services.tracing as tracing_module

    def _boom(**kwargs):
        raise RuntimeError("cannot initialize langfuse")

    monkeypatch.setattr(tracing_module, "Langfuse", _boom)

    settings = Settings(
        langfuse_public_key="pk-test",
        langfuse_secret_key="sk-test",
        langfuse_host="https://fake.langfuse.example",
        trace_log_path=str(tmp_path / "traces.jsonl"),
    )
    tracer = build_tracer(settings)

    assert isinstance(tracer, Tracer)


async def test_graph_interrupt_is_not_recorded_as_span_error(tmp_path):
    from langgraph.errors import GraphInterrupt

    fake = _FakeLangfuse()
    log_path = tmp_path / "traces.jsonl"
    tracer = Tracer(
        trace_log_path=str(log_path),
        trace_id="trace-interrupt",
        langfuse_client=fake,
    )

    with pytest.raises(GraphInterrupt):
        async with tracer.span("ask_clarification", metadata={"node": "ask_clarification"}):
            raise GraphInterrupt(())

    record = _records(log_path)[0]
    assert record["name"] == "ask_clarification"
    assert record["error"] is None
    assert record["output"] == {"interrupted": True}
    assert not any(update.get("level") == "ERROR" for update in fake.spans[0].updates)
