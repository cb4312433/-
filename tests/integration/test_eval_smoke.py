"""Integration smoke test for the Task 10 eval harness (TDD: written first).

The harness must create its own throw-away PostgreSQL cluster + database and
never fall back to the demo database when ``db_url`` is omitted.
"""
from __future__ import annotations

import json
from pathlib import Path

import pgserver
import pytest

from backend.app.config import Settings
from eval.run_eval import run_eval

# If run_eval ever used Settings.database_url instead of its own server, the
# whole call would fail against this unreachable host.
_UNREACHABLE_DB = "postgresql://never:never@127.0.0.1:1/campus_never"

_FIELDS = (
    "category",
    "brand",
    "model",
    "color",
    "distinctive_features",
    "location_norm",
    "time_hint",
)


def _keyless_settings() -> Settings:
    """Explicit empty credentials: deterministic local paths, no network."""
    return Settings(
        database_url=_UNREACHABLE_DB,
        eval_database_url="",
        embedding_base_url="",
        embedding_api_key="",
        embedding_model="",
        text_llm_base_url="",
        text_llm_api_key="",
        text_llm_model="",
        vision_llm_base_url="",
        vision_llm_api_key="",
        vision_llm_model="",
        rerank_provider="local",
        rerank_base_url="",
        rerank_api_key="",
        rerank_model="",
        fernet_key="",
    )


async def test_run_eval_smoke_starts_its_own_pgserver(tmp_path, monkeypatch):
    started: dict[str, Path] = {}
    real_get_server = pgserver.get_server

    def tracked_get_server(pgdata, cleanup_mode="stop"):
        started["pgdata"] = Path(pgdata)
        return real_get_server(pgdata, cleanup_mode=cleanup_mode)

    monkeypatch.setattr(pgserver, "get_server", tracked_get_server)

    out_path = tmp_path / "report.json"
    report = await run_eval(limit=2, out_path=out_path, settings=_keyless_settings())

    # A fresh throw-away cluster, not the demo DB / repo's .tmp/pgdata.
    assert "campus_eval" in str(started.get("pgdata", ""))
    assert ".tmp" not in str(started.get("pgdata", ""))

    # Four-group ablation with the exact required report shape.
    assert set(report["groups"]) == {"A", "B", "C", "D"}
    assert set(report["meta"]["group_defs"]) == {"A", "B", "C", "D"}
    assert report["meta"]["dataset_size"] == 280
    assert report["meta"]["query_count"] == 2
    assert (
        report["meta"]["disclaimer"]
        == "合成+手写混合，仅组间对比，不代表线上真实召回率"
    )
    for name, group in report["groups"].items():
        assert set(group) == {
            "hit@1",
            "recall@5",
            "mrr",
            "fpr",
            "ci95",
            "latency_ms",
            "n",
            "errors",
        }, name
        assert group["n"] == 2
        assert group["errors"] == []
        for metric in ("hit@1", "recall@5", "mrr", "fpr"):
            interval = group["ci95"][metric]
            assert isinstance(interval, list) and len(interval) == 2, (name, metric)
            assert all(isinstance(bound, float) for bound in interval)
            assert interval[0] <= interval[1]
        latency = group["latency_ms"]
        assert latency["p50"] >= 0.0
        assert latency["p95"] >= latency["p50"]

    # Keyless extraction still reports both rule and llm slots (fallback marked).
    assert report["extraction"]["llm_mode"] == "mock/rule fallback"
    assert report["extraction"]["rule"]["n"] == 280
    assert report["extraction"]["llm"]["n"] == 280
    assert set(report["extraction"]["rule"]["field_accuracy"]) == set(_FIELDS)
    assert set(report["extraction"]["llm"]["field_accuracy"]) == set(_FIELDS)

    # Judge alignment is limited to the two evaluated queries.
    assert set(report["judge_alignment"]) == {"n", "spearman", "trusted"}
    assert report["judge_alignment"]["n"] == 2
    assert isinstance(report["judge_alignment"]["spearman"], float)
    assert isinstance(report["judge_alignment"]["trusted"], bool)

    assert report["cost"]["method"] == "mock/zero"
    assert report["errors"] == []

    # Artifacts: machine-readable JSON plus the committed markdown summary.
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["meta"]["query_count"] == 2
    markdown = out_path.with_name("report_latest.md")
    assert markdown.is_file()
    assert "合成+手写混合" in markdown.read_text(encoding="utf-8")
