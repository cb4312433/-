"""Integration smoke test for the Task 10 eval harness (TDD: written first).

The harness must create its own throw-away PostgreSQL cluster + database and
never fall back to the demo database when ``db_url`` is omitted.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import uuid
from pathlib import Path

import pgserver
import pytest

from backend.app.config import Settings
from backend.app.services.embeddings import HashingEmbedding
from eval.run_eval import _hybrid_candidates, _vector_rows, run_eval

REPO_ROOT = Path(__file__).resolve().parents[2]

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
    # FPR now uses a decision threshold; the definition/threshold are reported.
    assert report["meta"]["fpr_threshold"] == 0.5
    assert "fpr_definition" in report["meta"]
    assert "no_match" in report["meta"]["fpr_definition"]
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
            "trace",
        }, name
        assert group["n"] == 2
        assert group["errors"] == []
        for metric in ("hit@1", "recall@5", "mrr"):
            interval = group["ci95"][metric]
            assert isinstance(interval, list) and len(interval) == 2, (name, metric)
            assert all(isinstance(bound, float) for bound in interval)
            assert interval[0] <= interval[1]
        # The first two queries are both answerable, so FPR has no sample and
        # must be null (with a caveat) instead of a fake 1.0.
        assert group["fpr"] is None, name
        assert group["ci95"]["fpr"] is None, name
        latency = group["latency_ms"]
        assert latency["p50"] >= 0.0
        assert latency["p95"] >= latency["p50"]

    # Trace counters prove the four group wirings are actually distinct.
    traces = {name: group["trace"] for name, group in report["groups"].items()}
    for trace in traces.values():
        assert set(trace) == {
            "vector_calls",
            "keyword_calls",
            "rrf_calls",
            "rerank_calls",
            "rewrite_calls",
            "rewrite_method",
            "rewrites",
        }
    assert traces["A"] == {
        "vector_calls": 2,
        "keyword_calls": 0,
        "rrf_calls": 0,
        "rerank_calls": 0,
        "rewrite_calls": 0,
        "rewrite_method": None,
        "rewrites": [],
    }
    assert traces["B"]["vector_calls"] == 2
    assert traces["B"]["keyword_calls"] == 2
    assert traces["B"]["rrf_calls"] == 2
    assert traces["B"]["rerank_calls"] == 0
    assert traces["B"]["rewrite_calls"] == 0
    assert traces["C"]["vector_calls"] == 2
    assert traces["C"]["keyword_calls"] == 2
    assert traces["C"]["rrf_calls"] == 2
    assert traces["C"]["rerank_calls"] == 2
    assert traces["C"]["rewrite_calls"] == 0
    assert traces["D"]["vector_calls"] == 3
    assert traces["D"]["keyword_calls"] == 3
    assert traces["D"]["rrf_calls"] == 3
    assert traces["D"]["rerank_calls"] == 3
    assert traces["D"]["rewrite_calls"] == 1
    assert traces["D"]["rewrite_method"] == "attrs+synonyms"
    assert len(traces["D"]["rewrites"]) == 1
    rewrite = traces["D"]["rewrites"][0]
    assert rewrite["query_id"]
    assert rewrite["rewritten"]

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
    # Judge calibration is the primary human-alignment source (design §5.3/§9.1)
    # and must be named in both report surfaces.
    assert report["meta"]["judge_source"] == "judge_calibration.json"
    assert "judge_calibration.json" in report["meta"]["judge_label"]

    assert report["cost"]["method"] == "mock/zero"
    assert report["errors"] == []

    # Artifacts: machine-readable JSON plus the committed markdown summary.
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["meta"]["query_count"] == 2
    markdown = out_path.with_name("report_latest.md")
    assert markdown.is_file()
    markdown_text = markdown.read_text(encoding="utf-8")
    assert "合成+手写混合" in markdown_text
    # The Markdown pipeline table must expose the same group wiring.
    assert "vector_calls" in markdown_text
    assert "| A | 2 | 0 | 0 | 0 | 0 |" in markdown_text
    assert "| B | 2 | 2 | 2 | 0 | 0 |" in markdown_text
    assert "| C | 2 | 2 | 2 | 2 | 0 |" in markdown_text
    assert "| D | 3 | 3 | 3 | 3 | 1 |" in markdown_text
    assert "attrs+synonyms" in markdown_text
    assert "judge_calibration.json" in markdown_text


class _RecordingRepo:
    """Records recall calls; the helpers under test must scope them to eval."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    async def vector_recall(self, **kwargs):
        self.calls.append(("vector", dict(kwargs)))
        return []

    async def keyword_recall(self, **kwargs):
        self.calls.append(("keyword", dict(kwargs)))
        return []


async def test_eval_recall_helpers_are_scoped_to_the_eval_dataset_tag():
    repo = _RecordingRepo()
    embedder = HashingEmbedding(dimension=1024)

    await _vector_rows(repo, embedder, "蓝色保温杯")
    await _hybrid_candidates(repo, embedder, "蓝色保温杯")

    assert {name for name, _args in repo.calls} == {"vector", "keyword"}
    assert all(args["dataset_tag"] == "eval" for _name, args in repo.calls)


async def test_run_eval_rejects_demo_database_url_before_writing(
    tmp_path, monkeypatch
):
    """Explicit demo DATABASE_URL must fail before connect/schema/seed/report."""
    settings = _keyless_settings()
    out_path = tmp_path / "report.json"
    started = {"called": False}

    def _tracked_get_server(*args, **kwargs):
        started["called"] = True
        raise AssertionError("temp pgserver must not start for an explicit db_url")

    monkeypatch.setattr(pgserver, "get_server", _tracked_get_server)
    with pytest.raises(ValueError, match="demo DATABASE_URL"):
        await run_eval(
            db_url=settings.database_url, out_path=out_path, settings=settings
        )

    assert started["called"] is False
    assert not out_path.exists()
    assert not out_path.with_name("report_latest.md").exists()


async def test_run_eval_refuses_non_eval_database_without_truncating(
    tmp_path, database
):
    """A database holding business items is rejected and left untouched."""
    live_id = str(uuid.uuid4())
    async with database.connection() as conn:
        await conn.execute("TRUNCATE TABLE match_claims, items")
        await conn.execute(
            """
            INSERT INTO items (
                id, owner_demo_id, post_type, raw_text, contact_info_enc,
                search_summary, search_tokens, dataset_tag
            )
            VALUES (%s, 'demo', 'lost', 'demo business row', 'cipher',
                    'demo summary', 'demo', 'live')
            """,
            (live_id,),
        )

    out_path = tmp_path / "report.json"
    try:
        with pytest.raises(ValueError, match="non-eval"):
            await run_eval(
                db_url=database.url, out_path=out_path, settings=_keyless_settings()
            )
        assert not out_path.exists()
        async with database.connection() as conn:
            cursor = await conn.execute(
                "SELECT count(*) FROM items WHERE id = %s AND dataset_tag = 'live'",
                (live_id,),
            )
            row = await cursor.fetchone()
        assert int(row[0]) == 1, "eval must never truncate/overwrite business rows"
    finally:
        async with database.connection() as conn:
            await conn.execute("TRUNCATE TABLE match_claims, items")


async def test_run_eval_prefers_eval_database_url_over_temp_cluster(
    tmp_path, database, monkeypatch
):
    """EVAL_DATABASE_URL is used when --db-url is omitted."""
    async with database.connection() as conn:
        await conn.execute("TRUNCATE TABLE match_claims, items")

    settings = _keyless_settings()
    settings.eval_database_url = database.url

    def _forbidden_get_server(*args, **kwargs):
        raise AssertionError("temp pgserver must not start when EVAL_DATABASE_URL is set")

    monkeypatch.setattr(pgserver, "get_server", _forbidden_get_server)
    out_path = tmp_path / "report.json"
    try:
        report = await run_eval(limit=1, out_path=out_path, settings=settings)
        assert report["meta"]["query_count"] == 1
        assert report["errors"] == []
        assert out_path.is_file()
        # Everything seeded by eval is isolated behind dataset_tag='eval'.
        async with database.connection() as conn:
            cursor = await conn.execute("SELECT DISTINCT dataset_tag FROM items")
            tags = {row[0] for row in await cursor.fetchall()}
        assert tags == {"eval"}
    finally:
        async with database.connection() as conn:
            await conn.execute("TRUNCATE TABLE match_claims, items")


def test_cli_limit_2_without_no_match_exits_zero(tmp_path):
    """Regression: null FPR must not crash the CLI summary (Important, re-review)."""
    out_path = tmp_path / "cli-report.json"
    completed = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "eval" / "run_eval.py"),
            "--limit",
            "2",
            "--out",
            str(out_path),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env={
            **os.environ,
            "PYTHONIOENCODING": "utf-8",
            "EMBEDDING_PROVIDER": "hashing",
            "TEXT_LLM_BASE_URL": "",
            "TEXT_LLM_API_KEY": "",
            "TEXT_LLM_MODEL": "",
            "VISION_LLM_BASE_URL": "",
            "VISION_LLM_API_KEY": "",
            "VISION_LLM_MODEL": "",
            "EMBEDDING_BASE_URL": "",
            "EMBEDDING_API_KEY": "",
            "EMBEDDING_MODEL": "",
            "EVAL_DATABASE_URL": "",
        },
        timeout=180,
    )

    assert completed.returncode == 0, (completed.stdout, completed.stderr)
    assert "eval complete:" in completed.stdout
    report = json.loads(out_path.read_text(encoding="utf-8"))
    assert report["meta"]["query_count"] == 2
    for group in report["groups"].values():
        # The first two queries are answerable, so the FPR sample is empty.
        assert group["fpr"] is None
        assert group["ci95"]["fpr"] is None
    assert out_path.with_name("report_latest.md").is_file()
