"""Static/ordering tests for ``scripts/run_all.py``.

No real service is started: ``subprocess.Popen`` is replaced with a recorder,
and database/seed/health functions are stubbed.  The tests verify the required
ordered startup (MCP :8001 -> API :8100 -> Streamlit :8501), the child
environment, PID/log artifacts and the actionable missing-DATABASE_URL error.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from cryptography.fernet import Fernet

import scripts.run_all as run_all
from backend.app.config import Settings
from scripts.run_local import SeedReport

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = PROJECT_ROOT / "scripts" / "run_all.py"
VALID_FERNET_KEY = Fernet.generate_key().decode()


class RecordingPopen:
    """Minimal ``Popen`` stand-in that records argv/env and supports teardown."""

    instances: list["RecordingPopen"] = []

    def __init__(self, argv: list[str], **kwargs: Any) -> None:
        self.argv = list(argv)
        self.kwargs = dict(kwargs)
        self.pid = 5000 + len(RecordingPopen.instances)
        self.returncode: int | None = None
        RecordingPopen.instances.append(self)

    def poll(self) -> int | None:
        return self.returncode

    def terminate(self) -> None:
        self.returncode = 0

    def kill(self) -> None:
        self.returncode = -9

    def wait(self, timeout: float | None = None) -> int:
        if self.returncode is None:
            self.returncode = 0
        return self.returncode


@pytest.fixture
def fake_children(monkeypatch) -> type[RecordingPopen]:
    RecordingPopen.instances = []
    monkeypatch.setattr(run_all.subprocess, "Popen", RecordingPopen)
    return RecordingPopen


@pytest.fixture
def stubbed_pipeline(monkeypatch) -> list[tuple[str, Any]]:
    events: list[tuple[str, Any]] = []

    async def fake_verify(database_url: str) -> None:
        events.append(("verify_db", database_url))

    async def fake_init_db(
        *, database_url: str | None = None, settings: Settings | None = None
    ) -> dict[str, Any]:
        events.append(("init_db", database_url))
        resolved = str(database_url or (settings.database_url if settings else ""))
        return {
            "database_url": run_all.redact_database_url(resolved),
            "items_table": True,
            "claims_table": True,
            "checkpoint_tables": ["checkpoints", "checkpoint_migrations"],
        }

    def fake_seed(*args: Any, **kwargs: Any) -> SeedReport:
        events.append(("seed", args or kwargs))
        return SeedReport(inserted=1, total=60, already_present=False)

    def fake_wait_tcp(port: int, **kwargs: Any) -> None:
        events.append(("tcp", port))

    def fake_wait_health(url: str, **kwargs: Any) -> dict[str, Any]:
        events.append(("health", url))
        return {"status": "ok", "mcp": "connected"}

    monkeypatch.setattr(run_all, "verify_database", fake_verify)
    monkeypatch.setattr(run_all, "init_db", fake_init_db)
    monkeypatch.setattr(run_all, "seed_if_empty", fake_seed)
    monkeypatch.setattr(run_all, "wait_for_tcp", fake_wait_tcp)
    monkeypatch.setattr(run_all, "wait_for_health", fake_wait_health)
    monkeypatch.setenv("FERNET_KEY", VALID_FERNET_KEY)
    return events


def _make_stack(tmp_path: Path, **overrides: Any) -> run_all.RunAllStack:
    return run_all.RunAllStack(
        database_url="postgresql://demo:secret@db.example.com:5432/campus",
        runtime_dir=tmp_path / "run_all",
        fernet_key=VALID_FERNET_KEY,
        **overrides,
    )


def test_start_orders_mcp_api_frontend_and_injects_fixed_environment(
    fake_children, stubbed_pipeline, tmp_path
):
    stack = _make_stack(tmp_path)
    stack.start()
    try:
        assert [event[0] for event in stubbed_pipeline[:3]] == [
            "verify_db",
            "init_db",
            "seed",
        ]
        assert stubbed_pipeline[0][1] == stack.database_url
        assert stubbed_pipeline[1][1] == stack.database_url

        assert len(fake_children.instances) == 3
        mcp, api, frontend = fake_children.instances

        assert mcp.argv[:3] == [
            sys.executable,
            "-m",
            "backend.app.mcp_server.server",
        ]
        assert api.argv[:3] == [sys.executable, "-m", "backend.app.run_api"]
        assert frontend.argv[:5] == [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "frontend/app.py",
        ]
        assert frontend.argv[5:] == [
            "--server.headless",
            "true",
            "--server.port",
            "8501",
            "--server.address",
            "127.0.0.1",
        ]

        assert mcp.kwargs["env"]["MCP_PORT"] == "8001"
        assert mcp.kwargs["env"]["MCP_HOST"] == "127.0.0.1"
        assert mcp.kwargs["env"]["DATABASE_URL"] == stack.database_url
        assert mcp.kwargs["env"]["FERNET_KEY"] == VALID_FERNET_KEY
        assert api.kwargs["env"]["API_PORT"] == "8100"
        assert api.kwargs["env"]["MCP_URL"] == "http://127.0.0.1:8001/mcp"
        assert frontend.kwargs["env"]["BACKEND_URL"] == "http://127.0.0.1:8100"

        startup_events = [event for event in stubbed_pipeline if event[0] != "seed"]
        assert startup_events[2:] == [
            ("tcp", 8001),
            ("health", "http://127.0.0.1:8100/health"),
            ("tcp", 8501),
        ]

        runtime_dir = stack.runtime_dir
        for name in ("mcp", "api", "frontend"):
            assert (runtime_dir / f"{name}.pid").is_file()
            assert (runtime_dir / f"{name}.log").is_file()
        assert (runtime_dir / "mcp.pid").read_text(encoding="utf-8") == str(mcp.pid)
    finally:
        stack.stop()

    assert all(child.returncode == 0 for child in fake_children.instances)
    for name in ("mcp", "api", "frontend"):
        assert not (stack.runtime_dir / f"{name}.pid").exists()


def test_no_frontend_starts_only_mcp_and_api(fake_children, stubbed_pipeline, tmp_path):
    stack = _make_stack(tmp_path, with_frontend=False)
    stack.start()
    try:
        assert len(fake_children.instances) == 2
        assert fake_children.instances[0].argv[2] == "backend.app.mcp_server.server"
        assert fake_children.instances[1].argv[2] == "backend.app.run_api"
        assert ("tcp", 8501) not in stubbed_pipeline
    finally:
        stack.stop()


def test_explicit_database_url_is_used_verbatim(stubbed_pipeline, tmp_path):
    stack = _make_stack(tmp_path, skip_seed=True)
    stack.start()
    try:
        assert stubbed_pipeline[0] == ("verify_db", stack.database_url)
        assert all(event[0] != "seed" for event in stubbed_pipeline)
    finally:
        stack.stop()


def test_missing_database_url_reports_actionable_cloud_and_pgserver_hints(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    settings = Settings(_env_file=None)

    with pytest.raises(run_all.ConfigurationError) as excinfo:
        run_all.resolve_database_url(None, settings=settings)

    message = str(excinfo.value)
    assert "DATABASE_URL" in message
    assert "postgresql://" in message
    assert "--use-pgserver" in message
    assert "cloud" in message.lower()


def test_early_child_exit_exception_carries_log_tail(tmp_path):
    runtime_dir = tmp_path / "run_all"
    runtime_dir.mkdir(parents=True)
    log_path = runtime_dir / "api.log"
    log_path.write_text("Traceback (most recent call last):\nboom\n", encoding="utf-8")
    stack = _make_stack(tmp_path, skip_seed=True)

    class _Exited:
        def poll(self) -> int:
            return 7

    stack._children.append(
        run_all.ChildProcess(name="API", log_name="api.log", process=_Exited())
    )
    with pytest.raises(run_all.ChildExitError) as excinfo:
        stack.check_children()

    assert "API" in str(excinfo.value)
    assert "exit code 7" in str(excinfo.value)
    assert "Traceback" in str(excinfo.value)


def test_cli_help_exits_zero_without_starting_services():
    result = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--help"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
        env={**os.environ, "PYTHONPATH": str(PROJECT_ROOT)},
    )

    assert result.returncode == 0, result.stderr
    assert "--use-pgserver" in result.stdout
    assert "--no-frontend" in result.stdout
    assert "--skip-seed" in result.stdout
