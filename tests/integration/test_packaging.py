"""Static packaging contracts for the Task 11 delivery artifacts.

These tests do not start Docker or PostgreSQL: they parse ``docker-compose.yml``,
``.env.example``, the requirement pins, ``Dockerfile`` and README, then run the
self-check's Docker dry-run and import the no-Docker launcher.  The real local
end-to-end journey lives in ``scripts/selfcheck.py --mode local``.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
COMPOSE_PATH = PROJECT_ROOT / "docker-compose.yml"
DOCKERFILE_PATH = PROJECT_ROOT / "Dockerfile"
DOCKERIGNORE_PATH = PROJECT_ROOT / ".dockerignore"
ENV_EXAMPLE_PATH = PROJECT_ROOT / ".env.example"
REQUIREMENTS_PATH = PROJECT_ROOT / "requirements.txt"
REQUIREMENTS_DEV_PATH = PROJECT_ROOT / "requirements-dev.txt"
README_PATH = PROJECT_ROOT / "README.md"
GITIGNORE_PATH = PROJECT_ROOT / ".gitignore"
SELFCHECK_PATH = PROJECT_ROOT / "scripts" / "selfcheck.py"
RUN_LOCAL_PATH = PROJECT_ROOT / "scripts" / "run_local.py"

# Every Settings field (backend/app/config.py) plus the two uvicorn launcher
# variables that run_api reads directly from the environment.
REQUIRED_ENV_KEYS = {
    "DEMO_MODE",
    "DATABASE_URL",
    "MCP_URL",
    "MCP_HOST",
    "MCP_PORT",
    "TEXT_LLM_BASE_URL",
    "TEXT_LLM_API_KEY",
    "TEXT_LLM_MODEL",
    "VISION_LLM_BASE_URL",
    "VISION_LLM_API_KEY",
    "VISION_LLM_MODEL",
    "EMBEDDING_BASE_URL",
    "EMBEDDING_API_KEY",
    "EMBEDDING_MODEL",
    "EMBEDDING_DIM",
    "RERANK_PROVIDER",
    "RERANK_BASE_URL",
    "RERANK_API_KEY",
    "RERANK_MODEL",
    "LANGFUSE_PUBLIC_KEY",
    "LANGFUSE_SECRET_KEY",
    "LANGFUSE_HOST",
    "FERNET_KEY",
    "API_HOST",
    "API_PORT",
    "UPLOAD_DIR",
    "TRACE_LOG_PATH",
    "EVAL_DATABASE_URL",
}

REQUIRED_PINS = {
    "fastapi": "0.165.0",
    "uvicorn[standard]": "0.55.0",
    "pydantic": "2.14.4",
    "pydantic-settings": "2.16.3",
    "httpx": "0.29.0",
    "psycopg[binary]": "3.3.9",
    "psycopg-pool": "3.3.3",
    "pgvector": "0.5.1",
    "jieba": "0.42.1",
    "numpy": "2.5.5",
    "cryptography": "50.0.2",
    "langgraph": "1.2.24",
    "langgraph-checkpoint-postgres": "3.2.1",
    "mcp": "2.3.0",
    "langfuse": "5.2.0",
    "streamlit": "1.67.0",
    "pandas": "3.1.1",
    "python-multipart": "0.0.34",
}

REQUIRED_DEV_PINS = {
    "pytest": "9.2.0",
    "pytest-asyncio": "1.5.0",
    "pgserver": "0.1.4",
    "PyYAML": "6.0.4",
}

_PIN_RE = re.compile(r"^[A-Za-z0-9_.\-\[\]]+==[0-9][^=]*$")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _read(path: Path) -> str:
    assert path.is_file(), f"missing required file: {path}"
    return path.read_text(encoding="utf-8")


def _command_text(service: dict) -> str:
    command = service.get("command")
    if isinstance(command, list):
        return " ".join(str(part) for part in command)
    return str(command or "")


def _ports(service: dict) -> list[str]:
    return [str(port) for port in service.get("ports") or []]


def _depends_conditions(service: dict) -> dict[str, str]:
    depends = service.get("depends_on") or {}
    if isinstance(depends, list):
        return {name: "service_started" for name in depends}
    return {
        str(name): str(spec.get("condition", "service_started"))
        for name, spec in depends.items()
        if isinstance(spec, dict)
    }


def _requirement_rows(path: Path) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    for line in _read(path).splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("-r "):
            continue
        assert _PIN_RE.match(stripped), f"unpinned requirement: {stripped!r}"
        name, version = stripped.split("==", 1)
        rows.append((name.strip(), version.strip()))
    return rows


@pytest.fixture(scope="module")
def compose() -> dict:
    return yaml.safe_load(_read(COMPOSE_PATH))


@pytest.fixture(scope="module")
def env_keys() -> set[str]:
    keys: set[str] = set()
    for line in _read(ENV_EXAMPLE_PATH).splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        keys.add(stripped.split("=", 1)[0].strip())
    return keys


# ---------------------------------------------------------------------------
# docker-compose.yml
# ---------------------------------------------------------------------------


def test_compose_has_all_four_services(compose: dict) -> None:
    services = compose.get("services") or {}
    assert set(services) == {"db", "mcp", "api", "frontend"}


def test_compose_declares_shared_uploads_volume(compose: dict) -> None:
    volumes = compose.get("volumes") or {}
    assert "uploads_data" in volumes, (
        "api and mcp must share uploads through a named volume (no host bind)"
    )


def test_compose_db_is_pgvector_with_loopback_port_and_healthcheck(compose: dict) -> None:
    db = compose["services"]["db"]
    assert str(db["image"]).startswith("pgvector/pgvector:pg16")
    assert _ports(db) == ["127.0.0.1:5433:5432"]
    environment = db["environment"]
    assert environment["POSTGRES_USER"] == "campus"
    assert environment["POSTGRES_PASSWORD"] == "campus"
    assert environment["POSTGRES_DB"] == "campus_lost_found"
    assert any("pgdata" in str(vol) or "pgdata" in str(vol) for vol in db["volumes"])
    assert "/var/lib/postgresql/data" in " ".join(str(vol) for vol in db["volumes"])
    healthcheck = db["healthcheck"]
    assert "pg_isready" in " ".join(str(part) for part in healthcheck["test"])
    assert "campus_lost_found" in " ".join(str(part) for part in healthcheck["test"])


def test_compose_mcp_service(compose: dict) -> None:
    mcp = compose["services"]["mcp"]
    assert mcp["build"] == "."
    assert _command_text(mcp) == "python -m backend.app.mcp_server.server"
    # Internal only: never publish the unauthenticated demo data plane.
    assert _ports(mcp) == []
    assert "8200" in [str(port) for port in mcp.get("expose") or []]
    assert mcp["env_file"] == ".env"
    mounts = " ".join(str(volume) for volume in mcp["volumes"])
    assert "uploads_data:/app/uploads:ro" in mounts, (
        "MCP must mount the shared uploads volume read-only; graph persistence "
        "validates API-written image paths"
    )
    env = mcp["environment"]
    assert env["DATABASE_URL"] == (
        "postgresql://campus:campus@db:5432/campus_lost_found"
    )
    assert env["MCP_HOST"] == "0.0.0.0"
    assert str(env["MCP_PORT"]) == "8200"
    assert "${FERNET_KEY:?set FERNET_KEY}" in str(env["FERNET_KEY"])
    assert _depends_conditions(mcp)["db"] == "service_healthy"
    assert "restart" in mcp
    assert "8200" in " ".join(str(part) for part in mcp["healthcheck"]["test"])


def test_compose_api_service(compose: dict) -> None:
    api = compose["services"]["api"]
    assert api["build"] == "."
    assert _command_text(api) == "python -m backend.app.run_api"
    assert _ports(api) == ["8100:8100"]
    assert api["env_file"] == ".env"
    env = api["environment"]
    assert env["DATABASE_URL"] == (
        "postgresql://campus:campus@db:5432/campus_lost_found"
    )
    assert env["MCP_URL"] == "http://mcp:8200/mcp"
    assert env["API_HOST"] == "0.0.0.0"
    assert str(env["API_PORT"]) == "8100"
    assert "${FERNET_KEY:?set FERNET_KEY}" in str(env["FERNET_KEY"])
    conditions = _depends_conditions(api)
    assert conditions["db"] == "service_healthy"
    assert conditions["mcp"] == "service_healthy"
    mounts = " ".join(str(volume) for volume in api["volumes"])
    assert "uploads_data:/app/uploads" in mounts, (
        "API must write uploads into the volume MCP reads"
    )
    assert "./logs:/app/logs" in mounts
    health_test = " ".join(str(part) for part in api["healthcheck"]["test"])
    assert "urllib.request" in health_test
    assert "http://127.0.0.1:8100/health" in health_test


def test_compose_frontend_service(compose: dict) -> None:
    frontend = compose["services"]["frontend"]
    assert frontend["build"] == "."
    command = _command_text(frontend)
    assert "streamlit run frontend/app.py" in command
    assert "0.0.0.0" in command
    assert "8501" in command
    assert _ports(frontend) == ["8501:8501"]
    assert frontend["environment"]["BACKEND_URL"] == "http://api:8100"
    assert _depends_conditions(frontend)["api"] in {
        "service_started",
        "service_healthy",
    }
    assert "/_stcore/health" in " ".join(
        str(part) for part in frontend["healthcheck"]["test"]
    )


# ---------------------------------------------------------------------------
# Dockerfile / dockerignore
# ---------------------------------------------------------------------------


def test_dockerfile_contract() -> None:
    dockerfile = _read(DOCKERFILE_PATH)
    assert "FROM python:3.12-slim" in dockerfile
    assert "requirements.txt" in dockerfile
    assert re.search(r"^ENV\b.*PYTHONPATH=/app", dockerfile, re.MULTILINE) or re.search(
        r"^ENV PYTHONPATH=/app", dockerfile, re.MULTILINE
    ), "Dockerfile must set PYTHONPATH=/app"
    assert re.search(r"^WORKDIR /app$", dockerfile, re.MULTILINE), (
        "Dockerfile must set WORKDIR /app"
    )
    # Each source tree must keep its own destination: a multi-source COPY
    # (`COPY backend/ frontend/ ... ./`) flattens every tree into /app.
    for directory in ("backend", "frontend", "data", "eval", "scripts"):
        pattern = rf"^COPY {directory}/ \./{directory}/$"
        assert re.search(pattern, dockerfile, re.MULTILINE), (
            f"Dockerfile needs an explicit '{directory}' tree COPY "
            f"matching {pattern!r}"
        )
    assert re.search(
        r"^CMD \[.*backend\.app\.mcp_server\.server.*\]$",
        dockerfile,
        re.MULTILINE,
    ), "Dockerfile default CMD must start the MCP server"


@pytest.mark.skipif(
    os.environ.get("CAMPUS_DOCKER_BUILD_TEST") != "1" or shutil.which("docker") is None,
    reason="opt-in Docker build test (set CAMPUS_DOCKER_BUILD_TEST=1 and install Docker)",
)
def test_docker_build_opt_in() -> None:
    """Build the image only when explicitly opted in and Docker is available."""
    result = subprocess.run(
        ["docker", "build", "-t", "campus-agent:packaging-test", "."],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=1800,
    )
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]


def test_dockerignore_covers_local_artifacts() -> None:
    content = _read(DOCKERIGNORE_PATH)
    for token in (".venv", ".git", ".tmp", ".localpg", "uploads", "logs", ".env"):
        assert token in content, f".dockerignore is missing {token}"


# ---------------------------------------------------------------------------
# .env.example
# ---------------------------------------------------------------------------


def test_env_example_documents_every_setting(env_keys: set[str]) -> None:
    missing = REQUIRED_ENV_KEYS - env_keys
    assert not missing, f".env.example is missing keys: {sorted(missing)}"


def test_env_example_has_no_real_api_keys() -> None:
    content = _read(ENV_EXAMPLE_PATH)
    assert "sk-" not in content
    assert "sk-proj-" not in content


def test_env_example_documents_fernet_generation_command() -> None:
    content = _read(ENV_EXAMPLE_PATH)
    assert "Fernet.generate_key()" in content
    assert "cryptography.fernet" in content


# ---------------------------------------------------------------------------
# Requirements
# ---------------------------------------------------------------------------


def test_requirements_are_exactly_pinned() -> None:
    rows = _requirement_rows(REQUIREMENTS_PATH)
    assert dict(rows) == REQUIRED_PINS


def test_requirements_dev_includes_runtime_and_dev_pins() -> None:
    lines = [
        line.strip()
        for line in _read(REQUIREMENTS_DEV_PATH).splitlines()
        if line.strip()
    ]
    assert lines[0] == "-r requirements.txt"
    rows = _requirement_rows(REQUIREMENTS_DEV_PATH)
    assert dict(rows) == REQUIRED_DEV_PINS


# ---------------------------------------------------------------------------
# README
# ---------------------------------------------------------------------------


def test_readme_documents_the_required_commands() -> None:
    readme = _read(README_PATH)
    for needle in (
        "docker compose up",
        "cp .env.example .env",
        "python scripts/run_local.py",
        "python -m backend.app.run_api",
        "python -m backend.app.mcp_server.server",
        "pytest",
        "eval/run_eval.py",
        "streamlit run",
        "python scripts/selfcheck.py",
        "M0",
        "M5",
        "FERNET_KEY",
        "pgvector",
    ):
        assert needle in readme, f"README is missing {needle!r}"


# ---------------------------------------------------------------------------
# Self-check dry-run and no-Docker launcher
# ---------------------------------------------------------------------------


def test_selfcheck_docker_dry_run_skips_without_docker() -> None:
    result = subprocess.run(
        [sys.executable, str(SELFCHECK_PATH), "--mode", "docker", "--dry-run"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    output = result.stdout + result.stderr
    if shutil.which("docker") is None:
        assert "SKIP: docker not installed" in output
    else:
        # On a Docker host the dry-run must still validate but never start.
        assert "DRY-RUN" in output or "docker daemon unavailable" in output
        assert "docker not installed" not in output


def test_run_local_script_imports_without_side_effects() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import scripts.run_local as m; "
            "assert callable(m.main); "
            "assert m.DEFAULT_API_PORT == 8100; "
            "assert m.DEFAULT_MCP_PORT == 8200; "
            "print('run_local import ok')",
        ],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "run_local import ok" in result.stdout


def test_gitignore_excludes_local_pg_cluster() -> None:
    assert ".localpg/" in _read(GITIGNORE_PATH)
