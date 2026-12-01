"""Start the whole M1-M5 stack locally, without Docker.

The no-Docker path uses ``pgserver`` (PostgreSQL 16 + pgvector) under
``.localpg/pgdata`` so the database survives restarts, then starts the MCP
data-plane process and the FastAPI gateway as child processes on real HTTP
ports.  Every process receives the *same* ``FERNET_KEY``; otherwise the API
could not decrypt contact data written through MCP.

    python scripts/run_local.py                 # API :8100 + MCP :8200
    python scripts/run_local.py --with-frontend # also Streamlit :8501

Ctrl+C stops the child processes and the local PostgreSQL cluster.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import os
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, TextIO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logger = logging.getLogger(__name__)

DEFAULT_PGDATA = PROJECT_ROOT / ".localpg" / "pgdata"
DEFAULT_DATABASE = "campus_local"
DEFAULT_MCP_PORT = 8200
DEFAULT_API_PORT = 8100
DEFAULT_FRONTEND_PORT = 8501
DEFAULT_SEED_PATH = PROJECT_ROOT / "data" / "demo_seed.json"

MCP_STARTUP_TIMEOUT = 60.0
API_STARTUP_TIMEOUT = 90.0
FRONTEND_STARTUP_TIMEOUT = 60.0


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def is_port_free(port: int) -> bool:
    """True when a TCP listener could bind ``127.0.0.1:port`` right now."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind(("127.0.0.1", int(port)))
        except OSError:
            return False
    return True


def free_port(preferred: int | None = None) -> int:
    """Return ``preferred`` when free, otherwise an ephemeral free port."""
    if preferred is not None and is_port_free(preferred):
        return int(preferred)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def wait_for_tcp(
    port: int,
    *,
    timeout: float,
    process: subprocess.Popen | None = None,
    label: str = "service",
) -> None:
    """Wait until a TCP listener answers on ``127.0.0.1:port``."""
    deadline = time.monotonic() + float(timeout)
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        if process is not None and process.poll() is not None:
            raise RuntimeError(
                f"{label} exited before listening on port {port} "
                f"(exit code {process.returncode})"
            )
        try:
            with socket.create_connection(("127.0.0.1", int(port)), timeout=1.0):
                return
        except OSError as exc:
            last_error = exc
            time.sleep(0.2)
    raise TimeoutError(
        f"{label} did not listen on 127.0.0.1:{port} within {timeout:.1f}s"
        f"{f' (last error: {last_error})' if last_error else ''}"
    )


def _read_json(url: str, timeout: float = 3.0) -> Any:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def wait_for_health(
    url: str,
    *,
    timeout: float,
    process: subprocess.Popen | None = None,
) -> dict[str, Any]:
    """Wait until ``GET /health`` reports ``status=ok`` and the MCP is connected."""
    deadline = time.monotonic() + float(timeout)
    last_error: Any = None
    while time.monotonic() < deadline:
        if process is not None and process.poll() is not None:
            raise RuntimeError(
                "API exited before becoming healthy "
                f"(exit code {process.returncode})"
            )
        try:
            payload = _read_json(url)
        except (OSError, ValueError, urllib.error.URLError) as exc:
            last_error = exc
        else:
            if (
                isinstance(payload, dict)
                and payload.get("status") == "ok"
                and payload.get("mcp") == "connected"
            ):
                return payload
            last_error = payload
        time.sleep(0.25)
    raise TimeoutError(
        f"API health check {url} did not become ready within {timeout:.1f}s "
        f"(last result: {last_error!r})"
    )


# ---------------------------------------------------------------------------
# PostgreSQL (pgserver) bootstrap
# ---------------------------------------------------------------------------


def _safe_identifier(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value or ""):
        raise ValueError(f"unsafe database identifier: {value!r}")
    return value


def ensure_database(pg_server: Any, database_name: str) -> bool:
    """Create the database if missing; return True when it was created."""
    import psycopg

    _safe_identifier(database_name)
    with psycopg.connect(
        pg_server.get_uri(database="postgres"), autocommit=True
    ) as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                "SELECT 1 FROM pg_database WHERE datname = %s",
                (database_name,),
            )
            exists = cursor.fetchone() is not None
            if not exists:
                # Identifier was validated above; psycopg cannot parameterize DDL.
                cursor.execute(f'CREATE DATABASE "{database_name}"')
    return not exists


@dataclass(frozen=True)
class SeedReport:
    """Outcome of the idempotent demo seed."""

    inserted: int
    total: int
    already_present: bool


def load_or_create_fernet_key() -> str:
    """Return the shared key: explicit env, fixed demo key, or legacy file.

    The design (§5.3.4) requires the public fixed demo key when DEMO_MODE=true
    and no key is configured; production (DEMO_MODE=false) must fail fast.
    """
    configured = os.environ.get("FERNET_KEY", "").strip()
    if configured:
        from cryptography.fernet import Fernet

        try:
            Fernet(configured.encode("ascii"))
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                "FERNET_KEY is not a valid Fernet key; generate one with: "
                "python -c \"from cryptography.fernet import Fernet;"
                "print(Fernet.generate_key().decode())\""
            ) from exc
        return configured

    from backend.app.db.crypto import DEFAULT_KEY_PATH, DEMO_FERNET_KEY

    demo_mode = os.environ.get("DEMO_MODE", "true").strip().lower() in {
        "1", "true", "yes", "on", "demo",
    }
    if demo_mode:
        logger.warning(
            "DEMO_MODE=true without FERNET_KEY: using the public built-in demo "
            "key. Set FERNET_KEY for production."
        )
        return DEMO_FERNET_KEY
    if DEFAULT_KEY_PATH.is_file():
        return DEFAULT_KEY_PATH.read_text(encoding="ascii").strip()
    raise RuntimeError(
        "FERNET_KEY is required when DEMO_MODE=false; refusing to generate a "
        "random key that would lose stored contact ciphertext."
    )


async def _seed_if_empty_async(
    database_url: str, fernet_key: str, seed_path: Path
) -> SeedReport:
    from backend.app.config import Settings
    from backend.app.db.crypto import FernetCipher
    from backend.app.db.database import Database
    from backend.app.db.repository import Repository
    from backend.app.services.embeddings import build_embedder
    from scripts.seed_demo import load_demo_seed, seed_demo

    settings = Settings(
        database_url=database_url,
        fernet_key=fernet_key,
        demo_mode=True,
    )
    database = Database(database_url)
    await database.open()
    try:
        await database.ensure_schema()
        repository = Repository(
            database,
            FernetCipher.from_settings(settings),
            build_embedder(settings),
        )
        existing = await repository.list_public_items(limit=1)
        total = len(load_demo_seed(seed_path))
        if existing:
            return SeedReport(inserted=0, total=total, already_present=True)
        inserted = await seed_demo(repository, seed_path)
        return SeedReport(inserted=inserted, total=total, already_present=False)
    finally:
        await database.close()


def seed_if_empty(
    database_url: str,
    fernet_key: str,
    seed_path: str | Path = DEFAULT_SEED_PATH,
) -> SeedReport:
    """Load schema and seed the demo corpus only when the items table is empty."""
    from backend.app.loop import install_selector_event_loop_policy

    install_selector_event_loop_policy()
    return asyncio.run(
        _seed_if_empty_async(database_url, fernet_key, Path(seed_path))
    )


# ---------------------------------------------------------------------------
# Child-process environment + stack lifecycle
# ---------------------------------------------------------------------------


def build_child_env(
    *,
    database_url: str,
    fernet_key: str,
    mcp_port: int,
    api_port: int,
    runtime_dir: Path,
    demo_mode: bool = True,
) -> dict[str, str]:
    """Environment shared by MCP/API (and Streamlit, which only needs its URL)."""
    env = dict(os.environ)
    current_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        str(PROJECT_ROOT)
        if not current_pythonpath
        else str(PROJECT_ROOT) + os.pathsep + current_pythonpath
    )
    env.update(
        {
            "PYTHONUNBUFFERED": "1",
            "DEMO_MODE": "true" if demo_mode else "false",
            "DATABASE_URL": database_url,
            "FERNET_KEY": fernet_key,
            "MCP_URL": f"http://127.0.0.1:{mcp_port}/mcp",
            "MCP_HOST": "127.0.0.1",
            "MCP_PORT": str(mcp_port),
            "API_HOST": "127.0.0.1",
            "API_PORT": str(api_port),
            "UPLOAD_DIR": str(runtime_dir / "uploads"),
            "TRACE_LOG_PATH": str(runtime_dir / "logs" / "traces.jsonl"),
        }
    )
    return env


class LocalStack:
    """A real local PostgreSQL + MCP + API process group (no Docker)."""

    def __init__(
        self,
        *,
        pgdata: str | Path = DEFAULT_PGDATA,
        database_name: str = DEFAULT_DATABASE,
        mcp_port: int = DEFAULT_MCP_PORT,
        api_port: int = DEFAULT_API_PORT,
        frontend_port: int = DEFAULT_FRONTEND_PORT,
        with_frontend: bool = False,
        demo_mode: bool = True,
        log_dir: str | Path | None = None,
        seed_path: str | Path = DEFAULT_SEED_PATH,
        fernet_key: str | None = None,
        runtime_dir: str | Path = PROJECT_ROOT,
        output: Callable[[str], None] = print,
    ) -> None:
        self.pgdata = Path(pgdata)
        self.database_name = database_name
        self.mcp_port = int(mcp_port)
        self.api_port = int(api_port)
        self.frontend_port = int(frontend_port)
        self.with_frontend = with_frontend
        self.demo_mode = bool(demo_mode)
        self.log_dir = Path(log_dir) if log_dir is not None else None
        self.seed_path = Path(seed_path)
        self.fernet_key = fernet_key
        self.runtime_dir = Path(runtime_dir)
        self._output = output

        self.pg_server: Any = None
        self.database_url: str | None = None
        self.mcp_process: subprocess.Popen | None = None
        self.api_process: subprocess.Popen | None = None
        self.frontend_process: subprocess.Popen | None = None
        self.health: dict[str, Any] | None = None
        self.seed_report: SeedReport | None = None
        self._log_handles: list[TextIO] = []
        self._started = False

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> "LocalStack":
        import pgserver

        self.pgdata.parent.mkdir(parents=True, exist_ok=True)
        self._output(f"pgserver: starting PostgreSQL 16 + pgvector at {self.pgdata}")
        self.pg_server = pgserver.get_server(self.pgdata, cleanup_mode=None)
        created = ensure_database(self.pg_server, self.database_name)
        if created:
            self._output(f"pgserver: created database {self.database_name!r}")
        else:
            self._output(f"pgserver: database {self.database_name!r} already exists")

        self.database_url = self.pg_server.get_uri(database=self.database_name)
        if self.fernet_key is None:
            self.fernet_key = load_or_create_fernet_key()

        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        (self.runtime_dir / "logs").mkdir(parents=True, exist_ok=True)
        (self.runtime_dir / "uploads").mkdir(parents=True, exist_ok=True)

        self.seed_report = seed_if_empty(
            self.database_url, self.fernet_key, self.seed_path
        )
        if self.seed_report.already_present:
            self._output(
                "demo seed: already present "
                f"({self.seed_report.total} demo items in database)"
            )
        else:
            self._output(
                "demo seed: "
                f"inserted={self.seed_report.inserted} "
                f"skipped={self.seed_report.total - self.seed_report.inserted} "
                f"total={self.seed_report.total}"
            )

        env = build_child_env(
            database_url=self.database_url,
            fernet_key=self.fernet_key,
            mcp_port=self.mcp_port,
            api_port=self.api_port,
            runtime_dir=self.runtime_dir,
            demo_mode=self.demo_mode,
        )

        self.mcp_process = self._spawn(
            [sys.executable, "-m", "backend.app.mcp_server.server"],
            env,
            "mcp.log",
        )
        self._output(f"MCP: starting on 127.0.0.1:{self.mcp_port} ...")
        wait_for_tcp(
            self.mcp_port,
            timeout=MCP_STARTUP_TIMEOUT,
            process=self.mcp_process,
            label="MCP server",
        )

        self.api_process = self._spawn(
            [sys.executable, "-m", "backend.app.run_api"],
            env,
            "api.log",
        )
        self._output(f"API: starting on 127.0.0.1:{self.api_port} ...")
        self.health = wait_for_health(
            f"http://127.0.0.1:{self.api_port}/health",
            timeout=API_STARTUP_TIMEOUT,
            process=self.api_process,
        )

        if self.with_frontend:
            frontend_env = dict(env)
            frontend_env["BACKEND_URL"] = f"http://127.0.0.1:{self.api_port}"
            self.frontend_process = self._spawn(
                [
                    sys.executable,
                    "-m",
                    "streamlit",
                    "run",
                    "frontend/app.py",
                    "--server.address",
                    "127.0.0.1",
                    "--server.port",
                    str(self.frontend_port),
                    "--server.headless",
                    "true",
                ],
                frontend_env,
                "frontend.log",
            )
            wait_for_tcp(
                self.frontend_port,
                timeout=FRONTEND_STARTUP_TIMEOUT,
                process=self.frontend_process,
                label="Streamlit frontend",
            )

        self._started = True
        return self

    def stop(self) -> None:
        """Terminate children, close logs and stop the local PostgreSQL cluster."""
        for attribute, label in (
            ("frontend_process", "frontend"),
            ("api_process", "API"),
            ("mcp_process", "MCP"),
        ):
            process = getattr(self, attribute, None)
            if process is None:
                continue
            if process.poll() is None:
                self._output(f"shutting down {label} (pid {process.pid}) ...")
                with contextlib.suppress(OSError):
                    process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    with contextlib.suppress(OSError):
                        process.kill()
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        process.wait(timeout=5)
            setattr(self, attribute, None)

        for handle in self._log_handles:
            with contextlib.suppress(OSError):
                handle.close()
        self._log_handles.clear()

        if self.pg_server is not None:
            import pgserver

            self._output("pgserver: stopping local PostgreSQL cluster ...")
            try:
                pgserver.pg_ctl(["-w", "stop"], pgdata=self.pgdata)
            except Exception as exc:  # noqa: BLE001 - best-effort cleanup
                self._output(
                    f"pgserver: stop failed ({type(exc).__name__}); "
                    "the cluster may already be stopped"
                )
            finally:
                self.pg_server = None
        self._started = False

    def __enter__(self) -> "LocalStack":
        return self.start()

    def __exit__(self, *_exc_info: object) -> None:
        self.stop()

    # -- presentation / diagnostics ---------------------------------------

    def print_ready(self) -> None:
        """Print the URLs and the Streamlit command documented in README."""
        self._output("")
        self._output(f"API      http://127.0.0.1:{self.api_port}")
        self._output(f"MCP      http://127.0.0.1:{self.mcp_port}/mcp")
        self._output(f"Health   http://127.0.0.1:{self.api_port}/health")
        self._output(
            "Frontend: streamlit run frontend/app.py"
            f" --server.port {DEFAULT_FRONTEND_PORT}"
        )
        if self.with_frontend:
            self._output(
                f"Frontend http://127.0.0.1:{self.frontend_port} (already running)"
            )
        self._output("")
        self._output("Press Ctrl+C to stop the stack.")

    def log_tail(self, name: str, lines: int = 40) -> str:
        if self.log_dir is None:
            return ""
        path = self.log_dir / name
        if not path.is_file():
            return ""
        content = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(content[-lines:])

    # -- internals ---------------------------------------------------------

    def _spawn(
        self,
        argv: list[str],
        env: dict[str, str],
        log_name: str,
    ) -> subprocess.Popen:
        handle: TextIO | None = None
        stdout: Any = None
        if self.log_dir is not None:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            handle = (self.log_dir / log_name).open("a", encoding="utf-8")
            self._log_handles.append(handle)
            stdout = handle
        return subprocess.Popen(
            argv,
            cwd=str(PROJECT_ROOT),
            env=env,
            stdout=stdout,
            stderr=subprocess.STDOUT if handle is not None else None,
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Start the M1-M5 stack without Docker (pgserver + MCP + API)."
    )
    parser.add_argument(
        "--pgdata",
        default=str(DEFAULT_PGDATA),
        help=f"pgserver data directory (default: {DEFAULT_PGDATA})",
    )
    parser.add_argument(
        "--database",
        default=DEFAULT_DATABASE,
        help=f"database name inside the local cluster (default: {DEFAULT_DATABASE})",
    )
    parser.add_argument("--mcp-port", type=int, default=DEFAULT_MCP_PORT)
    parser.add_argument("--api-port", type=int, default=DEFAULT_API_PORT)
    parser.add_argument(
        "--with-frontend",
        action="store_true",
        help="also start Streamlit on --frontend-port (default 8501)",
    )
    parser.add_argument("--frontend-port", type=int, default=DEFAULT_FRONTEND_PORT)
    parser.add_argument(
        "--no-demo-mode",
        action="store_true",
        help="launch children with DEMO_MODE=false (real verification semantics)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    stack = LocalStack(
        pgdata=args.pgdata,
        database_name=args.database,
        mcp_port=args.mcp_port,
        api_port=args.api_port,
        frontend_port=args.frontend_port,
        with_frontend=args.with_frontend,
        demo_mode=not args.no_demo_mode,
    )
    try:
        stack.start()
        stack.print_ready()
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\nCtrl+C received; cleaning up ...", flush=True)
    finally:
        stack.stop()
    return 0


if __name__ == "__main__":  # pragma: no cover - manual launch
    raise SystemExit(main())
