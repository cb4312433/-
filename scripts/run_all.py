"""Cross-platform ordered launcher for the complete M1-M5 demo stack.

One command replaces four terminals::

    python scripts/run_all.py                 # MCP :8001 -> API :8100 -> UI :8501
    python scripts/run_all.py --use-pgserver  # also start a local pgserver
    python scripts/run_all.py --no-frontend   # API + MCP only

The script intentionally accepts *any* PostgreSQL DSN (local cluster, remote
server or managed cloud database); it never guesses ``localhost:5432``.  It
applies schema/checkpoint tables with :func:`backend.app.db.init_db.init_db`,
seeds the deterministic demo corpus when absent, shares exactly one
``FERNET_KEY`` with every child, then starts and verifies services in dependency
order.  Child PIDs/logs live under ``.tmp/run_all``; Ctrl+C stops everything (and
the pgserver cluster when this script started it).

Nothing here is a shell wrapper around other launchers: the database bootstrap
is imported and awaited in-process, so failures are reported before any child
process is spawned.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, TextIO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    # Support ``python scripts/run_all.py`` without requiring the caller's cwd
    # to be the repository root.
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.config import Settings, get_settings  # noqa: E402
from backend.app.db.init_db import (  # noqa: E402
    check_database_connection,
    init_db,
    redact_database_url,
)
from backend.app.loop import install_selector_event_loop_policy  # noqa: E402
from scripts.run_local import (  # noqa: E402
    SeedReport,
    ensure_database,
    load_or_create_fernet_key,
    seed_if_empty,
    wait_for_health,
    wait_for_tcp,
)

# ``verify_database`` is the seam unit tests replace; the implementation reuses
# the initializer's fast, redacted connectivity error.
verify_database = check_database_connection

DEFAULT_MCP_PORT = 8001
DEFAULT_API_PORT = 8100
DEFAULT_FRONTEND_PORT = 8501
DEFAULT_PGDATA = PROJECT_ROOT / ".localpg" / "pgdata"
DEFAULT_DATABASE = "campus_local"
DEFAULT_RUNTIME_DIR = PROJECT_ROOT / ".tmp" / "run_all"

MCP_STARTUP_TIMEOUT = 20.0
API_STARTUP_TIMEOUT = 60.0
FRONTEND_STARTUP_TIMEOUT = 60.0


class RunAllError(RuntimeError):
    """Base class for actionable launcher failures (no traceback for users)."""


class ConfigurationError(RunAllError):
    """Missing or invalid configuration (for example, no DATABASE_URL)."""


class ChildExitError(RunAllError):
    """A child process exited before/during startup; carries its log tail."""

    def __init__(
        self,
        name: str,
        exit_code: int,
        log_path: Path | None = None,
        log_tail: str = "",
    ) -> None:
        self.name = name
        self.exit_code = exit_code
        self.log_path = log_path
        self.log_tail = log_tail
        message = (
            f"{name} exited early (exit code {exit_code}); stopping the rest "
            "of the stack."
        )
        if log_tail:
            header = log_path.name if log_path is not None else name
            message += f"\n--- last lines of {header} ---\n{log_tail}"
        super().__init__(message)


@dataclass
class ChildProcess:
    """One launched service plus its diagnostic artifacts."""

    name: str
    log_name: str
    process: Any
    port: int | None = None


def resolve_database_url(
    explicit: str | None, *, settings: Settings | None = None
) -> str:
    """Return an explicitly configured DSN or raise an actionable error.

    Precedence: ``--database-url`` argument, ``DATABASE_URL`` environment
    variable, then an explicitly configured ``database_url`` from ``.env``.
    ``Settings`` has a built-in localhost development default; we deliberately
    ignore that default here so the launcher never assumes a local ``5432``.
    """
    candidate = (explicit or "").strip()
    if candidate:
        return candidate

    env_url = os.environ.get("DATABASE_URL", "").strip()
    if env_url:
        return env_url

    resolved_settings = settings if settings is not None else get_settings()
    configured = (resolved_settings.database_url or "").strip()
    if configured and "database_url" in resolved_settings.model_fields_set:
        return configured

    raise ConfigurationError(
        "DATABASE_URL is not configured.\n"
        "Set it to any PostgreSQL DSN (cloud, remote or local):\n"
        '  POSIX:      export DATABASE_URL="postgresql://USER:PASSWORD@HOST:PORT/DATABASE"\n'
        '  PowerShell: $env:DATABASE_URL = "postgresql://USER:PASSWORD@HOST:PORT/DATABASE"\n'
        "or add DATABASE_URL to .env. Cloud databases may require VPN/IP allowlists.\n"
        "For a local no-Docker database run: python scripts/run_all.py --use-pgserver"
    )


def resolve_fernet_key(
    settings: Settings | None = None,
) -> tuple[str, bool]:
    """Return ``(key, was_generated)`` shared by all child processes.

    Precedence: process environment, explicit ``.env`` setting, then the
    project-local ``.fernet.key`` file (created once when still absent).  The
    launcher never writes to ``.env``.
    """
    env_key = os.environ.get("FERNET_KEY", "").strip()
    if env_key:
        return env_key, False

    resolved_settings = settings if settings is not None else get_settings()
    configured = (resolved_settings.fernet_key or "").strip()
    if configured and "fernet_key" in resolved_settings.model_fields_set:
        return configured, False

    return load_or_create_fernet_key(), True


def start_pgserver(
    *, pgdata: str | Path = DEFAULT_PGDATA, database_name: str = DEFAULT_DATABASE
) -> tuple[str, Any]:
    """Start/reuse a local pgserver cluster and return ``(dsn, server_handle)``."""
    import pgserver

    path = Path(pgdata)
    path.parent.mkdir(parents=True, exist_ok=True)
    # On Windows, pgserver puts its log inside pgdata (./log) and hardcodes a
    # 10s pg_ctl timeout.  After an unclean shutdown, crash recovery fsyncs ./log
    # while postgres holds it open, triggering a 30s sharing-violation retry and
    # failing pgserver.get_server.  Pre-starting with an external log file lets
    # recovery finish cleanly before pgserver attaches.
    if os.name == "nt" and (path / "PG_VERSION").exists():
        from pgserver.utils import PostmasterInfo, find_suitable_port

        info = PostmasterInfo.read_from_pgdata(path)
        if info is None or not info.is_running():
            port = find_suitable_port("127.0.0.1")
            ext_log = path.parent / "pgserver.log"
            pgserver.pg_ctl(
                [
                    "-w",
                    "-t",
                    "90",
                    "-o",
                    '-h "127.0.0.1"',
                    "-o",
                    f"-p {port}",
                    "-l",
                    str(ext_log),
                    "start",
                ],
                pgdata=path,
                timeout=90,
            )

    server = pgserver.get_server(path, cleanup_mode=None)
    ensure_database(server, database_name)
    return server.get_uri(database=database_name), server


def stop_pgserver(pg_server: Any, pgdata: str | Path) -> None:
    """Stop a pgserver cluster started by this launcher (best effort)."""
    import pgserver

    try:
        pgserver.pg_ctl(["-w", "stop"], pgdata=Path(pgdata))
    except Exception as exc:  # noqa: BLE001 - cleanup must never mask the cause
        print(
            f"pgserver: stop failed ({type(exc).__name__}); "
            "the cluster may already be stopped",
            file=sys.stderr,
        )


def build_child_env(
    *,
    database_url: str,
    fernet_key: str,
    mcp_port: int,
    api_port: int,
    runtime_dir: str | Path,
    demo_mode: bool = True,
    base: dict[str, str] | None = None,
) -> dict[str, str]:
    """Build the fixed environment shared by MCP/API/Streamlit children."""
    runtime = Path(runtime_dir)
    env = dict(os.environ if base is None else base)
    current_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        str(PROJECT_ROOT)
        if not current_pythonpath
        else str(PROJECT_ROOT) + os.pathsep + current_pythonpath
    )
    (runtime / "uploads").mkdir(parents=True, exist_ok=True)
    (runtime / "logs").mkdir(parents=True, exist_ok=True)
    env.update(
        {
            "PYTHONUNBUFFERED": "1",
            "DEMO_MODE": "true" if demo_mode else "false",
            "DATABASE_URL": database_url,
            "FERNET_KEY": fernet_key,
            "MCP_HOST": "127.0.0.1",
            "MCP_PORT": str(mcp_port),
            "MCP_URL": f"http://127.0.0.1:{mcp_port}/mcp",
            "API_HOST": "127.0.0.1",
            "API_PORT": str(api_port),
            "UPLOAD_DIR": str(runtime / "uploads"),
            "TRACE_LOG_PATH": str(runtime / "logs" / "traces.jsonl"),
        }
    )
    return env


def _tail_log(path: Path, lines: int = 40) -> str:
    try:
        content = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(content[-lines:])


def _streamlit_command(port: int = DEFAULT_FRONTEND_PORT) -> list[str]:
    return [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        "frontend/app.py",
        "--server.headless",
        "true",
        "--server.port",
        str(port),
        "--server.address",
        "127.0.0.1",
    ]


class RunAllStack:
    """Ordered child-process stack with observable startup and teardown."""

    def __init__(
        self,
        *,
        database_url: str,
        mcp_port: int = DEFAULT_MCP_PORT,
        api_port: int = DEFAULT_API_PORT,
        frontend_port: int = DEFAULT_FRONTEND_PORT,
        with_frontend: bool = True,
        skip_seed: bool = False,
        fernet_key: str | None = None,
        runtime_dir: str | Path | None = None,
        demo_mode: bool = True,
        pg_server: Any = None,
        pgdata: str | Path | None = None,
        output: Callable[[str], None] = print,
    ) -> None:
        self.database_url = database_url
        self.mcp_port = int(mcp_port)
        self.api_port = int(api_port)
        self.frontend_port = int(frontend_port)
        self.with_frontend = bool(with_frontend)
        self.skip_seed = bool(skip_seed)
        self.fernet_key = fernet_key
        self.runtime_dir = (
            Path(runtime_dir) if runtime_dir is not None else DEFAULT_RUNTIME_DIR
        )
        self.demo_mode = bool(demo_mode)
        self.pg_server = pg_server
        self.pgdata = Path(pgdata) if pgdata is not None else DEFAULT_PGDATA
        self._output = output
        self.database_summary: dict[str, Any] | None = None
        self.seed_report: SeedReport | None = None
        self._children: list[ChildProcess] = []
        self._log_handles: list[TextIO] = []

    # -- startup -----------------------------------------------------------

    def start(self) -> "RunAllStack":
        """Bootstrap the database then start MCP -> API -> Streamlit."""
        install_selector_event_loop_policy()
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        self._clear_stale_pid_files()

        if self.fernet_key:
            key, generated = self.fernet_key, False
        else:
            key, generated = resolve_fernet_key()
        self.fernet_key = key
        if generated:
            self._output(
                "WARNING: FERNET_KEY is not configured; reusing/creating the "
                "project-local .fernet.key and sharing it with all children. "
                "Do not use this generated key for production or multi-host "
                "deployments; set FERNET_KEY explicitly instead."
            )

        self._prepare_database()

        env = build_child_env(
            database_url=self.database_url,
            fernet_key=self.fernet_key,
            mcp_port=self.mcp_port,
            api_port=self.api_port,
            runtime_dir=self.runtime_dir,
            demo_mode=self.demo_mode,
        )

        mcp = self._spawn(
            name="MCP",
            argv=[sys.executable, "-m", "backend.app.mcp_server.server"],
            env=env,
            port=self.mcp_port,
        )
        self._output(f"MCP: starting on 127.0.0.1:{self.mcp_port} ...")
        self._wait_for_tcp(mcp, timeout=MCP_STARTUP_TIMEOUT)

        api = self._spawn(
            name="API",
            argv=[sys.executable, "-m", "backend.app.run_api"],
            env=env,
            port=self.api_port,
        )
        self._output(f"API: starting on 127.0.0.1:{self.api_port} ...")
        self._wait_for_api_health(api)

        if self.with_frontend:
            frontend_env = dict(env)
            frontend_env["BACKEND_URL"] = f"http://127.0.0.1:{self.api_port}"
            frontend = self._spawn(
                name="Frontend",
                argv=_streamlit_command(self.frontend_port),
                env=frontend_env,
                port=self.frontend_port,
            )
            self._output(f"Streamlit: starting on 127.0.0.1:{self.frontend_port} ...")
            self._wait_for_tcp(frontend, timeout=FRONTEND_STARTUP_TIMEOUT)

        return self

    def _prepare_database(self) -> None:
        self._output(
            f"database: verifying {redact_database_url(self.database_url)} ..."
        )

        async def _verify_and_init() -> dict[str, Any]:
            await verify_database(self.database_url)
            return await init_db(database_url=self.database_url)

        try:
            summary = asyncio.run(_verify_and_init())
        except Exception as exc:  # noqa: BLE001 - rendered as actionable guidance
            if isinstance(exc, RunAllError):
                raise
            raise RunAllError(f"database initialization failed: {exc}") from exc

        self.database_summary = summary
        self._output(
            "database: schema, pgvector indexes and LangGraph checkpoint tables ready"
        )

        if self.skip_seed:
            self._output("demo seed: skipped (--skip-seed)")
            return

        try:
            report = seed_if_empty(self.database_url, self.fernet_key)
        except Exception as exc:  # noqa: BLE001
            raise RunAllError(
                f"demo seed failed ({type(exc).__name__}): {exc}"
            ) from exc

        self.seed_report = report
        if report.already_present:
            self._output(
                f"demo seed: already present ({report.total} demo items in database)"
            )
        else:
            self._output(
                "demo seed: "
                f"inserted={report.inserted} "
                f"skipped={report.total - report.inserted} "
                f"total={report.total}"
            )

    def _spawn(
        self,
        *,
        name: str,
        argv: list[str],
        env: dict[str, str],
        port: int | None = None,
    ) -> ChildProcess:
        log_name = f"{name.lower()}.log"
        log_path = self.runtime_dir / log_name
        handle = log_path.open("w", encoding="utf-8")
        self._log_handles.append(handle)
        try:
            process = subprocess.Popen(
                argv,
                cwd=str(PROJECT_ROOT),
                env=env,
                stdout=handle,
                stderr=subprocess.STDOUT,
            )
        except BaseException:
            handle.close()
            with contextlib.suppress(ValueError):
                self._log_handles.remove(handle)
            raise

        try:
            (self.runtime_dir / f"{name.lower()}.pid").write_text(
                str(process.pid), encoding="utf-8"
            )
        except OSError:
            # Diagnostics are best effort; a read-only runtime dir must not
            # prevent the demo from starting.
            pass

        child = ChildProcess(name=name, log_name=log_name, process=process, port=port)
        self._children.append(child)
        self._output(
            f"{name}: started (pid {process.pid}, log {log_path.relative_to(self.runtime_dir)})"
        )
        return child

    def _wait_for_tcp(self, child: ChildProcess, *, timeout: float) -> None:
        assert child.port is not None
        try:
            wait_for_tcp(
                child.port,
                timeout=timeout,
                process=child.process,
                label=child.name,
            )
        except Exception as exc:  # noqa: BLE001 - converted to one error type
            code = child.process.poll()
            if code is not None:
                raise self._child_exit_error(child, code) from exc
            raise RunAllError(
                f"{child.name} did not listen on 127.0.0.1:{child.port} "
                f"within {timeout:.0f}s: {exc}"
            ) from exc

    def _wait_for_api_health(self, child: ChildProcess) -> None:
        url = f"http://127.0.0.1:{self.api_port}/health"
        try:
            wait_for_health(url, timeout=API_STARTUP_TIMEOUT, process=child.process)
        except Exception as exc:  # noqa: BLE001
            code = child.process.poll()
            if code is not None:
                raise self._child_exit_error(child, code) from exc
            raise RunAllError(
                f"API health check {url} did not report status=ok/mcp=connected "
                f"within {API_STARTUP_TIMEOUT:.0f}s: {exc}"
            ) from exc

    # -- blocking / diagnostics -------------------------------------------

    def check_children(self) -> None:
        """Raise :class:`ChildExitError` as soon as any child has exited."""
        for child in self._children:
            code = child.process.poll()
            if code is not None:
                raise self._child_exit_error(child, code)

    def _child_exit_error(self, child: ChildProcess, code: int) -> ChildExitError:
        log_path = self.runtime_dir / child.log_name
        return ChildExitError(
            child.name, int(code), log_path, _tail_log(log_path)
        )

    def block(self, poll_interval: float = 1.0) -> None:
        """Monitor children until Ctrl+C or an early child exit."""
        while True:
            self.check_children()
            time.sleep(poll_interval)

    def print_ready(self) -> None:
        """Print the ordered startup commands and human-facing URLs."""
        self._output("")
        self._output("Startup order (already verified):")
        self._output(
            f"  1. MCP       http://127.0.0.1:{self.mcp_port}/mcp\n"
            f"     command:  {sys.executable} -m backend.app.mcp_server.server"
        )
        self._output(
            f"  2. API       http://127.0.0.1:{self.api_port}\n"
            f"     health:   http://127.0.0.1:{self.api_port}/health\n"
            f"     command:  {sys.executable} -m backend.app.run_api"
        )
        if self.with_frontend:
            self._output(
                f"  3. Streamlit http://127.0.0.1:{self.frontend_port}\n"
                "     command:  "
                + " ".join(_streamlit_command(self.frontend_port))
            )
        else:
            self._output("  3. Streamlit disabled (--no-frontend)")
        self._output("")
        self._output(f"Database: {redact_database_url(self.database_url)}")
        self._output(f"Logs/PIDs: {self.runtime_dir}")
        self._output("Press Ctrl+C to stop all child processes.")

    # -- teardown ----------------------------------------------------------

    def stop(self) -> None:
        """Terminate children (reverse order), close logs and stop pgserver."""
        for child in reversed(self._children):
            process = child.process
            if process.poll() is None:
                self._output(f"shutting down {child.name} (pid {process.pid}) ...")
                with contextlib.suppress(OSError):
                    process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    with contextlib.suppress(OSError):
                        process.kill()
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        process.wait(timeout=5)
            with contextlib.suppress(OSError):
                (self.runtime_dir / f"{child.name.lower()}.pid").unlink()
        self._children.clear()

        for handle in self._log_handles:
            with contextlib.suppress(OSError):
                handle.close()
        self._log_handles.clear()

        if self.pg_server is not None:
            self._output("pgserver: stopping local PostgreSQL cluster ...")
            stop_pgserver(self.pg_server, self.pgdata)
            self.pg_server = None

    def _clear_stale_pid_files(self) -> None:
        for name in ("mcp", "api", "frontend"):
            with contextlib.suppress(OSError):
                (self.runtime_dir / f"{name}.pid").unlink()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Start the full M1-M5 stack in order: init_db/seed, MCP :8001, "
            "API :8100, Streamlit :8501."
        )
    )
    parser.add_argument(
        "--database-url",
        default=None,
        help=(
            "PostgreSQL DSN; defaults to DATABASE_URL/.env. Any host/port is "
            "supported (cloud databases included)."
        ),
    )
    parser.add_argument(
        "--use-pgserver",
        action="store_true",
        help=(
            "Start/reuse a local pgserver PostgreSQL under .localpg and use its "
            "DSN (no Docker required). Takes precedence over DATABASE_URL."
        ),
    )
    parser.add_argument(
        "--skip-seed",
        action="store_true",
        help="Skip the idempotent demo seed step.",
    )
    parser.add_argument(
        "--no-frontend",
        action="store_true",
        help="Do not start Streamlit (MCP + API only).",
    )
    parser.add_argument(
        "--mcp-port",
        type=int,
        default=DEFAULT_MCP_PORT,
        help=f"MCP listen port (default: {DEFAULT_MCP_PORT})",
    )
    parser.add_argument(
        "--api-port",
        type=int,
        default=DEFAULT_API_PORT,
        help=f"FastAPI listen port (default: {DEFAULT_API_PORT})",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    install_selector_event_loop_policy()
    settings = get_settings()

    stack: RunAllStack | None = None
    pg_server: Any = None
    pgdata = DEFAULT_PGDATA
    exit_code = 0

    try:
        if args.use_pgserver:
            database_url, pg_server = start_pgserver()
        else:
            database_url = resolve_database_url(
                args.database_url, settings=settings
            )

        fernet_key, generated = resolve_fernet_key(settings)
        if generated:
            print(
                "WARNING: FERNET_KEY is not configured; reusing/creating the "
                "project-local .fernet.key and sharing it with all children. "
                "Set FERNET_KEY explicitly for production.",
                file=sys.stderr,
            )

        stack = RunAllStack(
            database_url=database_url,
            mcp_port=args.mcp_port,
            api_port=args.api_port,
            with_frontend=not args.no_frontend,
            skip_seed=args.skip_seed,
            fernet_key=fernet_key,
            demo_mode=settings.demo_mode,
            pg_server=pg_server,
            pgdata=pgdata,
        )
        stack.start()
        stack.print_ready()
        stack.block()
    except KeyboardInterrupt:
        print("\nCtrl+C received; cleaning up ...", file=sys.stderr)
    except Exception as exc:  # noqa: BLE001 - one actionable line, no traceback
        print(f"run_all: {exc}", file=sys.stderr)
        exit_code = 1
    finally:
        if stack is not None:
            stack.stop()
        elif pg_server is not None:
            stop_pgserver(pg_server, pgdata)

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
