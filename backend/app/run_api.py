"""Process entry point for the FastAPI gateway (port 8100 by default).

This is the supported launcher on every platform, and the only supported one on
Windows: it installs the selector event-loop policy *before* any loop exists
(psycopg async connections are incompatible with Windows' ProactorEventLoop),
then runs ``uvicorn.Server.serve`` inside ``asyncio.run`` so the lifespan owns
the real stack (database pool, AsyncPostgresSaver, MCP client, Graph A/B).
``python -m uvicorn backend.app.main:app`` cannot work on Windows because
uvicorn creates its loop before importing the app module.
"""
from __future__ import annotations

import asyncio
import os

import uvicorn

from .api import create_app
from .config import get_settings
from .loop import install_selector_event_loop_policy


def run_api() -> None:
    """Build the app from settings and serve it on API_HOST/API_PORT."""
    install_selector_event_loop_policy()
    settings = get_settings()
    host = os.getenv("API_HOST", "127.0.0.1")
    try:
        port = int(os.getenv("API_PORT", "8100"))
    except ValueError as exc:
        raise ValueError(f"API_PORT must be an integer, got {os.getenv('API_PORT')!r}") from exc

    app = create_app(settings)
    server = uvicorn.Server(
        uvicorn.Config(app, host=host, port=port, log_level="info")
    )
    asyncio.run(server.serve())


if __name__ == "__main__":  # pragma: no cover - manual launch
    run_api()
