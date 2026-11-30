"""Event-loop helpers.

Windows' default ``ProactorEventLoop`` is incompatible with psycopg's async
connections.  Every entrypoint (pytest, API, MCP, scripts) must install the
selector policy *before* any loop is created.
"""
from __future__ import annotations

import asyncio
import platform
from collections.abc import Callable


def selector_loop_factory(use_subprocess: bool = False) -> Callable[[], asyncio.AbstractEventLoop]:
    """Return a loop factory usable with ``asyncio.set_event_loop_policy``/uvicorn.

    ``use_subprocess=True`` keeps the Proactor loop on Windows because the
    selector loop has no subprocess support (used by MCP stdio style launchers).
    On POSIX the default event loop already supports both.
    """
    if platform.system() == "Windows" and use_subprocess:
        return asyncio.ProactorEventLoop
    return asyncio.SelectorEventLoop


def install_selector_event_loop_policy() -> None:
    """Install ``WindowsSelectorEventLoopPolicy`` on Windows; no-op elsewhere."""
    if platform.system() != "Windows":
        return

    policy_class = getattr(asyncio, "WindowsSelectorEventLoopPolicy", None)
    if policy_class is None:  # pragma: no cover - only on exotic Python builds
        return
    asyncio.set_event_loop_policy(policy_class())
