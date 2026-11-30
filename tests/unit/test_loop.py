"""Tests for the Windows selector event-loop helper (TDD)."""
from __future__ import annotations

import asyncio
import sys

from backend.app.loop import install_selector_event_loop_policy, selector_loop_factory


def test_selector_loop_factory_returns_selector_loop():
    loop = selector_loop_factory()()

    try:
        assert isinstance(loop, asyncio.SelectorEventLoop)
    finally:
        loop.close()


def test_install_selector_policy_is_applied_on_windows():
    install_selector_event_loop_policy()

    if sys.platform == "win32":
        assert isinstance(
            asyncio.get_event_loop_policy(), asyncio.WindowsSelectorEventLoopPolicy
        )


def test_subprocess_factory_uses_proactor_on_windows():
    if sys.platform != "win32":
        return

    loop = selector_loop_factory(use_subprocess=True)()

    try:
        assert isinstance(loop, asyncio.ProactorEventLoop)
    finally:
        loop.close()
