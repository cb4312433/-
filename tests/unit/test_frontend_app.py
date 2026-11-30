"""AppTest contract tests for ``frontend/app.py`` (Task 9).

The first render must never call the backend: the app is pointed at an
unreachable local port and ``httpx.Client.send`` is patched to fail loudly
while recording every attempted request.
"""
from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[2] / "frontend" / "app.py"
UNREACHABLE_URL = "http://127.0.0.1:59999"


@pytest.fixture
def network_calls(monkeypatch) -> list[httpx.Request]:
    """Patch httpx so any attempted request is tracked and fails."""
    calls: list[httpx.Request] = []

    def deny_send(self, request, *args, **kwargs):  # noqa: ANN001, ANN002
        calls.append(request)
        raise AssertionError(f"unexpected network call on first render: {request.url}")

    monkeypatch.setattr(httpx.Client, "send", deny_send)
    return calls


def _run_app(monkeypatch, *, demo_mode: str = "true") -> AppTest:
    monkeypatch.setenv("BACKEND_URL", UNREACHABLE_URL)
    monkeypatch.setenv("DEMO_MODE", demo_mode)
    app = AppTest.from_file(str(APP_PATH), default_timeout=20)
    app.run()
    return app


def test_first_render_has_exactly_three_tabs_and_no_exceptions(
    monkeypatch, network_calls
):
    app = _run_app(monkeypatch)

    assert app.exception == []
    assert app.error == []
    assert len(app.tabs) == 3
    labels = [tab.label for tab in app.tabs]
    assert "发帖匹配" in labels[0]
    assert "招领大厅" in labels[1]
    assert "评测看板" in labels[2]
    assert network_calls == []


def test_sidebar_exposes_identity_switch_backend_url_and_demo_banner(
    monkeypatch, network_calls
):
    app = _run_app(monkeypatch)

    identity = next(
        selectbox
        for selectbox in app.sidebar.selectbox
        if "身份" in selectbox.label
    )
    assert identity.options == ["student_a", "student_b", "student_c"]
    assert identity.value == "student_a"

    backend_url = next(
        text_input
        for text_input in app.sidebar.text_input
        if "后端" in text_input.label
    )
    assert backend_url.value == UNREACHABLE_URL

    warnings = [warning.value for warning in app.warning]
    assert any("模拟身份，仅 DEMO_MODE" in warning for warning in warnings)
    assert any("DEMO_MODE = true" in caption.value for caption in app.caption)
    assert network_calls == []


def test_demo_mode_off_is_reflected_without_network_calls(
    monkeypatch, network_calls
):
    app = _run_app(monkeypatch, demo_mode="false")

    assert app.exception == []
    assert any("DEMO_MODE = false" in caption.value for caption in app.caption)
    assert network_calls == []


def test_lobby_load_with_backend_down_shows_safe_error(monkeypatch):
    calls: list[httpx.Request] = []

    def connection_refused(self, request, *args, **kwargs):  # noqa: ANN001
        calls.append(request)
        raise httpx.ConnectError("connection refused", request=request)

    monkeypatch.setattr(httpx.Client, "send", connection_refused)
    app = _run_app(monkeypatch)

    next(
        button for button in app.button if button.key == "lobby_load_button"
    ).click()
    app.run()

    assert app.exception == []
    errors = [error.value for error in app.error]
    assert any("后端未启动或无法连接" in error for error in errors)
    assert len(calls) == 1
