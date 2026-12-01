"""AppTest contract tests for ``frontend/app.py`` (Task 9).

The first render must never call the backend: the app is pointed at an
unreachable local port and ``httpx.Client.send`` is patched to fail loudly
while recording every attempted request.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest
from streamlit.testing.v1 import AppTest

import frontend.api_client as frontend_client
from frontend.api_client import SSEEvent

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


def test_post_interrupt_then_answer_done_flow_with_fake_client(monkeypatch):
    """Full post form -> interrupt -> answer -> done flow, no network."""
    calls: list[tuple[str, Any]] = []
    network: list[httpx.Request] = []

    def deny_send(self, request, *args, **kwargs):  # noqa: ANN001
        network.append(request)
        raise AssertionError(f"unexpected real network call: {request.url}")

    class FakeBackendClient:
        def __init__(self, base_url: str) -> None:
            self.base_url = base_url

        def close(self) -> None:
            pass

        def upload_image(self, *_args: Any, **_kwargs: Any) -> str:
            raise AssertionError("no upload expected in this flow")

        def post_stream(self, payload: dict[str, Any]):
            calls.append(("post", dict(payload)))
            yield SSEEvent(
                "start", {"thread_id": "post:student_a:fake1234"}
            )
            yield SSEEvent("node", {"node": "extract_attributes"})
            yield SSEEvent(
                "interrupt",
                {
                    "thread_id": "post:student_a:fake1234",
                    "node": "ask_clarification",
                    "question": "请问它是什么颜色？",
                    "allowed_actions": ["resume"],
                },
            )

        def resume_stream(self, thread_id: str, answer: str):
            calls.append(("resume", (thread_id, answer)))
            yield SSEEvent("start", {"thread_id": thread_id})
            yield SSEEvent("node", {"node": "llm_compare"})
            yield SSEEvent(
                "done",
                {
                    "thread_id": thread_id,
                    "status": "completed",
                    "item_id": "fake-item",
                    "matches": [
                        {
                            "item_id": "fake-candidate",
                            "score": 0.91,
                            "reason": "颜色与品类一致",
                            "structured_attrs": {"color": "蓝色"},
                        }
                    ],
                },
            )

        def get_item(self, item_id: str) -> dict[str, Any]:
            calls.append(("get_item", item_id))
            return {"id": item_id, "structured_attrs": {"color": "蓝色"}}

    monkeypatch.setattr(frontend_client, "BackendClient", FakeBackendClient)
    monkeypatch.setattr(httpx.Client, "send", deny_send)

    app = _run_app(monkeypatch)
    assert app.exception == []

    app.text_area[0].input("我的黑色耳机丢在教学楼B栋-3楼了")
    contact = next(
        widget for widget in app.text_input if "联系方式" in widget.label
    )
    contact.input("demo_student@example.com")
    next(
        button for button in app.button if button.label == "提交并发帖匹配"
    ).click()
    app.run()

    assert app.exception == []
    assert any(
        "补充信息" in warning.value for warning in app.warning
    ), [warning.value for warning in app.warning]
    assert any("请问它是什么颜色" in info.value for info in app.info)
    assert calls[0][0] == "post"

    answer = next(
        widget for widget in app.text_input if "补充答案" in widget.label
    )
    answer.input("蓝色")
    next(
        button for button in app.button if button.key == "post_resume_button"
    ).click()
    app.run()

    assert app.exception == []
    assert app.error == []
    assert calls[-1] == ("resume", ("post:student_a:fake1234", "蓝色"))
    assert any("匹配完成：共 1 条候选" in success.value for success in app.success)
    captions = " ".join(caption.value for caption in app.caption)
    assert "颜色与品类一致" in captions
    assert network == []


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


def test_restore_interrupted_post_from_query_params(monkeypatch):
    """A refresh with ?thread_id=... restores the interrupt question, no network."""
    thread_id = "post:student_a:fake1234"
    thread_calls: list[str] = []
    network: list[httpx.Request] = []

    def deny_send(self, request, *args, **kwargs):  # noqa: ANN001
        network.append(request)
        raise AssertionError(f"unexpected real network call: {request.url}")

    class FakeBackendClient:
        def __init__(self, base_url: str) -> None:
            self.base_url = base_url

        def close(self) -> None:
            pass

        def thread(self, thread_id_arg: str) -> dict[str, Any]:
            thread_calls.append(thread_id_arg)
            return {
                "status": "interrupted",
                "node": "ask_clarification",
                "question": "请问它是什么颜色？",
                "allowed_actions": ["resume"],
            }

    monkeypatch.setattr(frontend_client, "BackendClient", FakeBackendClient)
    monkeypatch.setattr(httpx.Client, "send", deny_send)
    monkeypatch.setenv("BACKEND_URL", UNREACHABLE_URL)
    monkeypatch.setenv("DEMO_MODE", "true")

    app = AppTest.from_file(str(APP_PATH), default_timeout=20)
    app.query_params["thread_id"] = thread_id
    app.run()

    assert app.exception == []
    assert app.error == []
    assert thread_calls == [thread_id]
    assert app.session_state["post_thread_id"] == thread_id
    assert any("请问它是什么颜色" in info.value for info in app.info)
    assert app.query_params.get("thread_id") == thread_id

    # A rerun must not call GET /threads again (session_state["_restored_thread"]).
    app.run()
    assert thread_calls == [thread_id]
    assert network == []


def test_query_param_synced_on_interrupt_and_cleared_on_new_post(monkeypatch):
    """Interrupt stores thread_id in the URL; a fresh submit clears it."""
    thread_id = "post:student_a:fake1234"
    network: list[httpx.Request] = []

    def deny_send(self, request, *args, **kwargs):  # noqa: ANN001
        network.append(request)
        raise AssertionError(f"unexpected real network call: {request.url}")

    class FakeBackendClient:
        def __init__(self, base_url: str) -> None:
            self.base_url = base_url

        def close(self) -> None:
            pass

        def thread(self, thread_id_arg: str) -> dict[str, Any]:
            raise AssertionError(
                "restore must not run while the session owns the thread"
            )

        def post_stream(self, payload: dict[str, Any]):
            yield SSEEvent("start", {"thread_id": thread_id})
            yield SSEEvent("node", {"node": "extract_attributes"})
            yield SSEEvent(
                "interrupt",
                {
                    "thread_id": thread_id,
                    "node": "ask_clarification",
                    "question": "请问它是什么颜色？",
                    "allowed_actions": ["resume"],
                },
            )

    monkeypatch.setattr(frontend_client, "BackendClient", FakeBackendClient)
    monkeypatch.setattr(httpx.Client, "send", deny_send)

    app = _run_app(monkeypatch)
    app.text_area[0].input("我的黑色耳机丢在教学楼B栋-3楼了")
    next(
        widget for widget in app.text_input if "联系方式" in widget.label
    ).input("demo_student@example.com")
    next(
        button for button in app.button if button.label == "提交并发帖匹配"
    ).click()
    app.run()

    assert app.exception == []
    assert app.query_params.get("thread_id") == thread_id

    # Submitting a new (invalid) post clears the stale recovery parameter.
    app.text_area[0].input("")
    next(
        widget for widget in app.text_input if "联系方式" in widget.label
    ).input("")
    next(
        button for button in app.button if button.label == "提交并发帖匹配"
    ).click()
    app.run()

    assert app.exception == []
    assert "thread_id" not in app.query_params
    assert any("请填写物品描述" in error.value for error in app.error)
    assert network == []


def test_category_guidance_displays_rules_without_network(monkeypatch):
    network: list[httpx.Request] = []

    def deny_send(self, request, *args, **kwargs):  # noqa: ANN001
        network.append(request)
        raise AssertionError(f"unexpected network call: {request.url}")

    monkeypatch.setattr(httpx.Client, "send", deny_send)
    app = _run_app(monkeypatch)
    selector = next(
        sb for sb in app.selectbox if "物品分类填写引导" in sb.label
    )
    selector.select("电子数码").run()

    assert app.exception == []
    assert any("电子数码填写建议" in info.value for info in app.info)
    assert network == []
