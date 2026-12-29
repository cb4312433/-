"""Unit tests for ``frontend/api_client.py`` (Task 9, TDD).

Every HTTP interaction is served by :class:`httpx.MockTransport`; no socket is
ever opened and no real backend is required.
"""
from __future__ import annotations

import json

import httpx
import pytest

from frontend.api_client import BackendClient, BackendError, SSEEvent, parse_sse_lines

BASE_URL = "http://backend.test:8100"


def _client(handler) -> BackendClient:
    """A BackendClient wired to an in-memory transport."""
    return BackendClient(
        base_url=BASE_URL,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


def _stream_response(*blocks: str) -> httpx.Response:
    body = "".join(block for block in blocks)
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        content=body.encode("utf-8"),
    )


# ---------------------------------------------------------------------------
# SSE parsing
# ---------------------------------------------------------------------------


def test_parse_sse_lines_joins_multiple_data_lines_and_ignores_heartbeats():
    lines = [
        ": ping",
        "",
        "event: node",
        'data: {"thread_id": "post:student_a:abcd",',
        'data: "node": "extract"}',
        "",
        ": keep-alive",
        "",
        "event: done",
        'data: {"thread_id": "post:student_a:abcd", "matches": '
        '[{"item_id": "item-1", "score": 0.72}]}',
        "",
    ]

    events = list(parse_sse_lines(lines))

    assert events == [
        SSEEvent(
            event="node",
            data={"thread_id": "post:student_a:abcd", "node": "extract"},
        ),
        SSEEvent(
            event="done",
            data={
                "thread_id": "post:student_a:abcd",
                "matches": [{"item_id": "item-1", "score": 0.72}],
            },
        ),
    ]


def test_parse_sse_lines_skips_malformed_empty_and_non_object_data():
    lines = [
        "event: node",
        "data: {not valid json}",
        "",
        "event: node",
        "data: [1, 2]",
        "",
        "event: node",
        "data:",
        "",
        "event: done",
        'data: {"ok": true}',
        "",
    ]

    assert list(parse_sse_lines(lines)) == [SSEEvent(event="done", data={"ok": True})]


def test_parse_sse_lines_ignores_unknown_fields_and_keeps_unknown_events():
    lines = [
        "id: 42",
        "retry: 5000",
        'data: {"a": 1}',
        "",
        "event: custom",
        "id: 7",
        'data: {"b": 2}',
        "",
        "event: start",
        'data: {}',
    ]

    assert list(parse_sse_lines(lines)) == [
        SSEEvent(event="message", data={"a": 1}),
        SSEEvent(event="custom", data={"b": 2}),
        # No trailing blank line: the final block is still flushed at EOF.
        SSEEvent(event="start", data={}),
    ]


def test_parse_sse_lines_handles_crlf_and_empty_stream():
    lines = ["event: node\r", 'data: {"node": "recall"}\r', "\r"]

    assert list(parse_sse_lines(lines)) == [
        SSEEvent(event="node", data={"node": "recall"})
    ]
    assert list(parse_sse_lines([])) == []


# ---------------------------------------------------------------------------
# Client construction / configuration
# ---------------------------------------------------------------------------


def test_base_url_comes_from_environment_without_any_network_call(monkeypatch):
    monkeypatch.setenv("BACKEND_URL", "http://env.test:9000")
    called: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        called.append(request)
        raise AssertionError("constructing a client must not send requests")

    client = BackendClient()
    try:
        assert client.base_url == "http://env.test:9000"
        assert called == []
    finally:
        client.close()


def test_default_base_url_when_environment_variable_is_absent(monkeypatch):
    monkeypatch.delenv("BACKEND_URL", raising=False)
    client = BackendClient()
    try:
        assert client.base_url == "http://127.0.0.1:8100"
    finally:
        client.close()


# ---------------------------------------------------------------------------
# SSE endpoints: POST /posts and POST /threads/{id}/resume
# ---------------------------------------------------------------------------


def test_post_stream_sends_json_body_and_yields_all_events():
    payload = {
        "post_type": "lost",
        "raw_text": "黑色耳机丢在教学楼B栋",
        "contact_info": "13800000000",
        "demo_user_id": "student_a",
        "image_path": "uploads/abc123.png",
    }
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        assert request.method == "POST"
        assert request.url.path == "/posts"
        assert json.loads(request.content) == payload
        return _stream_response(
            'event: start\ndata: {"thread_id": "post:student_a:abcd"}\n\n',
            ': ping\n\n',
            'event: node\ndata: {"thread_id": "post:student_a:abcd", '
            '"node": "extract"}\n\n',
            'event: interrupt\ndata: {"thread_id": "post:student_a:abcd", '
            '"node": "clarify", "question": "请问什么颜色？"}\n\n',
        )

    events = list(_client(handler).post_stream(payload))

    assert [event.event for event in events] == ["start", "node", "interrupt"]
    assert events[1].data == {"thread_id": "post:student_a:abcd", "node": "extract"}
    assert events[2].data["question"] == "请问什么颜色？"
    assert len(requests) == 1


def test_resume_stream_posts_answer_and_manual_approve_flag():
    bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/threads/claim:student_b:1234/resume"
        bodies.append(json.loads(request.content))
        return _stream_response(
            'event: done\ndata: {"thread_id": "claim:student_b:1234", '
            '"status": "passed", "contact_info": "13800138000"}\n\n',
        )

    client = _client(handler)
    events = list(
        client.resume_stream(
            "claim:student_b:1234", "蓝色小熊贴纸", manual_approve=True
        )
    )

    assert bodies == [{"answer": "蓝色小熊贴纸", "manual_approve": True}]
    assert events == [
        SSEEvent(
            event="done",
            data={
                "thread_id": "claim:student_b:1234",
                "status": "passed",
                "contact_info": "13800138000",
            },
        )
    ]


def test_resume_stream_manual_approve_defaults_to_false():
    bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return _stream_response('event: done\ndata: {"status": "passed"}\n\n')

    list(_client(handler).resume_stream("post:student_a:abcd", "蓝色"))

    assert bodies == [{"answer": "蓝色", "manual_approve": False}]


def test_post_stream_non_200_raises_backend_error_with_json_detail():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(410, json={"detail": "发帖内容已过期，请重新发帖。"})

    with pytest.raises(BackendError) as info:
        list(_client(handler).post_stream({"raw_text": "x"}))

    assert info.value.status_code == 410
    assert info.value.detail == "发帖内容已过期，请重新发帖。"


def test_post_stream_422_validation_detail_is_made_readable():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            422,
            json={
                "detail": [
                    {
                        "loc": ["body", "raw_text"],
                        "msg": "Field required",
                        "type": "missing",
                    }
                ]
            },
        )

    with pytest.raises(BackendError) as info:
        list(_client(handler).post_stream({}))

    assert info.value.status_code == 422
    assert "raw_text" in info.value.detail
    assert "Field required" in info.value.detail


# ---------------------------------------------------------------------------
# Claims / items / eval / items detail / uploads
# ---------------------------------------------------------------------------


def test_claim_posts_payload_and_returns_json():
    payload = {"target_item_id": "item-1", "claimant_demo_id": "student_c"}
    expected = {
        "claim_id": "claim-1",
        "thread_id": "claim:student_c:abcd",
        "status": "interrupted",
        "has_secret_clue": True,
        "verification_question": "杯子底部有什么贴纸？",
        "allowed_actions": ["resume", "manual_approve"],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/claims"
        assert json.loads(request.content) == payload
        return httpx.Response(200, json=expected)

    assert _client(handler).claim(payload) == expected


@pytest.mark.parametrize(
    ("status", "detail"),
    [
        (409, "该物品已被他人抢先认领。"),
        (404, "目标物品不存在或已被删除。"),
        (422, "this post has no verification clue; claims require demo mode"),
        (403, "manual_approve requires DEMO_MODE=true"),
    ],
)
def test_claim_maps_http_errors_to_backend_error(status, detail):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json={"detail": detail})

    with pytest.raises(BackendError) as info:
        _client(handler).claim({"target_item_id": "item-1"})

    assert info.value.status_code == status
    assert info.value.detail == detail


def test_items_builds_query_parameters_and_returns_list():
    expected = [
        {
            "id": "item-1",
            "post_type": "found",
            "status": "open",
            "raw_text": "捡到蓝色保温杯",
        }
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path == "/items"
        assert dict(request.url.params) == {
            "post_type": "found",
            "status": "open",
            "limit": "50",
        }
        return httpx.Response(200, json=expected)

    assert _client(handler).items(post_type="found", status="open") == expected


def test_items_omits_unset_filters():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/items"
        assert dict(request.url.params) == {"limit": "50"}
        return httpx.Response(200, json=[])

    assert _client(handler).items(q="   ", category=" ") == []


def test_items_forwards_search_and_category_filters():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/items"
        assert dict(request.url.params) == {
            "post_type": "found",
            "status": "open",
            "q": "蓝色 图书馆",
            "category": "生活用品",
            "limit": "50",
        }
        return httpx.Response(200, json=[])

    assert (
        _client(handler).items(
            post_type="found",
            status="open",
            q=" 蓝色 图书馆 ",
            category=" 生活用品 ",
        )
        == []
    )


def test_thread_reads_state_and_maps_404():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path == "/threads/post:student_a:abcd"
        return httpx.Response(
            200,
            json={
                "status": "interrupted",
                "node": "clarify",
                "question": "什么颜色？",
                "allowed_actions": ["resume"],
            },
        )

    state = _client(handler).thread("post:student_a:abcd")
    assert state["status"] == "interrupted"
    assert state["question"] == "什么颜色？"

    def missing(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"detail": "unknown thread: nope"})

    with pytest.raises(BackendError) as info:
        _client(missing).thread("nope")
    assert info.value.status_code == 404
    assert info.value.detail == "unknown thread: nope"


def test_get_item_returns_public_detail_and_maps_404():
    def success(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/items/item-1"
        return httpx.Response(
            200,
            json={
                "id": "item-1",
                "post_type": "found",
                "status": "open",
                "raw_text": "蓝色保温杯",
                "structured_attrs": {"color": "蓝色"},
            },
        )

    item = _client(success).get_item("item-1")
    assert item["structured_attrs"] == {"color": "蓝色"}

    def missing(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"detail": "item not found"})

    with pytest.raises(BackendError) as info:
        _client(missing).get_item("item-1")
    assert info.value.status_code == 404
    assert info.value.detail == "item not found"


def test_eval_report_returns_dict_when_present():
    report = {"groups": {"A": {"hit@1": 0.5}}, "meta": {"query_count": 70}}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/eval/report"
        return httpx.Response(200, json=report)

    assert _client(handler).eval_report() == report


def test_eval_report_returns_none_on_404():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"detail": "eval report not found"})

    assert _client(handler).eval_report() is None


def test_upload_image_sends_multipart_and_returns_image_path():
    image = b"\x89PNG\r\n\x1a\nfake-image-bytes"

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/uploads"
        content_type = request.headers["content-type"]
        assert content_type.startswith("multipart/form-data; boundary=")
        body = request.content
        assert b'name="file"' in body
        assert b'filename="photo.png"' in body
        assert b"Content-Type: image/png" in body
        assert image in body
        return httpx.Response(200, json={"image_path": "uploads/deadbeef.png"})

    path = _client(handler).upload_image("photo.png", image, "image/png")

    assert path == "uploads/deadbeef.png"


def test_upload_image_maps_http_errors():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(415, json={"detail": "unsupported image type"})

    with pytest.raises(BackendError) as info:
        _client(handler).upload_image("file.txt", b"not-an-image", "text/plain")

    assert info.value.status_code == 415
    assert info.value.detail == "unsupported image type"
