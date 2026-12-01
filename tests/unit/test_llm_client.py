"""TDD tests for the OpenAI-compatible LLM client (Task 2).

All requests are served by ``httpx.MockTransport``.  The vision test uses a
tiny fake PNG file written to ``tmp_path`` and asserts the OpenAI multimodal
content-part shape with a ``data:`` URI.
"""
from __future__ import annotations

import json

import httpx
import pytest

from backend.app.config import Settings
from backend.app.services.llm_client import (
    LLMClient,
    LLMError,
    build_text_llm,
    build_vision_llm,
    extract_json_object,
)


def _client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def test_chat_json_strips_markdown_code_fence():
    bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer sk-test"
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": '```json\n{"color": "黑色", "category": "电子数码"}\n```'
                        }
                    }
                ]
            },
        )

    async with _client(handler) as client:
        llm = LLMClient(
            base_url="https://fake.example/v1",
            api_key="sk-test",
            model="qwen-plus",
            http_client=client,
            retry_backoff=0.0,
        )
        payload = await llm.chat_json(system="只输出 JSON", user="黑色耳机")

    assert payload == {"color": "黑色", "category": "电子数码"}
    assert bodies[0]["model"] == "qwen-plus"
    assert bodies[0]["temperature"] == 0
    assert bodies[0]["messages"][0] == {"role": "system", "content": "只输出 JSON"}
    assert bodies[0]["messages"][1] == {"role": "user", "content": "黑色耳机"}


def test_extract_json_object_handles_prose_and_nested_objects():
    assert extract_json_object('结果如下：{"a": {"b": 1}} 完毕') == {"a": {"b": 1}}
    assert extract_json_object('```json\n{"x": 2}\n```') == {"x": 2}


def test_extract_json_object_raises_llm_error_on_garbage():
    with pytest.raises(LLMError):
        extract_json_object("抱歉，我无法判断")


async def test_chat_text_retries_on_500_then_succeeds():
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(500, json={"error": "temporary"})
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    async with _client(handler) as client:
        llm = LLMClient(
            base_url="https://fake.example/v1",
            api_key="sk-test",
            model="qwen-plus",
            http_client=client,
            retry_backoff=0.0,
        )
        assert await llm.chat_text(system="sys", user="user") == "ok"

    assert len(calls) == 2


async def test_chat_text_raises_llm_error_after_retries_exhausted():
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(500, json={"error": "down"})

    async with _client(handler) as client:
        llm = LLMClient(
            base_url="https://fake.example/v1",
            api_key="sk-test",
            model="qwen-plus",
            http_client=client,
            retry_backoff=0.0,
        )
        with pytest.raises(LLMError):
            await llm.chat_text(system="sys", user="user")

    assert len(calls) == 3


async def test_chat_json_raises_parse_kind_on_non_json_content():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "抱歉，我无法判断"}}]},
        )

    async with _client(handler) as client:
        llm = LLMClient(
            base_url="https://fake.example/v1",
            api_key="sk-test",
            model="qwen-plus",
            http_client=client,
            retry_backoff=0.0,
        )
        with pytest.raises(LLMError) as error:
            await llm.chat_json(system="sys", user="user")

    assert error.value.kind == "parse"


async def test_vision_request_uses_data_uri_content_parts(tmp_path):
    image = tmp_path / "photo.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\nnot-a-real-png")
    bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body)
        content = body["messages"][-1]["content"]
        assert isinstance(content, list)
        assert content[0] == {"type": "text", "text": "这张图里有什么？"}
        assert content[1]["type"] == "image_url"
        assert content[1]["image_url"]["url"].startswith("data:image/png;base64,")
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"color": "黑色"}'}}]},
        )

    async with _client(handler) as client:
        llm = LLMClient(
            base_url="https://fake.example/v1",
            api_key="sk-test",
            model="qwen-vl-max",
            http_client=client,
            retry_backoff=0.0,
        )
        payload = await llm.chat_json(
            system="看图并输出 JSON", user="这张图里有什么？", images=[str(image)]
        )

    assert payload == {"color": "黑色"}
    assert bodies[0]["model"] == "qwen-vl-max"
    assert bodies[0]["temperature"] == 0
    assert bodies[0]["messages"][0]["role"] == "system"


def test_build_text_llm_and_vision_llm_return_none_without_credentials():
    assert build_text_llm(Settings()) is None
    assert build_vision_llm(Settings()) is None


def test_build_text_llm_and_vision_llm_return_clients_with_credentials():
    text_settings = Settings(
        text_llm_base_url="https://fake.example/v1",
        text_llm_api_key="sk-text",
        text_llm_model="qwen-plus",
    )
    vision_settings = Settings(
        vision_llm_base_url="https://fake.example/v1",
        vision_llm_api_key="sk-vision",
        vision_llm_model="qwen-vl-max",
    )

    text_llm = build_text_llm(text_settings)
    vision_llm = build_vision_llm(vision_settings)

    assert text_llm is not None and text_llm.model == "qwen-plus"
    assert vision_llm is not None and vision_llm.model == "qwen-vl-max"


class FakeVisionLLM:
    """Duck-typed stand-in for ``LLMClient.chat_json``."""

    def __init__(self, payloads: list[dict]):
        self.payloads = list(payloads)
        self.calls: list[dict] = []

    async def chat_json(self, *, system: str, user: str, images=None):
        self.calls.append({"system": system, "user": user, "images": images})
        return self.payloads.pop(0)


def test_encode_image_data_uri_detects_known_and_unknown_mime(tmp_path):
    from backend.app.services.vision import encode_image_data_uri

    png = tmp_path / "a.png"
    png.write_bytes(b"png-bytes")
    jpeg = tmp_path / "b.JPEG"
    jpeg.write_bytes(b"jpeg-bytes")
    webp = tmp_path / "c.webp"
    webp.write_bytes(b"webp-bytes")
    unknown = tmp_path / "d.bin"
    unknown.write_bytes(b"raw-bytes")

    assert encode_image_data_uri(png).startswith("data:image/png;base64,")
    assert encode_image_data_uri(jpeg).startswith("data:image/jpeg;base64,")
    assert encode_image_data_uri(webp).startswith("data:image/webp;base64,")
    assert encode_image_data_uri(unknown).startswith(
        "data:application/octet-stream;base64,"
    )


async def test_vision_analyzer_extract_features_normalizes_output(tmp_path):
    from backend.app.services.vision import VisionAnalyzer

    image = tmp_path / "photo.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    fake = FakeVisionLLM(
        [
            {
                "color": " 黑色 ",
                "category": "电子数码",
                "distinctive_features": "外壳有划痕",
                "visible_text": "WH-1000XM5",
                "visual_caption": " 黑色耳机盒，外壳有划痕，盒盖贴星星贴纸 ",
                "brand": "索尼",
                "secret_clue": "金色贴纸",
            }
        ]
    )
    analyzer = VisionAnalyzer(fake)
    features = await analyzer.extract_features(str(image))

    assert features == {
        "color": "黑色",
        "category": "电子数码",
        "distinctive_features": "外壳有划痕",
        "visible_text": "WH-1000XM5",
        "visual_caption": "黑色耳机盒，外壳有划痕，盒盖贴星星贴纸",
    }
    call = fake.calls[0]
    assert call["images"][0].startswith("data:image/png;base64,")
    assert "电子数码" in call["system"]
    # The vision schema must mandate the objective visual caption (design §5.3).
    assert "visual_caption" in call["system"]


async def test_vision_analyzer_cross_check_normalizes_and_clamps(tmp_path):
    from backend.app.services.vision import VisionAnalyzer

    query = tmp_path / "query.png"
    query.write_bytes(b"query")
    candidate = tmp_path / "candidate.jpg"
    candidate.write_bytes(b"candidate")
    fake = FakeVisionLLM(
        [{"same_item": "true", "confidence": "1.5", "reason": "同样的划痕"}]
    )
    analyzer = VisionAnalyzer(fake)
    result = await analyzer.cross_check(str(query), str(candidate))

    assert result == {
        "same_item": True,
        "confidence": 1.0,
        "reason": "同样的划痕",
    }
    assert len(fake.calls[0]["images"]) == 2


def test_build_vision_analyzer_returns_none_without_llm():
    from backend.app.services.vision import VisionAnalyzer, build_vision_analyzer

    assert build_vision_analyzer(None) is None
    assert isinstance(build_vision_analyzer(FakeVisionLLM([])), VisionAnalyzer)


async def test_chat_with_tools_parses_tool_calls_and_final_content():
    bodies: list[dict] = []
    responses = [
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "keyword_search",
                                    "arguments": '{"keywords": "罗技 鼠标 黑色"}',
                                },
                            }
                        ],
                    }
                }
            ]
        },
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": '{"matches": []}',
                    }
                }
            ]
        },
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json=responses.pop(0))

    tools = [
        {
            "type": "function",
            "function": {
                "name": "keyword_search",
                "description": "search by keywords",
                "parameters": {"type": "object", "properties": {"keywords": {"type": "string"}}},
            },
        }
    ]
    async with _client(handler) as client:
        llm = LLMClient(
            base_url="https://fake.example/v1",
            api_key="sk-test",
            model="glm-5.3",
            http_client=client,
            retry_backoff=0.0,
        )
        first = await llm.chat_with_tools(
            messages=[{"role": "user", "content": "找鼠标"}],
            tools=tools,
        )
        second = await llm.chat_with_tools(
            messages=[{"role": "user", "content": "继续"}],
            tools=tools,
        )

    assert first["content"] is None
    assert len(first["tool_calls"]) == 1
    assert first["tool_calls"][0]["function"]["name"] == "keyword_search"
    assert second["tool_calls"] == []
    assert second["content"] == '{"matches": []}'
    assert bodies[0]["tools"] == tools
    assert bodies[0]["tool_choice"] == "auto"


async def test_chat_text_does_not_retry_on_timeout():
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        raise httpx.ReadTimeout("timed out", request=request)

    async with _client(handler) as client:
        llm = LLMClient(
            base_url="https://fake.example/v1",
            api_key="sk-test",
            model="qwen-plus",
            http_client=client,
            retry_backoff=0.0,
        )
        with pytest.raises(LLMError):
            await llm.chat_text(system="sys", user="user")

    assert len(calls) == 1


def test_encode_image_data_uri_shrinks_oversized_real_image(tmp_path):
    import base64
    import io
    import os
    from PIL import Image
    from backend.app.services.vision import encode_image_data_uri

    large_path = tmp_path / "large.jpg"
    # High-entropy pixel noise simulates a real phone photo (> 256 KB raw JPEG).
    large = Image.frombytes("RGB", (2400, 1800), os.urandom(2400 * 1800 * 3))
    large.save(large_path, format="JPEG", quality=92)
    raw_len = large_path.stat().st_size

    uri = encode_image_data_uri(large_path, max_side=800)
    assert uri.startswith("data:image/jpeg;base64,")
    b64 = uri.split(",", 1)[1]
    decoded = base64.b64decode(b64)
    with Image.open(io.BytesIO(decoded)) as out:
        assert max(out.size) <= 800
    assert len(decoded) < raw_len

