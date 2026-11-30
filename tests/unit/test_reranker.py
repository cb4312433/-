"""TDD tests for rerank adapters (Task 2).

HTTP providers are exercised with ``httpx.MockTransport``; local reranking is
deterministic and network-free.
"""
from __future__ import annotations

import json
import logging

import httpx
import pytest

from backend.app.config import Settings
from backend.app.services.reranker import (
    HttpReranker,
    LocalLexicalReranker,
    build_reranker,
)


async def test_local_reranker_orders_by_token_overlap_deterministically():
    reranker = LocalLexicalReranker()
    documents = [
        "蓝色学生证掉在运动场",
        "黑色AirPods Pro耳机掉在教学楼B栋-3楼",
        "白色耳机",
    ]

    first = await reranker.rerank(
        query="黑色AirPods耳机在教学楼B栋", documents=documents, top_n=3
    )
    second = await reranker.rerank(
        query="黑色AirPods耳机在教学楼B栋", documents=documents, top_n=3
    )

    assert first == second
    assert [row["index"] for row in first] == [1, 2, 0]
    assert first[0]["score"] > first[1]["score"] > first[2]["score"]
    assert all(isinstance(row["score"], float) for row in first)


async def test_local_reranker_honors_top_n():
    reranker = LocalLexicalReranker()
    documents = ["黑色耳机", "蓝色学生证", "白色耳机", "黑色耳机盒", "食堂餐卡"]

    result = await reranker.rerank(query="黑色耳机", documents=documents, top_n=2)

    assert len(result) == 2
    assert result[0]["index"] == 0


async def test_dashscope_reranker_posts_native_payload_and_parses_output():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        body = json.loads(request.content)
        assert request.url.path == "/api/v1/services/rerank/text-rerank/text-rerank"
        assert request.headers["authorization"] == "Bearer sk-rerank"
        assert body["model"] == "gte-rerank"
        assert body["input"]["query"] == "充电线"
        assert body["input"]["documents"] == ["doc-a", "doc-b", "doc-c"]
        assert body["parameters"]["top_n"] == 2
        return httpx.Response(
            200,
            json={
                "output": {
                    "results": [
                        {"index": 2, "relevance_score": 0.91},
                        {"index": 0, "relevance_score": 0.12},
                    ]
                }
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        reranker = HttpReranker(
            provider="dashscope",
            base_url="https://fake.example",
            api_key="sk-rerank",
            model="gte-rerank",
            http_client=client,
        )
        result = await reranker.rerank(
            query="充电线", documents=["doc-a", "doc-b", "doc-c"], top_n=2
        )

    assert result == [
        {"index": 2, "score": 0.91},
        {"index": 0, "score": 0.12},
    ]
    assert len(seen) == 1


async def test_v1_rerank_provider_parses_results_shape():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/rerank"
        return httpx.Response(
            200,
            json={
                "results": [
                    {"index": 0, "relevance_score": 0.25},
                    {"index": 2, "relevance_score": 0.88},
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        reranker = HttpReranker(
            provider="jina",
            base_url="https://fake.example/v1",
            api_key="sk-jina",
            model="jina-reranker-v2",
            http_client=client,
        )
        result = await reranker.rerank(query="耳机", documents=["a", "b", "c"], top_n=2)

    assert result == [
        {"index": 2, "score": 0.88},
        {"index": 0, "score": 0.25},
    ]


async def test_http_reranker_returns_empty_list_on_timeout():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.TimeoutException("timed out")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        reranker = HttpReranker(
            provider="dashscope",
            base_url="https://fake.example",
            api_key="sk-rerank",
            model="gte-rerank",
            http_client=client,
        )
        assert await reranker.rerank(query="耳机", documents=["a", "b"]) == []


async def test_http_reranker_returns_empty_list_on_http_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "down"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        reranker = HttpReranker(
            provider="cohere",
            base_url="https://fake.example/v1",
            api_key="sk-cohere",
            model="rerank-v3",
            http_client=client,
        )
        assert await reranker.rerank(query="耳机", documents=["a", "b"]) == []


def test_build_reranker_provider_selection(caplog):
    assert isinstance(build_reranker(Settings()), LocalLexicalReranker)
    assert build_reranker(Settings(rerank_provider="llm_fallback")) is None
    assert build_reranker(Settings(rerank_provider="none")) is None

    with caplog.at_level(logging.WARNING):
        assert build_reranker(Settings(rerank_provider="dashscope")) is None
    assert "rerank" in caplog.text.lower()

    configured = Settings(
        rerank_provider="dashscope",
        rerank_base_url="https://fake.example",
        rerank_api_key="sk-rerank",
        rerank_model="gte-rerank",
    )
    assert isinstance(build_reranker(configured), HttpReranker)

    with caplog.at_level(logging.WARNING):
        assert build_reranker(Settings(rerank_provider="mystery-vendor")) is None
