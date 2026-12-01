"""TDD tests for the embedding adapters (Task 2).

Every HTTP call is served by ``httpx.MockTransport``; no test touches a real
network or requires an API key.
"""
from __future__ import annotations

import json
import math

import httpx
import pytest

from backend.app.config import Settings
from backend.app.services.embeddings import (
    EmbeddingError,
    FastEmbedEmbedding,
    HashingEmbedding,
    OpenAIEmbedding,
    build_embedder,
)


def _cosine(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right))
    norm_left = math.sqrt(sum(a * a for a in left))
    norm_right = math.sqrt(sum(b * b for b in right))
    if not norm_left or not norm_right:
        return 0.0
    return dot / (norm_left * norm_right)


async def test_hashing_embedding_is_deterministic_and_normalized():
    embedder = HashingEmbedding(dimension=1024)
    text = "黑色 AirPods Pro 耳机掉在教学楼B栋"

    first = await embedder.embed_one(text)
    second = await embedder.embed_one(text)

    assert len(first) == 1024
    assert first == second
    assert math.isclose(math.sqrt(sum(v * v for v in first)), 1.0, abs_tol=1e-6)


async def test_hashing_embedding_batch_matches_single_embedding():
    embedder = HashingEmbedding(dimension=1024)
    texts = ["黑色耳机", "蓝色学生证"]
    batch = await embedder.embed(texts)

    assert len(batch) == 2
    assert batch[0] == await embedder.embed_one(texts[0])
    assert batch[1] == await embedder.embed_one(texts[1])


async def test_hashing_embedding_puts_similar_chinese_text_closer():
    embedder = HashingEmbedding(dimension=1024)
    anchor = await embedder.embed_one("黑色AirPods Pro耳机")
    similar = await embedder.embed_one("黑色的苹果耳机 airpods pro")
    unrelated = await embedder.embed_one("教学楼B栋三楼捡到一张学生证")

    assert _cosine(anchor, similar) > 0.5
    assert _cosine(anchor, similar) > _cosine(anchor, unrelated) + 0.2


async def test_openai_embedding_posts_expected_request_and_validates_dimensions():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        body = json.loads(request.content)
        assert request.method == "POST"
        assert request.url.path == "/v1/embeddings"
        assert request.headers["authorization"] == "Bearer sk-test"
        assert body["model"] == "text-embedding-v3"
        assert body["input"] == ["hello", "world"]
        assert body["dimensions"] == 1024
        return httpx.Response(
            200,
            json={"data": [{"embedding": [0.01] * 1024} for _ in body["input"]]},
        )

    settings = Settings(
        embedding_base_url="https://fake.example/v1",
        embedding_api_key="sk-test",
        embedding_model="text-embedding-v3",
    )
    transport = httpx.MockTransport(handler)

    async with httpx.AsyncClient(transport=transport) as client:
        embedder = OpenAIEmbedding(settings, http_client=client)
        vectors = await embedder.embed(["hello", "world"])

    assert len(vectors) == 2
    assert all(len(vector) == 1024 for vector in vectors)
    assert len(seen) == 1


async def test_openai_embedding_rejects_wrong_vector_dimension():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"embedding": [0.1] * 512}]})

    settings = Settings(
        embedding_base_url="https://fake.example/v1",
        embedding_api_key="sk-test",
        embedding_model="text-embedding-v3",
    )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        embedder = OpenAIEmbedding(settings, http_client=client, retry_backoff=0.0)
        with pytest.raises(EmbeddingError):
            await embedder.embed(["hello"])


async def test_openai_embedding_embed_one_returns_single_vector():
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["input"] == ["hello"]
        return httpx.Response(200, json={"data": [{"embedding": [0.03] * 1024}]})

    settings = Settings(
        embedding_base_url="https://fake.example/v1",
        embedding_api_key="sk-test",
        embedding_model="text-embedding-v3",
    )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        embedder = OpenAIEmbedding(settings, http_client=client, retry_backoff=0.0)
        vector = await embedder.embed_one("hello")

    assert len(vector) == 1024
    assert vector[0] == pytest.approx(0.03)


async def test_openai_embedding_retries_transient_500_twice():
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        if len(calls) <= 2:
            return httpx.Response(500, json={"error": "temporary"})
        body = json.loads(request.content)
        return httpx.Response(
            200,
            json={"data": [{"embedding": [0.02] * 1024} for _ in body["input"]]},
        )

    settings = Settings(
        embedding_base_url="https://fake.example/v1",
        embedding_api_key="sk-test",
        embedding_model="text-embedding-v3",
    )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        embedder = OpenAIEmbedding(settings, http_client=client, retry_backoff=0.0)
        vectors = await embedder.embed(["hello"])

    assert len(calls) == 3
    assert vectors[0][0] == pytest.approx(0.02)


async def test_openai_embedding_raises_after_retries_exhausted():
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(500, json={"error": "down"})

    settings = Settings(
        embedding_base_url="https://fake.example/v1",
        embedding_api_key="sk-test",
        embedding_model="text-embedding-v3",
    )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        embedder = OpenAIEmbedding(settings, http_client=client, retry_backoff=0.0)
        with pytest.raises(EmbeddingError):
            await embedder.embed(["hello"])

    assert len(calls) == 3


def test_build_embedder_selects_hashing_without_keys_and_openai_with_keys():
    assert isinstance(build_embedder(Settings(_env_file=None)), HashingEmbedding)

    configured = Settings(
        _env_file=None,
        embedding_base_url="https://fake.example/v1",
        embedding_api_key="sk-test",
        embedding_model="text-embedding-v3",
    )
    assert isinstance(build_embedder(configured), OpenAIEmbedding)
    assert build_embedder(configured).dimension == 1024

    fast = Settings(
        _env_file=None,
        embedding_provider="fastembed",
        embedding_model="Qwen/Qwen3-Embedding-0.6B-Q",
        embedding_cache_dir=".models/fastembed",
    )
    embedder = build_embedder(fast)
    assert isinstance(embedder, FastEmbedEmbedding)
    assert embedder.dimension == 1024
    assert embedder.model_name == "Qwen/Qwen3-Embedding-0.6B-Q"


async def test_fastembed_embedding_validates_dimension_and_caches_model(tmp_path):
    class FakeModel:
        def __init__(self, dim: int) -> None:
            self.dim = dim
            self.calls: list[list[str]] = []

        def embed(self, texts):
            batch = list(texts)
            self.calls.append(batch)
            for _ in batch:
                yield [0.05] * self.dim

    fake = FakeModel(1024)
    embedder = FastEmbedEmbedding(cache_dir=tmp_path)
    embedder._model = fake

    vec = await embedder.embed_one("苹果无线耳机")
    assert len(vec) == 1024
    assert fake.calls == [["苹果无线耳机"]]

    bad = FastEmbedEmbedding(cache_dir=tmp_path)
    bad._model = FakeModel(512)
    with pytest.raises(EmbeddingError):
        await bad.embed(["test"])
