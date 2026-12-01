"""Embedding adapters (design §4 `[工程决策]` 模型三组独立配置).

Two interchangeable providers keep the pgvector dimension locked to 1024:

- ``HashingEmbedding`` — deterministic, network-free demo fallback.  It hashes
  character 2/3-grams plus tokenizer tokens with ``blake2b`` into a signed
  1024-dim vector and L2-normalizes it, so semantically close Chinese strings
  still get a high cosine similarity without any API key.
- ``OpenAIEmbedding`` — OpenAI-compatible ``POST {base}/embeddings`` client.
  It always sends ``dimensions`` explicitly and validates every returned
  vector so a provider that ignores the dimension can never corrupt pgvector.

No key -> hashing fallback, never a hard failure (design §9.2).
"""
from __future__ import annotations

import asyncio
import hashlib
import os
from pathlib import Path
from typing import Protocol

import httpx

from ..config import Settings
from .tokenizer import normalize_text, tokenize

_DEFAULT_DIMENSION = 1024
_DEFAULT_FASTEMBED_MODEL = "Qwen/Qwen3-Embedding-0.6B-Q"
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_RETRIES = 2
# Token features carry a little more weight than raw character n-grams so that
# alias-canonicalized tokens ("果子耳机" -> "airpods") dominate the similarity.
_TOKEN_WEIGHT = 2.0
_NGRAM_WEIGHT = 1.0


class EmbeddingError(RuntimeError):
    """Raised when an embedding provider cannot return usable 1024-dim vectors."""


class EmbeddingProvider(Protocol):
    """Common interface consumed by the repository / graph layers."""

    dimension: int

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts."""

    async def embed_one(self, text: str) -> list[float]:
        """Embed a single text."""


class HashingEmbedding:
    """Deterministic signed feature-hashing embedder (demo / offline mode)."""

    def __init__(self, dimension: int = _DEFAULT_DIMENSION) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        self.dimension = dimension

    def _features(self, text: str) -> list[tuple[str, float]]:
        normalized = normalize_text(text)
        tokens = tokenize(text)
        features: list[tuple[str, float]] = [
            (f"tok:{token}", _TOKEN_WEIGHT) for token in tokens if token
        ]
        for n in (2, 3):
            if len(normalized) >= n:
                for start in range(len(normalized) - n + 1):
                    features.append((f"c{n}:{normalized[start:start + n]}", _NGRAM_WEIGHT))
        return features

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        for feature, weight in self._features(text):
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=16).digest()
            value = int.from_bytes(digest, "big")
            index = value % self.dimension
            sign = 1.0 if (value >> 64) & 1 else -1.0
            vector[index] += sign * weight

        norm = sum(component * component for component in vector) ** 0.5
        if norm == 0.0:
            return vector
        return [component / norm for component in vector]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    async def embed_one(self, text: str) -> list[float]:
        return self._vector(text)


class OpenAIEmbedding:
    """OpenAI-compatible embedding client with retry + dimension validation."""

    def __init__(
        self,
        settings: Settings,
        *,
        http_client: httpx.AsyncClient | None = None,
        timeout: float = 30.0,
        retries: int = _RETRIES,
        retry_backoff: float = 0.1,
    ) -> None:
        self.dimension = settings.embedding_dim
        self._url = f"{settings.embedding_base_url.rstrip('/')}/embeddings"
        self._api_key = settings.embedding_api_key
        self._model = settings.embedding_model
        self._http_client = http_client
        self._timeout = timeout
        self._retries = retries
        self._retry_backoff = retry_backoff

    @property
    def model(self) -> str:
        return self._model

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

    async def _post(self, payload: dict) -> httpx.Response:
        if self._http_client is not None:
            return await self._http_client.post(
                self._url,
                json=payload,
                headers=self._headers(),
                timeout=self._timeout,
            )
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            return await client.post(
                self._url,
                json=payload,
                headers=self._headers(),
            )

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        payload = {
            "model": self._model,
            "input": list(texts),
            "dimensions": self.dimension,
        }

        last_error: Exception | None = None
        for attempt in range(self._retries + 1):
            try:
                response = await self._post(payload)
            except httpx.HTTPError as exc:
                last_error = exc
                if attempt < self._retries:
                    await asyncio.sleep(self._retry_backoff)
                    continue
                raise EmbeddingError(
                    f"embedding transport failed after {self._retries + 1} attempts: {exc}"
                ) from exc

            if response.status_code >= 500:
                last_error = EmbeddingError(
                    f"embedding endpoint returned HTTP {response.status_code}"
                )
                if attempt < self._retries:
                    await asyncio.sleep(self._retry_backoff)
                    continue
                raise last_error

            if response.status_code >= 400:
                raise EmbeddingError(
                    "embedding endpoint returned "
                    f"HTTP {response.status_code}: {response.text[:200]}"
                )

            try:
                data = response.json()
                vectors = [
                    [float(component) for component in item["embedding"]]
                    for item in data["data"]
                ]
            except (KeyError, TypeError, ValueError) as exc:
                raise EmbeddingError("embedding response is malformed") from exc

            if len(vectors) != len(texts):
                raise EmbeddingError(
                    f"embedding count mismatch: expected {len(texts)}, got {len(vectors)}"
                )
            for vector in vectors:
                if len(vector) != self.dimension:
                    raise EmbeddingError(
                        f"embedding dimension mismatch: expected {self.dimension}, "
                        f"got {len(vector)}"
                    )
            return vectors

        # Defensive: the loop always returns or raises.
        raise EmbeddingError(f"embedding request failed: {last_error}")

    async def embed_one(self, text: str) -> list[float]:
        vectors = await self.embed([text])
        return vectors[0]


class FastEmbedEmbedding:
    """Local ONNX semantic embedder backed by ``fastembed`` (0 API cost)."""

    def __init__(
        self,
        *,
        model_name: str = _DEFAULT_FASTEMBED_MODEL,
        dimension: int = _DEFAULT_DIMENSION,
        cache_dir: str | Path = ".models/fastembed",
    ) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        self.dimension = dimension
        self.model_name = (model_name or _DEFAULT_FASTEMBED_MODEL).strip()
        raw_cache = Path(cache_dir or ".models/fastembed")
        self.cache_dir = raw_cache if raw_cache.is_absolute() else (_PROJECT_ROOT / raw_cache)
        self._model = None
        self._load_lock = asyncio.Lock()

    def _load_model_sync(self):
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:
            raise EmbeddingError(
                "fastembed is not installed; install fastembed or switch EMBEDDING_PROVIDER"
            ) from exc

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        return TextEmbedding(
            model_name=self.model_name,
            cache_dir=str(self.cache_dir),
        )

    async def _ensure_model(self):
        if self._model is not None:
            return self._model
        async with self._load_lock:
            if self._model is None:
                self._model = await asyncio.to_thread(self._load_model_sync)
        return self._model

    def _embed_sync(self, model, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for raw_vec in model.embed(list(texts)):
            vec = [float(x) for x in raw_vec]
            if len(vec) != self.dimension:
                raise EmbeddingError(
                    f"embedding dimension mismatch: expected {self.dimension}, got {len(vec)}"
                )
            vectors.append(vec)
        if len(vectors) != len(texts):
            raise EmbeddingError(
                f"embedding count mismatch: expected {len(texts)}, got {len(vectors)}"
            )
        return vectors

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = await self._ensure_model()
        return await asyncio.to_thread(self._embed_sync, model, list(texts))

    async def embed_one(self, text: str) -> list[float]:
        vectors = await self.embed([text])
        return vectors[0]


def build_embedder(settings: Settings) -> EmbeddingProvider:
    """Select OpenAI-compatible, local fastembed, or deterministic hashing embedder."""
    provider = settings.embedding_provider.strip().lower()
    if provider == "hashing":
        return HashingEmbedding(dimension=settings.embedding_dim)
    if provider in {"fastembed", "local_model"}:
        return FastEmbedEmbedding(
            model_name=settings.embedding_model or _DEFAULT_FASTEMBED_MODEL,
            dimension=settings.embedding_dim,
            cache_dir=settings.embedding_cache_dir,
        )
    if settings.embedding_enabled:
        return OpenAIEmbedding(settings)
    return HashingEmbedding(dimension=settings.embedding_dim)
