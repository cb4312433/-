"""Reranking adapters (design §4.3 / §7.1).

- ``LocalLexicalReranker`` — deterministic jieba token-overlap scorer, used in
  demo mode (``RERANK_PROVIDER=local``) with zero network cost.
- ``HttpReranker`` — DashScope native gte-rerank plus the generic
  ``/v1/rerank`` vendors (siliconflow / jina / cohere).
- Any timeout or HTTP/parse failure returns ``[]`` so ``Task 6`` can fall back
  to RRF Top-5 instead of aborting the graph (design §9.2).
- ``llm_fallback`` / ``none`` deliberately build no reranker (cost guard:
  ``llm_compare`` does the final ordering instead of paying twice).
"""
from __future__ import annotations

import logging
from typing import Any, Protocol

import httpx

from ..config import Settings
from .tokenizer import tokenize

logger = logging.getLogger(__name__)

_HTTP_PROVIDERS = {"dashscope", "siliconflow", "jina", "cohere"}
_DASHSCOPE_PATH = "/services/rerank/text-rerank/text-rerank"


class Reranker(Protocol):
    """Rerank a candidate document list against a query."""

    async def rerank(
        self, *, query: str, documents: list[str], top_n: int = 5
    ) -> list[dict[str, Any]]:
        """Return ``[{"index": int, "score": float}]`` sorted by score desc."""


def _lexical_score(query: str, document: str) -> float:
    """Blend query coverage and Jaccard overlap (0..1, deterministic)."""
    query_tokens = set(tokenize(query))
    document_tokens = set(tokenize(document))
    if not query_tokens or not document_tokens:
        return 0.0

    overlap = len(query_tokens & document_tokens)
    coverage = overlap / len(query_tokens)
    union = len(query_tokens | document_tokens)
    jaccard = overlap / union if union else 0.0
    return 0.6 * coverage + 0.4 * jaccard


class LocalLexicalReranker:
    """Network-free deterministic reranker (demo default)."""

    async def rerank(
        self, *, query: str, documents: list[str], top_n: int = 5
    ) -> list[dict[str, Any]]:
        scored = [
            {"index": index, "score": round(_lexical_score(query, document), 6)}
            for index, document in enumerate(documents)
        ]
        scored.sort(key=lambda row: (-row["score"], row["index"]))
        return scored[: max(0, top_n)]


class HttpReranker:
    """Vendor rerank client with fail-soft semantics."""

    def __init__(
        self,
        *,
        provider: str,
        base_url: str,
        api_key: str,
        model: str,
        http_client: httpx.AsyncClient | None = None,
        timeout: float = 10.0,
    ) -> None:
        self.provider = provider.strip().lower()
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self._http_client = http_client
        self._timeout = timeout
        self._url = self._resolve_endpoint()

    def _resolve_endpoint(self) -> str:
        base = self.base_url
        if base.endswith("/rerank"):
            return base
        if self.provider == "dashscope":
            if base.endswith(_DASHSCOPE_PATH):
                return base
            if "/api/" in base:
                return f"{base}{_DASHSCOPE_PATH}"
            return f"{base}/api/v1{_DASHSCOPE_PATH}"
        if base.endswith("/v1") or base.endswith("/v2"):
            return f"{base}/rerank"
        return f"{base}/v1/rerank"

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _payload(
        self, query: str, documents: list[str], top_n: int
    ) -> dict[str, Any]:
        if self.provider == "dashscope":
            return {
                "model": self.model,
                "input": {"query": query, "documents": list(documents)},
                "parameters": {"top_n": top_n, "return_documents": False},
            }
        return {
            "model": self.model,
            "query": query,
            "documents": list(documents),
            "top_n": top_n,
        }

    async def _post(self, payload: dict[str, Any]) -> httpx.Response:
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

    @staticmethod
    def _extract_results(data: Any) -> list[Any]:
        if not isinstance(data, dict):
            return []
        output = data.get("output")
        if isinstance(output, dict) and isinstance(output.get("results"), list):
            return output["results"]
        if isinstance(data.get("results"), list):
            return data["results"]
        return []

    def _parse_rows(self, data: Any) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for item in self._extract_results(data):
            if not isinstance(item, dict):
                continue
            try:
                index = int(item["index"])
                raw_score = item.get("relevance_score")
                if raw_score is None:
                    raw_score = item.get("score", 0.0)
                score = float(raw_score)
            except (KeyError, TypeError, ValueError):
                continue
            rows.append({"index": index, "score": score})
        rows.sort(key=lambda row: (-row["score"], row["index"]))
        return rows

    async def rerank(
        self, *, query: str, documents: list[str], top_n: int = 5
    ) -> list[dict[str, Any]]:
        if not documents:
            return []

        payload = self._payload(query, documents, top_n)
        try:
            response = await self._post(payload)
        except Exception as exc:  # noqa: BLE001 - fail-soft is the contract
            logger.warning("%s rerank request failed: %s", self.provider, exc)
            return []

        if response.status_code >= 400:
            logger.warning(
                "%s rerank returned HTTP %s", self.provider, response.status_code
            )
            return []

        try:
            rows = self._parse_rows(response.json())
        except Exception as exc:  # noqa: BLE001 - malformed vendor payload
            logger.warning("%s rerank response was malformed: %s", self.provider, exc)
            return []

        return rows[: max(0, top_n)]


def _is_configured(settings: Settings) -> bool:
    return bool(
        settings.rerank_base_url.strip()
        and settings.rerank_api_key.strip()
        and settings.rerank_model.strip()
    )


def build_reranker(
    settings: Settings, *, http_client: httpx.AsyncClient | None = None
) -> Reranker | None:
    """Select the reranker described by ``RERANK_PROVIDER`` (None = RRF fallback)."""
    provider = settings.rerank_provider.strip().lower()

    if provider in {"none", "llm_fallback"}:
        return None
    if provider == "local":
        return LocalLexicalReranker()
    if provider not in _HTTP_PROVIDERS:
        logger.warning("unknown rerank provider %r; reranker disabled", provider)
        return None
    if not _is_configured(settings):
        logger.warning(
            "rerank provider %r is missing base_url/api_key/model; "
            "falling back to RRF",
            provider,
        )
        return None

    return HttpReranker(
        provider=provider,
        base_url=settings.rerank_base_url,
        api_key=settings.rerank_api_key,
        model=settings.rerank_model,
        http_client=http_client,
    )
