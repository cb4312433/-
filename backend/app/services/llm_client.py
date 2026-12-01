"""OpenAI-compatible chat client for the TEXT_LLM / VISION_LLM adapters.

Contract (design §4.3, §7.1):

- ``POST {base}/chat/completions`` with ``{"model", "messages", "temperature": 0}``
- text messages use plain string content; vision messages use the multimodal
  content-part list ``[{"type": "text", ...}, {"type": "image_url", ...}]`` with
  a ``data:{mime};base64,...`` URI
- transport errors / 5xx are retried twice, then ``LLMError`` is raised
- ``chat_json`` tolerates markdown code fences / surrounding prose but raises
  ``LLMError(kind="parse")`` when no JSON object can be recovered

Callers (``Extractor``, graph nodes) decide how to degrade; this layer never
silently returns garbage.
"""
from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx

from ..config import Settings

_DEFAULT_TIMEOUT = 30.0
_RETRIES = 2


class LLMError(RuntimeError):
    """LLM call/parse failure.

    ``kind`` is ``"request"`` for transport/HTTP failures and ``"parse"`` when
    the response did not contain a usable JSON object; the extractor uses this
    distinction to emit ``llm_call_failed`` vs ``llm_parse_failed`` warnings.
    """

    def __init__(self, message: str, *, kind: str = "request") -> None:
        super().__init__(message)
        self.kind = kind


def _strip_code_fences(text: str) -> str:
    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped

    newline = stripped.find("\n")
    stripped = stripped[newline + 1:] if newline != -1 else stripped[3:]
    stripped = stripped.rstrip()
    if stripped.endswith("```"):
        stripped = stripped[:-3]
    return stripped.strip()


def extract_json_object(text: str) -> dict[str, Any]:
    """Recover the first JSON object from an LLM response.

    Handles ```json fences, a leading explanation, and trailing prose.  Raises
    ``LLMError(kind="parse")`` when no object can be decoded.
    """
    if not isinstance(text, str) or not text.strip():
        raise LLMError("LLM returned an empty response", kind="parse")

    cleaned = _strip_code_fences(text)
    start = cleaned.find("{")
    if start == -1:
        raise LLMError("LLM response did not contain a JSON object", kind="parse")

    decoder = json.JSONDecoder()
    try:
        payload, _end = decoder.raw_decode(cleaned[start:])
    except json.JSONDecodeError as exc:
        raise LLMError(f"LLM returned invalid JSON: {exc}", kind="parse") from exc

    if not isinstance(payload, dict):
        raise LLMError("LLM response JSON was not an object", kind="parse")
    return payload


class LLMClient:
    """Minimal OpenAI-compatible chat completions client."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        http_client: httpx.AsyncClient | None = None,
        timeout: float = _DEFAULT_TIMEOUT,
        retries: int = _RETRIES,
        retry_backoff: float = 0.1,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self._url = f"{self.base_url}/chat/completions"
        self._http_client = http_client
        self._timeout = timeout
        self._retries = retries
        self._retry_backoff = retry_backoff

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    @staticmethod
    def _image_data_uri(image: str) -> str:
        if isinstance(image, str) and image.startswith("data:"):
            return image
        # Imported lazily to avoid a module import cycle (vision imports this
        # module's error type only at call time).
        from .vision import encode_image_data_uri

        return encode_image_data_uri(image)

    def _messages(
        self,
        system: str,
        user: str,
        images: list[str] | None,
    ) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = [{"role": "system", "content": system}]
        if images:
            content: list[dict[str, Any]] = [{"type": "text", "text": user}]
            for image in images:
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": self._image_data_uri(image)},
                    }
                )
            messages.append({"role": "user", "content": content})
        else:
            messages.append({"role": "user", "content": user})
        return messages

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

    @staticmethod
    def _extract_text_content(content: Any) -> str | None:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            text_parts = [
                part.get("text", "")
                for part in content
                if isinstance(part, dict)
                and part.get("type") in (None, "text")
                and isinstance(part.get("text"), str)
            ]
            if text_parts:
                return "\n".join(text_parts)
        return None

    async def _post_with_retries(self, payload: dict[str, Any]) -> dict[str, Any]:
        for attempt in range(self._retries + 1):
            try:
                response = await self._post(payload)
            except httpx.TimeoutException as exc:
                raise LLMError(
                    f"LLM request timed out after {self._timeout}s: {exc}"
                ) from exc
            except httpx.HTTPError as exc:
                if attempt < self._retries:
                    await asyncio.sleep(self._retry_backoff)
                    continue
                raise LLMError(
                    f"LLM transport failed after {self._retries + 1} attempts: {exc}"
                ) from exc

            if response.status_code >= 500:
                if attempt < self._retries:
                    await asyncio.sleep(self._retry_backoff)
                    continue
                raise LLMError(
                    f"LLM endpoint returned HTTP {response.status_code}"
                )

            if response.status_code >= 400:
                raise LLMError(
                    "LLM endpoint returned "
                    f"HTTP {response.status_code}: {response.text[:200]}"
                )

            try:
                data = response.json()
            except ValueError as exc:
                raise LLMError("LLM endpoint returned a malformed JSON envelope") from exc

            try:
                message = data["choices"][0]["message"]
            except (KeyError, IndexError, TypeError) as exc:
                raise LLMError("LLM response did not contain message") from exc
            if not isinstance(message, dict):
                raise LLMError("LLM response message was not an object")
            return message

        # Defensive: the loop always returns or raises.
        raise LLMError("LLM request failed")

    async def _complete(self, messages: list[dict[str, Any]]) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
        }
        message = await self._post_with_retries(payload)
        text = self._extract_text_content(message.get("content"))
        if text is None:
            raise LLMError("LLM response content was not text")
        return text

    async def chat_with_tools(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        tool_choice: str = "auto",
    ) -> dict[str, Any]:
        """Single-turn tool-calling completion returning assistant content and tool_calls."""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "tool_choice": tool_choice,
            "temperature": 0,
        }
        message = await self._post_with_retries(payload)
        raw_calls = message.get("tool_calls")
        tool_calls = (
            [call for call in raw_calls if isinstance(call, dict)]
            if isinstance(raw_calls, list)
            else []
        )
        content = self._extract_text_content(message.get("content"))
        if content is None and not tool_calls:
            raise LLMError("LLM tool response contained neither content nor tool_calls")
        return {
            "role": "assistant",
            "content": content,
            "tool_calls": tool_calls,
        }

    async def chat_text(self, *, system: str, user: str) -> str:
        """Single-turn text completion returning the raw assistant message."""
        messages = self._messages(system, user, images=None)
        return await self._complete(messages)

    async def chat_json(
        self,
        *,
        system: str,
        user: str,
        images: list[str] | None = None,
    ) -> dict[str, Any]:
        """Single-turn completion that must contain one JSON object."""
        messages = self._messages(system, user, images=images)
        content = await self._complete(messages)
        return extract_json_object(content)


def build_text_llm(
    settings: Settings, *, http_client: httpx.AsyncClient | None = None
) -> LLMClient | None:
    """Return a text LLM client only when ``TEXT_LLM_*`` is fully configured."""
    if not settings.text_llm_enabled:
        return None
    return LLMClient(
        base_url=settings.text_llm_base_url,
        api_key=settings.text_llm_api_key,
        model=settings.text_llm_model,
        http_client=http_client,
        timeout=45.0,
        retries=1,
    )


def build_vision_llm(
    settings: Settings, *, http_client: httpx.AsyncClient | None = None
) -> LLMClient | None:
    """Return a vision LLM client only when ``VISION_LLM_*`` is configured."""
    if not settings.vision_llm_enabled:
        return None
    return LLMClient(
        base_url=settings.vision_llm_base_url,
        api_key=settings.vision_llm_api_key,
        model=settings.vision_llm_model,
        http_client=http_client,
        timeout=60.0,
        retries=1,
    )
