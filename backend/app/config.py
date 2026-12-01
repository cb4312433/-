"""Application settings (environment-driven, no API key required to boot).

Design reference: M1-M5 spec §4 `[工程决策] 模型与 Rerank 三组独立配置`.
All external providers are *optional*: when the API key is missing the demo
mode falls back to deterministic local implementations (Task 2).  Keep the
``*_enabled`` properties here so every adapter asks the same question.
"""
from __future__ import annotations

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Environment configuration loaded from ``.env`` (if present) or env vars."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # -- demo / infrastructure ------------------------------------------------
    demo_mode: bool = True
    database_url: str = "postgresql://postgres:postgres@127.0.0.1:5433/campus_lost_found"
    mcp_url: str = "http://127.0.0.1:8200/mcp"
    mcp_host: str = "127.0.0.1"
    mcp_port: int = 8200

    # -- text LLM (OpenAI-compatible) -----------------------------------------
    text_llm_base_url: str = ""
    text_llm_api_key: str = ""
    text_llm_model: str = ""

    # -- vision LLM (OpenAI-compatible multimodal) ----------------------------
    vision_llm_base_url: str = ""
    vision_llm_api_key: str = ""
    vision_llm_model: str = ""

    # -- embedding (OpenAI-compatible or local fastembed, locked to 1024) ---
    embedding_provider: str = "auto"
    embedding_base_url: str = ""
    embedding_api_key: str = ""
    embedding_model: str = ""
    embedding_dim: int = Field(default=1024, gt=0)
    embedding_cache_dir: str = ".models/fastembed"

    # -- rerank (independent vendor endpoint) ---------------------------------
    rerank_provider: str = "local"
    rerank_base_url: str = ""
    rerank_api_key: str = ""
    rerank_model: str = ""

    # -- tracing (Langfuse; falls back to local JSONL without keys) -----------
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"

    # -- local storage / security ---------------------------------------------
    fernet_key: str = ""
    upload_dir: str = "uploads"
    trace_log_path: str = "logs/traces.jsonl"
    eval_database_url: str = ""

    @property
    def text_llm_enabled(self) -> bool:
        """True only when a text LLM endpoint, key and model are all configured."""
        return _configured(
            self.text_llm_base_url, self.text_llm_api_key, self.text_llm_model
        )

    @property
    def vision_llm_enabled(self) -> bool:
        """True only when a vision LLM endpoint, key and model are all configured."""
        return _configured(
            self.vision_llm_base_url, self.vision_llm_api_key, self.vision_llm_model
        )

    @property
    def embedding_enabled(self) -> bool:
        """True only when an embedding endpoint, key and model are all configured."""
        return _configured(
            self.embedding_base_url, self.embedding_api_key, self.embedding_model
        )

    @property
    def rerank_uses_llm_fallback(self) -> bool:
        """``llm_fallback`` skips the dedicated rerank node (design §4.3)."""
        return self.rerank_provider.strip().lower() == "llm_fallback"


def _configured(base_url: str, api_key: str, model: str) -> bool:
    return bool(base_url.strip() and api_key.strip() and model.strip())


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings singleton."""
    return Settings()
