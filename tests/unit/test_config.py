"""Tests for backend.app.config.Settings (TDD: written before implementation)."""
from __future__ import annotations

import pytest

from backend.app.config import Settings, get_settings

# Every environment variable the Settings model understands.  Tests must be
# hermetic: the developer machine may already export some of these.
ENV_KEYS = [
    "DEMO_MODE",
    "DATABASE_URL",
    "MCP_URL",
    "MCP_HOST",
    "MCP_PORT",
    "TEXT_LLM_BASE_URL",
    "TEXT_LLM_API_KEY",
    "TEXT_LLM_MODEL",
    "VISION_LLM_BASE_URL",
    "VISION_LLM_API_KEY",
    "VISION_LLM_MODEL",
    "EMBEDDING_PROVIDER",
    "EMBEDDING_BASE_URL",
    "EMBEDDING_API_KEY",
    "EMBEDDING_MODEL",
    "EMBEDDING_DIM",
    "EMBEDDING_CACHE_DIR",
    "RERANK_PROVIDER",
    "RERANK_BASE_URL",
    "RERANK_API_KEY",
    "RERANK_MODEL",
    "LANGFUSE_PUBLIC_KEY",
    "LANGFUSE_SECRET_KEY",
    "LANGFUSE_HOST",
    "FERNET_KEY",
    "UPLOAD_DIR",
    "TRACE_LOG_PATH",
    "EVAL_DATABASE_URL",
]


@pytest.fixture(autouse=True)
def _hermetic_env(monkeypatch):
    """Clear project env vars and ignore any local .env file."""
    for key in ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    # Do not let a developer's .env file leak into assertions.
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_demo_mode_defaults_to_true():
    settings = Settings(_env_file=None)

    assert settings.demo_mode is True


def test_explicit_defaults_match_contract():
    settings = Settings(_env_file=None)

    assert settings.embedding_dim == 1024
    assert settings.rerank_provider == "local"
    assert settings.fernet_key == ""
    assert settings.upload_dir == "uploads"
    assert settings.trace_log_path == "logs/traces.jsonl"
    assert settings.eval_database_url == ""


def test_no_api_keys_means_no_llm_providers():
    settings = Settings(_env_file=None)

    assert settings.text_llm_enabled is False
    assert settings.vision_llm_enabled is False
    assert settings.embedding_enabled is False


def test_database_url_is_read_from_environment(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:pass@localhost:5433/campus")

    settings = Settings(_env_file=None)

    assert settings.database_url == "postgresql://user:pass@localhost:5433/campus"


def test_llm_enabled_flags_require_base_url_key_and_model():
    for prefix in ("text_llm", "vision_llm", "embedding"):
        enabled = Settings(
            _env_file=None,
            **{
                f"{prefix}_base_url": "https://api.example.com/v1",
                f"{prefix}_api_key": "sk-test",
                f"{prefix}_model": "test-model",
            },
        )
        assert getattr(enabled, f"{prefix}_enabled") is True

        missing_key = Settings(
            _env_file=None,
            **{
                f"{prefix}_base_url": "https://api.example.com/v1",
                f"{prefix}_api_key": "",
                f"{prefix}_model": "test-model",
            },
        )
        assert getattr(missing_key, f"{prefix}_enabled") is False


def test_rerank_uses_llm_fallback_only_for_that_provider():
    assert Settings(_env_file=None).rerank_uses_llm_fallback is False
    assert (
        Settings(_env_file=None, rerank_provider="llm_fallback").rerank_uses_llm_fallback
        is True
    )
    assert (
        Settings(_env_file=None, rerank_provider="dashscope").rerank_uses_llm_fallback
        is False
    )


def test_get_settings_is_cached(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://cached/db")

    first = get_settings()
    second = get_settings()

    assert first is second
    assert first.database_url == "postgresql://cached/db"
