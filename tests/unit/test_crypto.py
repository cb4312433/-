"""Tests for FernetCipher (TDD: written before implementation)."""
from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

import pytest
from cryptography.fernet import Fernet, InvalidToken

from backend.app.config import Settings
from backend.app.db.crypto import FernetCipher


def _settings(**overrides) -> Settings:
    return Settings(_env_file=None, **overrides)


def test_roundtrip_returns_original_plaintext():
    key = Fernet.generate_key()
    cipher = FernetCipher(key)

    token = cipher.encrypt("13800001111 张同学")

    assert token != "13800001111 张同学"
    assert cipher.decrypt(token) == "13800001111 张同学"


def test_ciphertext_from_another_key_cannot_be_decrypted():
    token = FernetCipher(Fernet.generate_key()).encrypt("secret clue")

    other = FernetCipher(Fernet.generate_key())

    with pytest.raises(InvalidToken):
        other.decrypt(token)


def test_from_settings_uses_configured_key():
    key = Fernet.generate_key()
    settings = _settings(fernet_key=key.decode())

    cipher = FernetCipher.from_settings(settings, key_path=None)

    assert cipher.decrypt(cipher.encrypt("联系方式")) == "联系方式"


def test_from_settings_generates_and_persists_key_file(tmp_path, caplog):
    key_path = tmp_path / ".fernet.key"
    settings = _settings(fernet_key="")

    with caplog.at_level(logging.WARNING):
        cipher = FernetCipher.from_settings(settings, key_path=key_path)

    assert key_path.exists()
    assert key_path.read_text(encoding="ascii").strip()
    assert "fernet.key" in caplog.text
    # Operators must know that per-process auto-generated keys diverge.
    assert "multi-process" in caplog.text.lower()
    assert "docker" in caplog.text.lower()

    second = FernetCipher.from_settings(settings, key_path=key_path)
    token = cipher.encrypt("跨实例仍然可解")
    assert second.decrypt(token) == "跨实例仍然可解"


def test_from_settings_reads_existing_key_file(tmp_path):
    key_path = tmp_path / ".fernet.key"
    key = Fernet.generate_key()
    key_path.write_text(key.decode(), encoding="ascii")

    cipher = FernetCipher.from_settings(_settings(fernet_key=""), key_path=key_path)

    direct = FernetCipher(key)
    assert direct.decrypt(cipher.encrypt("hello")) == "hello"


def test_default_key_path_is_project_root_anchored(monkeypatch, tmp_path):
    import backend.app.db.crypto as crypto_module

    expected = Path(crypto_module.__file__).resolve().parents[3] / ".fernet.key"
    assert crypto_module.DEFAULT_KEY_PATH == expected
    assert crypto_module.DEFAULT_KEY_PATH.is_absolute()

    shared_key_path = tmp_path / "shared" / ".fernet.key"
    monkeypatch.setattr(crypto_module, "DEFAULT_KEY_PATH", shared_key_path)
    settings = _settings(fernet_key="")

    first_cwd = tmp_path / "cwd-first"
    second_cwd = tmp_path / "cwd-second"
    first_cwd.mkdir()
    second_cwd.mkdir()

    monkeypatch.chdir(first_cwd)
    first_cipher = FernetCipher.from_settings(settings, key_path=shared_key_path)
    monkeypatch.chdir(second_cwd)
    second_cipher = FernetCipher.from_settings(settings, key_path=shared_key_path)

    assert shared_key_path.exists()
    assert first_cipher.decrypt(second_cipher.encrypt("from-second")) == "from-second"
    assert second_cipher.decrypt(first_cipher.encrypt("from-first")) == "from-first"


def test_concurrent_first_time_creation_uses_a_single_key(tmp_path):
    settings = _settings(fernet_key="")
    key_path = tmp_path / "concurrent" / ".fernet.key"
    barrier = threading.Barrier(2, timeout=5)
    results: list[FernetCipher] = []
    errors: list[BaseException] = []

    def build_cipher() -> None:
        try:
            barrier.wait()
            results.append(FernetCipher.from_settings(settings, key_path=key_path))
        except BaseException as exc:  # surfaced via ``errors`` below
            errors.append(exc)

    threads = [threading.Thread(target=build_cipher) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert not errors, errors
    assert len(results) == 2
    first, second = results
    assert first.decrypt(second.encrypt("created-by-second")) == "created-by-second"
    assert second.decrypt(first.encrypt("created-by-first")) == "created-by-first"


def test_partial_key_file_is_retried_until_creator_finishes(tmp_path):
    key_path = tmp_path / "pending.fernet.key"
    key_path.write_text("", encoding="ascii")  # winner created, not written yet
    generated = Fernet.generate_key()

    def finish_creation() -> None:
        time.sleep(0.05)
        key_path.write_text(generated.decode("ascii"), encoding="ascii")

    writer = threading.Thread(target=finish_creation)
    writer.start()
    try:
        cipher = FernetCipher.from_settings(_settings(fernet_key=""), key_path=key_path)
    finally:
        writer.join(timeout=10)

    direct = FernetCipher(generated)
    assert direct.decrypt(cipher.encrypt("raced")) == "raced"


def test_demo_mode_without_key_uses_fixed_public_key_and_warns(monkeypatch, tmp_path, caplog):
    import backend.app.db.crypto as crypto_module

    monkeypatch.setattr(crypto_module, "DEFAULT_KEY_PATH", tmp_path / ".fernet.key")
    settings = _settings(fernet_key="", demo_mode=True)

    with caplog.at_level(logging.WARNING):
        first = FernetCipher.from_settings(settings)
        second = FernetCipher.from_settings(settings)

    assert not (tmp_path / ".fernet.key").exists()
    assert "demo" in caplog.text.lower()
    assert "not safe for production" in caplog.text.lower()
    assert first.decrypt(second.encrypt("共享演示密钥")) == "共享演示密钥"
    assert FernetCipher(crypto_module.DEMO_FERNET_KEY).decrypt(first.encrypt("direct")) == "direct"


def test_non_demo_without_key_fails_fast(tmp_path):
    settings = _settings(fernet_key="", demo_mode=False)

    with pytest.raises(RuntimeError, match="FERNET_KEY is required"):
        FernetCipher.from_settings(settings, key_path=None)
