"""Tests for FernetCipher (TDD: written before implementation)."""
from __future__ import annotations

import logging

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
