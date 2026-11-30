"""Fernet symmetric encryption for contact info / secret clues.

The plaintext never leaves the MCP/repository boundary; only ciphertext is
stored in Postgres.  With no configured key we generate ``.fernet.key`` once so
a demo restart does not lose the ability to decrypt previous rows.  Production
must set ``FERNET_KEY`` (design §5.3.4).
"""
from __future__ import annotations

import logging
from pathlib import Path

from cryptography.fernet import Fernet

from backend.app.config import Settings

logger = logging.getLogger(__name__)

DEFAULT_KEY_PATH = Path(".fernet.key")


def _as_key_bytes(key: str | bytes) -> bytes:
    if isinstance(key, bytes):
        return key.strip()
    return str(key).strip().encode("ascii")


class FernetCipher:
    """Thin Fernet wrapper with deterministic str ciphertext."""

    def __init__(
        self,
        key: str | bytes | None = None,
        *,
        key_path: str | Path | None = None,
    ) -> None:
        self.key_path = Path(key_path) if key_path is not None else DEFAULT_KEY_PATH
        if key is None:
            key = self._load_or_create_key()
        self._fernet = Fernet(_as_key_bytes(key))

    def _load_or_create_key(self) -> bytes:
        if self.key_path.exists():
            key = self.key_path.read_text(encoding="ascii").strip()
            if not key:
                raise ValueError(f"Fernet key file is empty: {self.key_path}")
            return key.encode("ascii")

        key = Fernet.generate_key()
        self.key_path.parent.mkdir(parents=True, exist_ok=True)
        self.key_path.write_text(key.decode("ascii"), encoding="ascii")
        try:
            self.key_path.chmod(0o600)
        except OSError:
            # Windows ACLs often ignore POSIX mode bits; best effort only.
            pass
        logger.warning(
            "FERNET_KEY not configured; generated development key at %s. "
            "Set FERNET_KEY in .env before running with real data.",
            self.key_path,
        )
        return key

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        key_path: str | Path | None = None,
    ) -> "FernetCipher":
        configured = (settings.fernet_key or "").strip()
        if configured:
            return cls(configured, key_path=key_path)
        return cls(None, key_path=key_path)

    def encrypt(self, plaintext: str) -> str:
        """Return a URL-safe base64 Fernet token as text."""
        token = self._fernet.encrypt(str(plaintext).encode("utf-8"))
        return token.decode("ascii")

    def decrypt(self, token: str | bytes) -> str:
        """Decrypt a token; raises ``cryptography.fernet.InvalidToken`` on mismatch."""
        raw = token.encode("ascii") if isinstance(token, str) else token
        return self._fernet.decrypt(raw).decode("utf-8")
