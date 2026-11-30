"""Fernet symmetric encryption for contact info / secret clues.

The plaintext never leaves the MCP/repository boundary; only ciphertext is
stored in Postgres.  With no configured key we atomically create
``<project root>/.fernet.key`` once so a demo restart does not lose the ability
to decrypt previous rows.  The default path is anchored to the repository, not
to the current working directory.  Production must set ``FERNET_KEY`` (design
§5.3.4); multi-process/Docker deployments MUST share it.
"""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path

from cryptography.fernet import Fernet

from backend.app.config import Settings

logger = logging.getLogger(__name__)

# Anchored to the project root (backend/app/db/crypto.py -> parents[3]).
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_KEY_PATH = PROJECT_ROOT / ".fernet.key"

# A concurrent creator may have created the file but not finished writing it;
# briefly retry reads before declaring the existing file invalid.
_KEY_READ_TIMEOUT_SECONDS = 2.0
_KEY_RETRY_INTERVAL_SECONDS = 0.01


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
        self.key_path.parent.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + _KEY_READ_TIMEOUT_SECONDS

        while True:
            try:
                fd = os.open(
                    self.key_path,
                    os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                    0o600,
                )
            except FileExistsError:
                # Another process won the creation race (or the file already
                # existed).  Re-read the winner; never overwrite it.
                existing = self._read_existing_key()
                if existing is not None:
                    return existing
                if time.monotonic() >= deadline:
                    raise ValueError(
                        f"Fernet key file {self.key_path} exists but does not contain a "
                        "valid key. Refusing to overwrite it; set FERNET_KEY or inspect "
                        "the stale file."
                    )
                # The creator may still be writing, or the file may have been
                # removed between our checks; retry the atomic create/read.
                time.sleep(_KEY_RETRY_INTERVAL_SECONDS)
                continue

            key = Fernet.generate_key()
            try:
                with os.fdopen(fd, "wb") as handle:
                    handle.write(key)
                    handle.flush()
            except BaseException:
                try:
                    self.key_path.unlink()
                except OSError:
                    pass
                raise

            try:
                self.key_path.chmod(0o600)
            except OSError:
                # Windows ACLs often ignore POSIX mode bits; best effort only.
                pass
            logger.warning(
                "FERNET_KEY not configured; generated development key at %s. "
                "Multi-process or Docker deployments MUST share FERNET_KEY "
                "(for example via .env); independent auto-generated keys cannot "
                "decrypt each other's data.",
                self.key_path,
            )
            return key

    def _read_existing_key(self) -> bytes | None:
        """Read the winner's key; ``None`` means missing/empty/partial/invalid."""
        try:
            raw = self.key_path.read_text(encoding="ascii").strip()
        except (FileNotFoundError, UnicodeDecodeError):
            return None
        if not raw:
            return None
        candidate = raw.encode("ascii")
        try:
            Fernet(candidate)
        except (TypeError, ValueError):
            return None
        return candidate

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
