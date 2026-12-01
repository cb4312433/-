"""Fernet symmetric encryption for contact info.

The plaintext never leaves the MCP/repository boundary; only ciphertext is
stored in Postgres.  Key resolution (design §5.3.4):

1. explicit ``FERNET_KEY`` (recommended; required in production);
2. explicit ``key_path`` argument -> legacy atomic key-file mode (tests/dev);
3. no key + ``DEMO_MODE=true`` -> public fixed demo key + prominent warning;
4. no key + ``DEMO_MODE=false`` -> fail fast (never generate a random key).

The fixed demo key keeps separate API/MCP processes decrypting the same rows
across restarts without a shared key file.  It is public and must never be used
in production; set ``FERNET_KEY`` explicitly there.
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

#: Public, DEMO-ONLY Fernet key.  Used only when DEMO_MODE=true and no
#: FERNET_KEY/key file is configured.  Never use this in production.
DEMO_FERNET_KEY = "86QMg_TEXHeE7y60-irjpPTW9TzC_kyz08Z_CN6DRvo="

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
        # An explicit key_path is the legacy/development key-file mode used by
        # tests and by callers that want a project-local persistent key.
        if key_path is not None:
            return cls(None, key_path=key_path)
        if settings.demo_mode:
            logger.warning(
                "DEMO_MODE=true with no FERNET_KEY: using the public built-in "
                "demo key. This is NOT safe for production; set FERNET_KEY."
            )
            return cls(DEMO_FERNET_KEY, key_path=key_path)
        raise RuntimeError(
            "FERNET_KEY is required when DEMO_MODE=false; refusing to generate "
            "an ephemeral key because it would make stored contact_info_enc "
            "undecryptable after restart."
        )

    def encrypt(self, plaintext: str) -> str:
        """Return a URL-safe base64 Fernet token as text."""
        token = self._fernet.encrypt(str(plaintext).encode("utf-8"))
        return token.decode("ascii")

    def decrypt(self, token: str | bytes) -> str:
        """Decrypt a token; raises ``cryptography.fernet.InvalidToken`` on mismatch."""
        raw = token.encode("ascii") if isinstance(token, str) else token
        return self._fernet.decrypt(raw).decode("utf-8")
