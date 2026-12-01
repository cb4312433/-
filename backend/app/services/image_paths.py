"""Strict allowlist for image paths read by the vision adapters.

``image_path`` can arrive from the API body, from a row written through the MCP
``persist_item_post`` tool, or from an older database row.  The vision adapter
reads whatever path it is given and ships its bytes to a multimodal provider, so
a single unvalidated path is an arbitrary-local-file-read primitive.  This
module is the one rule shared by the API, Graph A and the MCP boundary.

Two trusted roots exist (design §5.3/§9.1):

* uploaded images (user supplied)::

    <upload_dir>/<32 lowercase hex>.(png|jpg|jpeg|webp|gif)

* demo corpus images (shipped with the repository)::

    data/demo_images/<safe-name>.png

Anything else (absolute paths, traversal, symlinks resolving outside the trusted
root, other filenames or a missing file) is rejected before any read.  The API
upload endpoint keeps using :func:`validate_uploaded_image_path` so a demo asset
can never be posted as a user upload.
"""
from __future__ import annotations

import os
import re
from pathlib import Path, PurePosixPath

IMAGE_EXTENSIONS: tuple[str, ...] = ("png", "jpg", "jpeg", "webp", "gif")
IMAGE_FILENAME_PATTERN = r"[0-9a-f]{32}\.(?:png|jpg|jpeg|webp|gif)"
_IMAGE_FILENAME_RE = re.compile(rf"^{IMAGE_FILENAME_PATTERN}$")

# Demo corpus: lowercase safe filename + .png only, resolved under the checkout.
DEMO_IMAGE_PREFIX = "data/demo_images"
DEMO_IMAGE_ROOT = Path(__file__).resolve().parents[3] / "data" / "demo_images"
DEMO_FILENAME_PATTERN = r"[a-z0-9][a-z0-9_-]{0,63}\.png"
_DEMO_FILENAME_RE = re.compile(rf"^{DEMO_FILENAME_PATTERN}$")


def upload_prefix(upload_dir: str | os.PathLike[str]) -> str:
    """Return the configured upload directory as a forward-slash prefix."""
    return str(PurePosixPath(str(upload_dir).replace("\\", "/")))


def _as_candidate(image_path: object) -> str | None:
    if isinstance(image_path, os.PathLike):
        candidate = os.fspath(image_path)
    elif isinstance(image_path, str):
        candidate = image_path
    else:
        return None
    candidate = candidate.strip()
    return candidate or None


def validate_uploaded_image_path(
    image_path: object, upload_dir: str | os.PathLike[str]
) -> Path | None:
    """Return the on-disk path when it is a genuine uploaded image, else ``None``.

    The check is deliberately exact: the string must be
    ``<upload_prefix>/<32-hex>.<ext>`` and the resolved file must be a regular
    file whose parent is the resolved upload directory.  The file is never
    opened here.
    """
    candidate = _as_candidate(image_path)
    if candidate is None:
        return None

    prefix = upload_prefix(upload_dir)
    match = re.fullmatch(rf"{re.escape(prefix)}/({IMAGE_FILENAME_PATTERN})", candidate)
    if match is None:
        return None

    filename = match.group(1)
    if not _IMAGE_FILENAME_RE.fullmatch(filename):
        return None

    target = Path(upload_dir) / filename
    try:
        resolved_base = Path(upload_dir).resolve(strict=False)
        resolved_target = target.resolve(strict=True)
    except (OSError, RuntimeError):
        return None
    if resolved_target.parent != resolved_base or not resolved_target.is_file():
        return None
    return target


def validate_demo_image_path(image_path: object) -> Path | None:
    """Return the on-disk path when it is a shipped demo image, else ``None``.

    Only ``data/demo_images/<safe>.png`` is trusted: lowercase alphanumeric /
    ``_`` / ``-`` characters, a ``.png`` suffix, and a resolved parent equal to
    the checkout's demo image directory.  The file is never opened here.
    """
    candidate = _as_candidate(image_path)
    if candidate is None:
        return None

    match = re.fullmatch(
        rf"{re.escape(DEMO_IMAGE_PREFIX)}/({DEMO_FILENAME_PATTERN})", candidate
    )
    if match is None:
        return None

    filename = match.group(1)
    if not _DEMO_FILENAME_RE.fullmatch(filename):
        return None

    target = DEMO_IMAGE_ROOT / filename
    try:
        resolved_base = DEMO_IMAGE_ROOT.resolve(strict=False)
        resolved_target = target.resolve(strict=True)
    except (OSError, RuntimeError):
        return None
    if resolved_target.parent != resolved_base or not resolved_target.is_file():
        return None
    return target


def validate_image_path(
    image_path: object, upload_dir: str | os.PathLike[str]
) -> Path | None:
    """Combined allowlist used by Graph A and the MCP boundary.

    Uploaded images keep their strict 32-hex shape; demo corpus images are
    accepted only from the trusted ``data/demo_images`` root.
    """
    uploaded = validate_uploaded_image_path(image_path, upload_dir)
    if uploaded is not None:
        return uploaded
    return validate_demo_image_path(image_path)


__all__ = [
    "DEMO_FILENAME_PATTERN",
    "DEMO_IMAGE_PREFIX",
    "DEMO_IMAGE_ROOT",
    "IMAGE_EXTENSIONS",
    "IMAGE_FILENAME_PATTERN",
    "upload_prefix",
    "validate_demo_image_path",
    "validate_image_path",
    "validate_uploaded_image_path",
]
