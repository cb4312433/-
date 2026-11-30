"""Strict allowlist for image paths produced by the upload endpoint.

``image_path`` can arrive from the API body, from a row written through the MCP
``persist_item_post`` tool, or from an older database row.  The vision adapter
reads whatever path it is given and ships its bytes to a multimodal provider, so
a single unvalidated path is an arbitrary-local-file-read primitive.  This
module is the one rule shared by the API, Graph A and the MCP boundary:

    <upload_dir>/<32 lowercase hex>.(png|jpg|jpeg|webp|gif)

Anything else (absolute paths, traversal, symlinks resolving outside the
directory, other filenames or a missing file) is rejected before any read.
"""
from __future__ import annotations

import os
import re
from pathlib import Path, PurePosixPath

IMAGE_EXTENSIONS: tuple[str, ...] = ("png", "jpg", "jpeg", "webp", "gif")
IMAGE_FILENAME_PATTERN = r"[0-9a-f]{32}\.(?:png|jpg|jpeg|webp|gif)"
_IMAGE_FILENAME_RE = re.compile(rf"^{IMAGE_FILENAME_PATTERN}$")


def upload_prefix(upload_dir: str | os.PathLike[str]) -> str:
    """Return the configured upload directory as a forward-slash prefix."""
    return str(PurePosixPath(str(upload_dir).replace("\\", "/")))


def validate_uploaded_image_path(
    image_path: object, upload_dir: str | os.PathLike[str]
) -> Path | None:
    """Return the on-disk path when it is a genuine uploaded image, else ``None``.

    The check is deliberately exact: the string must be
    ``<upload_prefix>/<32-hex>.<ext>`` and the resolved file must be a regular
    file whose parent is the resolved upload directory.  The file is never
    opened here.
    """
    if isinstance(image_path, os.PathLike):
        candidate = os.fspath(image_path)
    elif isinstance(image_path, str):
        candidate = image_path
    else:
        return None
    candidate = candidate.strip()
    if not candidate:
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


__all__ = [
    "IMAGE_EXTENSIONS",
    "IMAGE_FILENAME_PATTERN",
    "upload_prefix",
    "validate_uploaded_image_path",
]
