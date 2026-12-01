"""TDD tests for the shared image-path allowlist (design §5.3 / §9.1).

Posted images stay strict (``<upload_dir>/<32-hex>.<ext>``); the demo corpus
adds a second trusted root so seeded ``data/demo_images/<safe-name>.png`` rows
can be cross-checked without opening any other local file.
"""
from __future__ import annotations

import uuid
from pathlib import Path

import pytest

from backend.app.services.image_paths import (
    DEMO_IMAGE_PREFIX,
    validate_demo_image_path,
    validate_image_path,
    validate_uploaded_image_path,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEMO_ITEM = "data/demo_images/item_01.png"


def test_repository_demo_png_is_accepted_by_the_combined_validator():
    assert (REPO_ROOT / DEMO_ITEM).is_file()

    path = validate_image_path(DEMO_ITEM, "uploads")

    assert path is not None
    assert path.name == "item_01.png"


def test_demo_validator_resolves_under_the_trusted_root():
    path = validate_demo_image_path(DEMO_ITEM)

    assert path is not None
    assert path.resolve().parent == (REPO_ROOT / "data" / "demo_images").resolve()


def test_uploaded_image_shape_still_works_through_the_combined_validator(tmp_path):
    filename = f"{uuid.uuid4().hex}.png"
    (tmp_path / filename).write_bytes(b"\\x89PNG upload")

    path = validate_image_path(f"{tmp_path.as_posix()}/{filename}", tmp_path.as_posix())

    assert path is not None
    assert path.name == filename


@pytest.mark.parametrize(
    "candidate",
    [
        "data/demo_images/../demo_seed.json",
        "data/demo_images/../../README.md",
        "data/demo_images/../uploads/item_01.png",
        "/tmp/data/demo_images/item_01.png",
        f"{DEMO_IMAGE_PREFIX}/not-safe.png/../item_01.png",
        "data/demo_images/item_01.jpg",
        "data/demo_images/sub/item_01.png",
        "data/demo_images/ITEM_01.PNG",
        "data/other_images/item_01.png",
        "uploads/data/demo_images/item_01.png",
    ],
)
def test_malicious_or_non_png_demo_paths_are_rejected(candidate):
    assert validate_demo_image_path(candidate) is None
    assert validate_image_path(candidate, "uploads") is None


def test_demo_images_are_never_accepted_as_api_uploads():
    # The API upload endpoint must keep requiring its own 32-hex file shape.
    assert validate_uploaded_image_path(DEMO_ITEM, "uploads") is None


def test_non_hex_upload_name_is_still_rejected(tmp_path):
    filename = "not-a-hex-name.png"
    (tmp_path / filename).write_bytes(b"\\x89PNG upload")

    assert validate_uploaded_image_path(f"{tmp_path.as_posix()}/{filename}", tmp_path) is None
    assert validate_image_path(f"{tmp_path.as_posix()}/{filename}", tmp_path) is None
