"""Contract tests for the offline demo images and the judge calibration gold set.

Design reference: spec sections 8.1 and 9.1.  The tests deliberately re-run the
Pillow generator into a temp directory so ``scripts/generate_demo_images.py`` is
exercised end-to-end and determinism is proven without touching the committed
assets.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from PIL import Image

from scripts.generate_demo_images import (
    DEFAULT_OUTPUT_DIR,
    IMAGE_SIZE,
    MANIFEST_NAME,
    generate_images,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
IMAGE_DIR = DATA_DIR / "demo_images"

ITEM_IMAGE_COUNT = 18
QUERY_IMAGE_COUNT = 4

REQUIRED_MANIFEST_FIELDS = {
    "filename",
    "kind",
    "category",
    "brand",
    "model",
    "color",
    "sticker_caption",
}

KINDS = {"item", "query_match", "query_mismatch"}
CATEGORIES = {
    "电子数码",
    "数码配件",
    "证件卡片",
    "学习用品",
    "服饰箱包",
    "生活用品",
    "运动器材",
    "其他",
}


def _load_json(name: str):
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


def _manifest() -> dict:
    return json.loads((IMAGE_DIR / MANIFEST_NAME).read_text(encoding="utf-8"))


def _png_files(pattern: str) -> list[Path]:
    return sorted(IMAGE_DIR.glob(pattern))


def _assert_valid_png(path: Path) -> str:
    with Image.open(path) as image:
        assert image.format == "PNG", path.name
        assert image.size == IMAGE_SIZE, (path.name, image.size)
        assert image.width >= 640 and image.height >= 480, (path.name, image.size)
        image.load()
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# PNG assets
# ---------------------------------------------------------------------------


def test_item_images_are_18_valid_distinct_pngs():
    paths = _png_files("item_*.png")
    assert len(paths) == ITEM_IMAGE_COUNT
    assert 15 <= len(paths) <= 20

    hashes = {_assert_valid_png(path) for path in paths}
    assert len(hashes) == len(paths), "item images must be visually distinct bytes"


def test_query_images_are_4_valid_distinct_pngs():
    paths = _png_files("query_*.png")
    assert len(paths) == QUERY_IMAGE_COUNT
    assert 3 <= len(paths) <= 5
    expected = {
        "query_match_01.png",
        "query_match_02.png",
        "query_mismatch_01.png",
        "query_mismatch_02.png",
    }
    assert {path.name for path in paths} == expected

    hashes = {_assert_valid_png(path) for path in paths}
    assert len(hashes) == len(paths), "query images must be visually distinct bytes"


def test_demo_pngs_stay_small_for_the_repository():
    pngs = _png_files("*.png")
    assert len(pngs) == ITEM_IMAGE_COUNT + QUERY_IMAGE_COUNT
    for path in pngs:
        assert path.stat().st_size < 150_000, (path.name, path.stat().st_size)
    assert sum(path.stat().st_size for path in pngs) < 2_000_000


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------


def test_manifest_covers_every_asset_and_declares_the_contract_fields():
    manifest = _manifest()
    items = manifest["items"]
    queries = manifest["queries"]

    assert manifest["image_size"] == {"width": 640, "height": 480}
    assert manifest["counts"] == {
        "item": ITEM_IMAGE_COUNT,
        "query_match": 2,
        "query_mismatch": 2,
        "total": ITEM_IMAGE_COUNT + QUERY_IMAGE_COUNT,
    }
    assert len(items) == ITEM_IMAGE_COUNT
    assert len(queries) == QUERY_IMAGE_COUNT
    assert all(entry["kind"] == "item" for entry in items)
    assert {entry["kind"] for entry in queries} == {"query_match", "query_mismatch"}

    entries = items + queries
    filenames = {entry["filename"] for entry in entries}
    assert len(filenames) == len(entries)
    assert filenames == {path.name for path in _png_files("*.png")}

    for entry in entries:
        assert REQUIRED_MANIFEST_FIELDS <= set(entry), entry
        assert entry["kind"] in KINDS
        assert entry["category"] in CATEGORIES
        assert isinstance(entry["sticker_caption"], str) and entry[
            "sticker_caption"
        ].strip()
        assert (IMAGE_DIR / entry["filename"]).is_file(), entry["filename"]


def test_manifest_query_entries_pair_with_real_item_images():
    manifest = _manifest()
    item_ids = {entry["item_id"] for entry in manifest["items"]}
    item_filenames = {entry["filename"] for entry in manifest["items"]}

    for entry in manifest["queries"]:
        assert entry["related_item_id"] in item_ids, entry
        assert entry["related_filename"] in item_filenames, entry
        assert entry["relation"] == (
            "match" if entry["kind"] == "query_match" else "mismatch"
        )
        assert entry["query_id"] == entry["filename"].removesuffix(".png")


# ---------------------------------------------------------------------------
# demo_seed bindings
# ---------------------------------------------------------------------------


def test_demo_seed_binds_exactly_18_existing_found_item_images():
    items = _load_json("demo_seed.json")
    manifest = _manifest()
    bound = [item for item in items if item["image_path"] is not None]
    bound_ids = {item["id"] for item in bound}
    manifest_ids = {entry["item_id"] for entry in manifest["items"]}

    assert len(bound) == ITEM_IMAGE_COUNT
    assert bound_ids == manifest_ids
    assert len({item["image_path"] for item in bound}) == ITEM_IMAGE_COUNT
    assert all(item["post_type"] == "found" for item in bound)
    assert all(item["image_path"].startswith("data/demo_images/") for item in bound)
    assert all((PROJECT_ROOT / item["image_path"]).is_file() for item in bound)

    unbound = [
        item for item in items if item["image_path"] is None and item["id"] not in bound_ids
    ]
    assert len(unbound) == 60 - ITEM_IMAGE_COUNT


def test_demo_seed_bound_ids_are_demo_ids_with_unchanged_attributes():
    items = _load_json("demo_seed.json")
    manifest = _manifest()
    items_by_id = {item["id"]: item for item in items}
    demo_ids = {item["id"] for item in items}
    assert len(demo_ids) == 60

    for entry in manifest["items"]:
        assert entry["item_id"] in demo_ids, entry["item_id"]
        item = items_by_id[entry["item_id"]]
        attrs = item["structured_attrs"]
        assert item["post_type"] == "found"
        for field in ("category", "brand", "model", "color"):
            assert attrs[field] == entry[field], (entry["item_id"], field)
        assert (PROJECT_ROOT / item["image_path"]).is_file()


# ---------------------------------------------------------------------------
# judge_calibration.json
# ---------------------------------------------------------------------------


def test_judge_calibration_has_15_unique_valid_queries_and_full_score_range():
    calibration = _load_json("judge_calibration.json")
    eval_data = _load_json("eval_dataset.json")
    query_ids = {query["query_id"] for query in eval_data["queries"]}

    assert isinstance(calibration, list) and len(calibration) == 15

    seen_query_ids: set[str] = set()
    scores: list[int] = []
    for entry in calibration:
        assert set(entry) == {"query_id", "human_score", "notes"}, entry
        assert entry["query_id"] in query_ids, entry["query_id"]
        assert entry["query_id"] not in seen_query_ids, entry["query_id"]
        seen_query_ids.add(entry["query_id"])

        assert type(entry["human_score"]) is int
        assert 1 <= entry["human_score"] <= 5
        scores.append(entry["human_score"])

        assert isinstance(entry["notes"], str)
        assert entry["notes"].strip() and len(entry["notes"]) >= 10, entry

    assert set(scores) == {1, 2, 3, 4, 5}


# ---------------------------------------------------------------------------
# Generator determinism
# ---------------------------------------------------------------------------


def test_generator_runs_twice_produce_identical_bytes_and_stable_manifest(tmp_path):
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    first = generate_images(first_dir)
    second = generate_images(second_dir)

    assert first == second
    assert first == _manifest()
    assert (first_dir / MANIFEST_NAME).read_bytes() == (
        second_dir / MANIFEST_NAME
    ).read_bytes()

    filenames = [
        entry["filename"] for entry in first["items"] + first["queries"]
    ] + [MANIFEST_NAME]
    for filename in filenames:
        assert (first_dir / filename).read_bytes() == (
            second_dir / filename
        ).read_bytes(), filename

    # The committed output directory is the same target the CLI defaults to.
    assert DEFAULT_OUTPUT_DIR == IMAGE_DIR
