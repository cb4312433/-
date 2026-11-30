"""Unit tests for the M1 data assets (TDD: written before the assets exist).

Covers the exact, non-negotiable dataset contracts:

* ``data/campus.json`` keeps its 144 regions / 8 categories and gains aliases.
* ``data/demo_seed.json`` holds exactly 60 demo items (30 lost + 30 found).
* ``data/eval_dataset.json`` holds exactly 280 items and 70 stratified queries.
* demo and eval text never overlap after ``normalize_text`` (no leakage).
* ``data/judge_alignment.json`` references 15 real eval queries.
"""
from __future__ import annotations

import json
import uuid
from collections import Counter
from pathlib import Path

from backend.app.services.tokenizer import load_aliases, normalize_text, tokenize
from scripts.synth_eval_data import build_demo_seed, build_eval_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"

QUERY_TYPES = {"exact", "synonym", "missing", "no_match"}
EXPECTED_TYPE_COUNTS = {"exact": 21, "synonym": 28, "missing": 14, "no_match": 7}


def _load_json(name: str):
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# campus.json dictionary / aliases
# ---------------------------------------------------------------------------


def test_campus_json_preserves_regions_and_categories():
    campus = _load_json("campus.json")

    assert len(campus["regions"]) == 144
    assert campus["categories"] == [
        "电子数码",
        "数码配件",
        "证件卡片",
        "学习用品",
        "服饰箱包",
        "生活用品",
        "运动器材",
        "其他",
    ]
    region_names = {region["name"] for region in campus["regions"]}
    for required in (
        "图文信息中心",
        "教学楼A栋",
        "教学楼B栋",
        "教学楼C栋",
        "双创大厦",
    ):
        assert required in region_names, required


def test_campus_json_declares_required_aliases_and_stopwords():
    campus = _load_json("campus.json")
    aliases = campus["aliases"]

    assert set(aliases) == {"locations", "brands", "categories"}
    for block in aliases.values():
        assert isinstance(block, dict) and block
        for variant, canonical in block.items():
            assert isinstance(variant, str) and variant
            assert isinstance(canonical, str) and canonical

    assert aliases["locations"]["一教"] == "教学楼A栋"
    assert aliases["locations"]["二教"] == "教学楼B栋"
    assert aliases["locations"]["三教"] == "教学楼C栋"
    assert aliases["locations"]["图书馆"] == "图文信息中心"
    assert aliases["locations"]["双创"] == "双创大厦"

    assert aliases["brands"]["果子耳机"] == "AirPods"
    assert aliases["brands"]["苹果耳机"] == "AirPods"
    assert aliases["brands"]["苹果平板"] == "iPad"
    assert aliases["brands"]["小电驴"] == "电动车"
    assert aliases["brands"]["索尼耳机"] == "索尼"

    assert aliases["categories"]["耳机"] == "电子数码"
    assert aliases["categories"]["雨伞"] == "生活用品"

    stopwords = campus["stopwords"]
    assert isinstance(stopwords, list) and len(stopwords) >= 10
    assert all(isinstance(word, str) and word for word in stopwords)


def test_load_aliases_normalizes_variants_to_canonical_forms():
    aliases = load_aliases()

    assert aliases["一教"] == "教学楼a栋"
    assert aliases["二教"] == "教学楼b栋"
    assert aliases["三教"] == "教学楼c栋"
    assert aliases["图书馆"] == "图文信息中心"
    assert aliases["双创"] == "双创大厦"
    assert aliases["果子耳机"] == "airpods"
    assert aliases["苹果耳机"] == "airpods"
    assert aliases["苹果平板"] == "ipad"
    assert aliases["小电驴"] == "电动车"
    assert aliases["索尼耳机"] == "索尼"
    assert aliases["耳机"] == "电子数码"
    assert aliases["雨伞"] == "生活用品"


def test_tokenize_applies_campus_aliases():
    tokens = tokenize("一教 捡到 果子耳机")
    assert "教学楼a栋" in tokens, tokens
    assert "airpods" in tokens, tokens

    tokens = tokenize("小电驴 停在 图书馆")
    assert "电动车" in tokens, tokens
    assert "图文信息中心" in tokens, tokens


# ---------------------------------------------------------------------------
# demo_seed.json
# ---------------------------------------------------------------------------


def test_demo_seed_has_exactly_60_items_split_evenly():
    items = _load_json("demo_seed.json")

    assert isinstance(items, list) and len(items) == 60
    post_types = Counter(item["post_type"] for item in items)
    assert post_types == {"found": 30, "lost": 30}, post_types


def test_demo_seed_items_are_well_formed_uuid5_entities():
    items = _load_json("demo_seed.json")
    ids: set[str] = set()
    raw_texts: set[str] = set()

    for item in items:
        parsed = uuid.UUID(item["id"])
        assert parsed.version == 5, item["id"]
        assert str(parsed) == item["id"]
        ids.add(item["id"])

        assert item["owner_demo_id"] in {"student_a", "student_b", "student_c"}
        assert item["post_type"] in {"lost", "found"}
        assert isinstance(item["raw_text"], str) and item["raw_text"].strip()
        raw_texts.add(item["raw_text"])

        assert isinstance(item["contact_info"], str) and item["contact_info"].strip()
        assert "campus_demo" in item["contact_info"], item["contact_info"]
        assert item["image_path"] is None
        assert isinstance(item["structured_attrs"], dict) and item["structured_attrs"]

        if item["secret_clue"] is not None:
            assert isinstance(item["secret_clue"], str)
            assert item["secret_clue"].strip()

    assert len(ids) == 60
    assert len(raw_texts) == 60


def test_demo_seed_clue_distribution_matches_demo_story():
    items = _load_json("demo_seed.json")
    found = [item for item in items if item["post_type"] == "found"]
    lost = [item for item in items if item["post_type"] == "lost"]

    with_clue = [
        item for item in found if (item["secret_clue"] or "").strip()
    ]
    without_clue = [
        item for item in found if not (item["secret_clue"] or "").strip()
    ]

    assert len(with_clue) >= 20
    assert len(without_clue) >= 5
    assert all(item["secret_clue"] is None for item in lost)


def test_demo_seed_builder_reproduces_the_committed_file():
    items = _load_json("demo_seed.json")

    assert build_demo_seed() == items
    assert build_demo_seed() == build_demo_seed()


# ---------------------------------------------------------------------------
# eval_dataset.json
# ---------------------------------------------------------------------------


def test_eval_dataset_has_exactly_280_items_and_70_queries():
    eval_data = _load_json("eval_dataset.json")

    assert set(eval_data) >= {"meta", "items", "queries"}
    assert len(eval_data["items"]) == 280
    assert len(eval_data["queries"]) == 70


def test_eval_query_type_counts_are_exactly_stratified():
    eval_data = _load_json("eval_dataset.json")
    counts = Counter(query["query_type"] for query in eval_data["queries"])

    assert counts == EXPECTED_TYPE_COUNTS, counts
    assert sum(counts.values()) == 70


def test_eval_dataset_marks_at_least_14_handwritten_queries():
    eval_data = _load_json("eval_dataset.json")
    queries = eval_data["queries"]

    handwritten = [query for query in queries if query["handwritten"] is True]
    assert len(handwritten) >= 14
    assert len(handwritten) / len(queries) >= 0.20
    assert all(isinstance(query["handwritten"], bool) for query in queries)


def test_eval_items_are_well_formed_uuid5_entities():
    eval_data = _load_json("eval_dataset.json")
    items = eval_data["items"]
    ids: set[str] = set()
    normalized_texts: set[str] = set()

    for item in items:
        parsed = uuid.UUID(item["id"])
        assert parsed.version == 5, item["id"]
        assert str(parsed) == item["id"]
        ids.add(item["id"])

        assert item["post_type"] in {"lost", "found"}
        assert isinstance(item["raw_text"], str) and item["raw_text"].strip()
        assert isinstance(item["structured_attrs"], dict) and item["structured_attrs"]
        assert item["image_path"] is None or isinstance(item["image_path"], str)
        normalized_texts.add(normalize_text(item["raw_text"]))

    assert len(ids) == 280
    assert len(normalized_texts) == 280


def test_eval_queries_are_unique_and_expected_ids_exist():
    eval_data = _load_json("eval_dataset.json")
    items = eval_data["items"]
    queries = eval_data["queries"]
    item_ids = {item["id"] for item in items}

    query_ids = set()
    query_texts = set()
    for query in queries:
        assert set(query) >= {
            "query_id",
            "query",
            "query_type",
            "expected_item_ids",
            "handwritten",
        }
        assert query["query_id"] not in query_ids, query["query_id"]
        query_ids.add(query["query_id"])

        assert query["query_type"] in QUERY_TYPES
        assert isinstance(query["query"], str) and query["query"].strip()
        normalized = normalize_text(query["query"])
        assert normalized not in query_texts, query["query"]
        query_texts.add(normalized)

        expected = query["expected_item_ids"]
        assert isinstance(expected, list)
        if query["query_type"] == "no_match":
            assert expected == []
        else:
            assert expected, query["query_id"]
        for item_id in expected:
            assert item_id in item_ids, (query["query_id"], item_id)

    assert len(query_ids) == 70
    assert len(query_texts) == 70


def test_eval_meta_declares_counts_and_disclaimer():
    eval_data = _load_json("eval_dataset.json")
    meta = eval_data["meta"]

    assert meta["counts"]["items"] == 280
    assert meta["counts"]["queries"] == 70
    assert meta["counts"]["query_types"] == EXPECTED_TYPE_COUNTS
    assert meta["counts"]["handwritten"] >= 14
    assert (
        meta["disclaimer"]
        == "合成+手写混合，仅组间对比，不代表线上真实召回率"
    )


def test_demo_and_eval_texts_are_disjoint_after_normalization():
    demo_items = _load_json("demo_seed.json")
    eval_data = _load_json("eval_dataset.json")

    demo_texts = {normalize_text(item["raw_text"]) for item in demo_items}
    eval_texts = {normalize_text(item["raw_text"]) for item in eval_data["items"]}
    eval_texts |= {normalize_text(query["query"]) for query in eval_data["queries"]}

    assert "" not in demo_texts
    assert "" not in eval_texts
    assert not demo_texts & eval_texts, sorted(demo_texts & eval_texts)[:5]


def test_eval_builder_reproduces_the_committed_file_deterministically():
    eval_data = _load_json("eval_dataset.json")

    assert build_eval_dataset(seed=42) == eval_data
    assert build_eval_dataset(seed=42) == build_eval_dataset(seed=42)


# ---------------------------------------------------------------------------
# judge_alignment.json
# ---------------------------------------------------------------------------


def test_judge_alignment_has_15_valid_varied_entries():
    eval_data = _load_json("eval_dataset.json")
    alignment = _load_json("judge_alignment.json")
    query_ids = {query["query_id"] for query in eval_data["queries"]}

    assert isinstance(alignment, list) and len(alignment) == 15

    scores: list[int] = []
    for entry in alignment:
        assert set(entry) == {"query_id", "human_score"}
        assert entry["query_id"] in query_ids, entry["query_id"]
        assert type(entry["human_score"]) is int
        assert 1 <= entry["human_score"] <= 5
        scores.append(entry["human_score"])

    assert len(set(scores)) >= 3
