"""Tests for the jieba-backed tokenizer (TDD: written before implementation)."""
from __future__ import annotations

from backend.app.services.tokenizer import (
    normalize_text,
    rrf_fuse,
    sanitize_fts_tokens,
    token_coverage,
    tokenize,
    tokens_str,
)


def test_tokenize_keeps_brand_whole_and_emits_location_and_floor():
    tokens = tokenize("我的AirPods Pro 掉在教学楼B栋-3楼")

    assert "airpods" in tokens, f"brand got split: {tokens}"
    assert "pro" in tokens, f"model word missing: {tokens}"
    assert "教学楼b栋" in tokens, f"location got split: {tokens}"
    assert "3楼" in tokens, f"floor got split: {tokens}"
    assert all(token == token.lower() for token in tokens), tokens


def test_tokenize_merges_builtin_aliases():
    tokens = tokenize("一教和图文信息中心丢的iPad，还有MacBook")

    assert "教学楼a栋" in tokens, tokens
    assert "图文信息中心" in tokens, tokens
    assert "ipad" in tokens, tokens
    assert "macbook" in tokens, tokens


def test_tokenize_strips_punctuation_and_emoji():
    tokens = tokenize("AirPods PRO！！！ 🎧😭")

    assert tokens == ["airpods", "pro"]


def test_tokenize_empty_or_noise_only_returns_empty_list():
    assert tokenize("") == []
    assert tokenize("   \n\t ") == []
    assert tokenize("！！！ 😭🎧 -_-") == []


def test_tokens_str_is_space_joined_tokenize():
    text = "我的AirPods Pro"

    assert tokens_str(text) == " ".join(tokenize(text))


def test_normalize_text_for_exact_verification():
    assert (
        normalize_text(" AirPods  Pro！！ 🎧 掉在 教学楼B栋-3楼 ")
        == "airpodspro掉在教学楼b栋3楼"
    )
    # NFKC folds full-width latin into ascii.
    assert normalize_text("ＡｉｒＰｏｄｓ") == "airpods"
    assert normalize_text("") == ""


def test_sanitize_fts_tokens_removes_query_operators_and_quotes():
    sanitized = sanitize_fts_tokens(
        ["airpods", "教学", "&", "a:b", "c>d", "e|f", "g!h", "(i)", "'j'", '"k"', "<l>"]
    )

    assert sanitized == "airpods 教学 ab cd ef gh i j k l"
    for dangerous in "&|!:()'\"<>":
        assert dangerous not in sanitized


def test_token_coverage_is_fraction_of_clue_tokens_present():
    answer = ["airpods", "pro", "白色"]
    clue = ["airpods", "pro", "白色", "划痕"]

    assert token_coverage(answer, clue) == 0.75
    assert token_coverage(["airpods"], ["划痕"]) == 0.0
    assert token_coverage(["airpods"], []) == 0.0


def test_rrf_fuse_sums_reciprocal_rank_and_sorts_descending():
    fused = rrf_fuse([["a", "b"], ["b", "c"]])

    top_id, top_score = fused[0]
    scores = dict(fused)

    assert top_id == "b"
    assert top_score > scores["a"], fused
    # a appears at rank 1 of the first list, c at rank 2 of the second list.
    assert scores["a"] > scores["c"], fused


def test_rrf_fuse_respects_top_n_and_empty_input():
    fused = rrf_fuse([["a", "b", "c"]], top_n=2)

    assert [item for item, _ in fused] == ["a", "b"]
    assert rrf_fuse([]) == []
