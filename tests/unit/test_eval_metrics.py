"""Unit tests for the Task 10 eval metrics (TDD: written before implementation)."""
from __future__ import annotations

import pytest

from eval.metrics import (
    bootstrap_ci,
    false_positive_rate,
    hit_at_k,
    mrr,
    recall_at_k,
    spearman,
)


# ---------------------------------------------------------------------------
# Ranking metrics
# ---------------------------------------------------------------------------


def test_hit_at_k_known_ranking():
    # Only the top-k window counts; a hit below k is not a Hit@k.
    assert hit_at_k(["a"], ["a", "b", "c"], 1) == 1.0
    assert hit_at_k(["a"], ["x", "a", "c"], 1) == 0.0
    assert hit_at_k(["a"], ["x", "a", "c"], 2) == 1.0
    assert hit_at_k(["a"], ["x", "y", "c"], 5) == 0.0
    # k <= 0 cannot contain a hit.
    assert hit_at_k(["a"], ["a"], 0) == 0.0


def test_recall_at_k_known_ranking():
    expected = ["a", "b", "c", "d"]
    ranked = ["x", "a", "y", "b", "z"]

    assert recall_at_k(expected, ranked, 5) == pytest.approx(0.5)  # a + b / 4
    assert recall_at_k(expected, ranked, 2) == pytest.approx(0.25)  # a only / 4
    assert recall_at_k(expected, ranked, 1) == 0.0
    assert recall_at_k(["a", "a"], ["a"], 5) == 1.0  # deduplicated denominator


def test_mrr_known_ranking():
    assert mrr(["a", "b"], ["x", "a", "y", "b"]) == pytest.approx(0.5)
    assert mrr(["b"], ["a", "b"]) == pytest.approx(0.5)
    assert mrr(["a"], ["a", "b"]) == 1.0
    assert mrr(["a"], ["x", "y"]) == 0.0


def test_empty_expected_set_scores_zero():
    assert hit_at_k([], ["a", "b"], 1) == 0.0
    assert recall_at_k([], ["a", "b"], 5) == 0.0
    assert mrr([], ["a", "b"]) == 0.0


# ---------------------------------------------------------------------------
# FPR
# ---------------------------------------------------------------------------


def test_false_positive_rate():
    assert false_positive_rate(3, 8) == pytest.approx(0.375)
    assert false_positive_rate(0, 7) == 0.0
    assert false_positive_rate(7, 7) == 1.0
    assert false_positive_rate(0, 0) == 0.0


# ---------------------------------------------------------------------------
# Bootstrap CI
# ---------------------------------------------------------------------------


def test_bootstrap_ci_constant_series_is_flat():
    assert bootstrap_ci([0.5, 0.5, 0.5, 0.5]) == (0.5, 0.5)
    assert bootstrap_ci([1.0] * 10) == (1.0, 1.0)
    assert bootstrap_ci([]) == (0.0, 0.0)


def test_bootstrap_ci_binary_series_is_inside_unit_interval():
    values = [0.0, 1.0, 1.0, 1.0, 0.0]
    low, high = bootstrap_ci(values, n=1000, seed=0)

    assert 0.0 <= low <= high <= 1.0
    # Percentile bootstrap of means brackets the observed mean.
    assert low <= sum(values) / len(values) <= high
    # Seeds are deterministic.
    assert bootstrap_ci(values, n=200, seed=7) == bootstrap_ci(values, n=200, seed=7)


# ---------------------------------------------------------------------------
# Spearman (pure Python, no scipy)
# ---------------------------------------------------------------------------


def test_spearman_perfect_positive_correlation_is_one():
    pairs = [(1.0, 1.0), (2.0, 2.0), (3.0, 3.0), (4.0, 4.0), (5.0, 5.0)]
    assert spearman(pairs) == pytest.approx(1.0)


def test_spearman_perfect_inverse_ranking_is_minus_one():
    pairs = [(1.0, 5.0), (2.0, 4.0), (3.0, 3.0), (4.0, 2.0), (5.0, 1.0)]
    assert spearman(pairs) == pytest.approx(-1.0)


def test_spearman_zero_for_constant_series_and_too_few_pairs():
    assert spearman([(1.0, 3.0), (2.0, 3.0), (3.0, 3.0)]) == 0.0
    assert spearman([(1.0, 3.0)]) == 0.0
    assert spearman([]) == 0.0
