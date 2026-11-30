"""Retrieval metrics for the four-group ablation (design §9.1/§9.2).

Everything here is dependency-free and deterministic so the eval harness can
run with ``python eval/run_eval.py`` in a keyless, network-free environment:

- ``hit_at_k`` / ``recall_at_k`` / ``mrr`` operate on an ``expected`` id list and
  a ``ranked`` id list.  An empty expected set is not an answerable query, so
  all three return ``0.0`` instead of dividing by zero.
- ``false_positive_rate`` scores the ``no_match`` queries from flags supplied by
  the harness after its documented decision threshold (vector similarity for
  A/B, rerank score for C/D); "flagged" no longer means "any row returned".
- ``bootstrap_ci`` is a percentile bootstrap using only :mod:`random` (no numpy)
  with the 2.5 / 97.5 percentiles.
- ``spearman`` computes rank correlation by hand (average ranks for ties); no
  scipy.  A constant series has undefined correlation and returns ``0.0``.
"""
from __future__ import annotations

import math
import random
from collections.abc import Sequence

__all__ = [
    "bootstrap_ci",
    "false_positive_rate",
    "hit_at_k",
    "mrr",
    "percentile",
    "recall_at_k",
    "spearman",
]


def hit_at_k(expected: Sequence[str], ranked: Sequence[str], k: int) -> float:
    """1.0 when any expected id appears in ``ranked[:k]``, else 0.0."""
    if k <= 0 or not expected or not ranked:
        return 0.0
    expected_set = set(expected)
    return 1.0 if any(item in expected_set for item in ranked[:k]) else 0.0


def recall_at_k(expected: Sequence[str], ranked: Sequence[str], k: int) -> float:
    """Fraction of distinct expected ids present in ``ranked[:k]`` (0..1)."""
    unique = set(expected)
    if k <= 0 or not unique:
        return 0.0
    found = unique.intersection(ranked[:k])
    return len(found) / len(unique)


def mrr(expected: Sequence[str], ranked: Sequence[str]) -> float:
    """Reciprocal rank of the first expected id (0.0 when absent/empty)."""
    expected_set = set(expected)
    if not expected_set:
        return 0.0
    for rank, item in enumerate(ranked, start=1):
        if item in expected_set:
            return 1.0 / rank
    return 0.0


def false_positive_rate(negative_flagged: int, negative_total: int) -> float:
    """Fraction of ``no_match`` queries for which any result was returned."""
    total = int(negative_total)
    if total <= 0:
        return 0.0
    flagged = int(negative_flagged)
    return max(0.0, min(1.0, flagged / total))


def percentile(values: Sequence[float], p: float) -> float:
    """Linear-interpolated percentile (numpy's default method) in pure Python."""
    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * float(p) / 100.0
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return ordered[lower]
    fraction = rank - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def bootstrap_ci(
    values: Sequence[float],
    n: int = 1000,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap CI (2.5% / 97.5%) for the mean of ``values``."""
    samples = [float(value) for value in values]
    if not samples:
        return (0.0, 0.0)

    rng = random.Random(seed)
    count = len(samples)
    means: list[float] = []
    for _ in range(int(n)):
        total = 0.0
        for _ in range(count):
            total += samples[rng.randrange(count)]
        means.append(total / count)

    low = percentile(means, 2.5)
    high = percentile(means, 97.5)
    return (round(low, 6), round(high, 6))


def _average_ranks(values: Sequence[float]) -> list[float]:
    """1-based ranks with tied values sharing their average rank."""
    count = len(values)
    order = sorted(range(count), key=lambda index: values[index])
    ranks = [0.0] * count
    start = 0
    while start < count:
        end = start + 1
        while end < count and values[order[end]] == values[order[start]]:
            end += 1
        # Positions start+1 .. end (1-based) share one average rank.
        average = (start + 1 + end) / 2.0
        for offset in range(start, end):
            ranks[order[offset]] = average
        start = end
    return ranks


def spearman(pairs: Sequence[tuple[float, float]]) -> float:
    """Spearman rank correlation of ``(x, y)`` pairs, pure Python."""
    if len(pairs) < 2:
        return 0.0
    xs = [float(pair[0]) for pair in pairs]
    ys = [float(pair[1]) for pair in pairs]
    rx = _average_ranks(xs)
    ry = _average_ranks(ys)

    count = len(pairs)
    mean_x = sum(rx) / count
    mean_y = sum(ry) / count
    numerator = sum((x - mean_x) * (y - mean_y) for x, y in zip(rx, ry))
    variance_x = sum((x - mean_x) ** 2 for x in rx)
    variance_y = sum((y - mean_y) ** 2 for y in ry)
    if variance_x == 0.0 or variance_y == 0.0:
        return 0.0
    return numerator / math.sqrt(variance_x * variance_y)
