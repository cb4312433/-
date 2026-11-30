"""jieba-backed tokenizer for hybrid retrieval (vector + FTS).

Pitfalls this module owns (design §5.2):
- English brands must stay whole (``AirPods`` must not become ``air``/``pods``).
- Everything English is lower-cased before both storage and querying.
- Punctuation and emoji never reach ``to_tsvector`` / ``plainto_tsquery``.
- ``search_tokens`` is a space-joined string; FTS never sees ``& | ! :`` etc.

Alias data format (``data/campus.json`` ``aliases`` block) is intentionally
tolerant because Task 4 fills it in later.  Both shapes are accepted::

    {"brands": {"airpods": ["airpods", "果子耳机"]}}   # canonical -> variants
    {"brands": {"果子耳机": "airpods"}}                # variant  -> canonical
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

import jieba

_DATA_PATH = Path(__file__).resolve().parents[3] / "data" / "campus.json"

# Minimum built-in aliases required by the plan.  Task 4 will extend these from
# data/campus.json; keeping a seed here means tokenizer tests never depend on
# data files that do not exist yet.
BUILTIN_ALIASES: dict[str, dict[str, list[str]]] = {
    "brands": {
        "airpods": ["airpods", "苹果耳机", "果子耳机"],
        "ipad": ["ipad", "苹果平板"],
        "macbook": ["macbook"],
        "iphone": ["iphone", "苹果手机"],
    },
    "locations": {
        "教学楼a栋": ["教学楼a栋", "教学楼a", "a栋", "a教", "一教"],
        "教学楼b栋": ["教学楼b栋", "教学楼b", "b栋", "b教", "二教"],
        "教学楼c栋": ["教学楼c栋", "教学楼c", "c栋", "c教", "三教"],
        "图文信息中心": ["图文信息中心", "图书馆", "图文"],
        "双创大厦": ["双创大厦", "双创"],
    },
}

# Characters that break ``to_tsquery`` syntax; filtered by sanitize_fts_tokens.
_FTS_UNSAFE = re.compile(r"[&|!:()'\"<>]")
_NUMERAL = re.compile(r"^[0-9一二三四五六七八九十百零〇]+$")
_FLOOR_UNITS = {"楼", "层"}


def _alias_key(value: str) -> str:
    """Normalize an alias surface form / canonical name to a token-safe key."""
    text = unicodedata.normalize("NFKC", str(value)).lower()
    return "".join(ch for ch in text if ch.isalnum())


def _ingest_alias_block(target: dict[str, str], block: object) -> None:
    if not isinstance(block, dict):
        return

    for key, value in block.items():
        if not isinstance(key, str):
            continue
        key_norm = _alias_key(key)
        if not key_norm:
            continue

        if isinstance(value, str):
            # Task 4 convention: alias key -> canonical value.
            canon = _alias_key(value) or key_norm
            target[key_norm] = canon
            target.setdefault(canon, canon)
        elif isinstance(value, (list, tuple, set)):
            # Canonical key -> list of alias surface forms.
            target[key_norm] = key_norm
            for variant in value:
                if isinstance(variant, str):
                    surface = _alias_key(variant)
                    if surface:
                        target[surface] = key_norm
        elif isinstance(value, dict):
            # {"canonical": "...", "aliases": [...]} for future-proofing.
            canon = _alias_key(value.get("canonical") or value.get("name") or key)
            if not canon:
                continue
            target[canon] = canon
            variants = value.get("aliases") or value.get("variants") or []
            if isinstance(variants, (list, tuple, set)):
                for variant in variants:
                    if isinstance(variant, str):
                        surface = _alias_key(variant)
                        if surface:
                            target[surface] = canon


def load_aliases(path: str | Path | None = None) -> dict[str, str]:
    """Build normalized ``surface -> canonical`` alias map from built-ins + data.

    Missing file / missing ``aliases`` key is explicitly tolerated (the M0 data
    file has no ``aliases`` yet).
    """
    alias_path = Path(path) if path is not None else _DATA_PATH
    aliases: dict[str, str] = {}

    for block in BUILTIN_ALIASES.values():
        _ingest_alias_block(aliases, block)

    try:
        data = json.loads(alias_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        data = {}

    data_aliases = data.get("aliases") if isinstance(data, dict) else None
    if isinstance(data_aliases, dict):
        for key in ("brands", "locations", "categories"):
            _ingest_alias_block(aliases, data_aliases.get(key))

    return aliases


ALIAS_MAP = load_aliases()


def _register_jieba_words(alias_map: dict[str, str]) -> None:
    """Teach jieba every alias/canonical word so brands/locations stay whole."""
    words: set[str] = set()
    for surface, canonical in alias_map.items():
        words.add(surface)
        words.add(canonical)
    for word in sorted(words):
        if len(word) >= 2:
            jieba.add_word(word, freq=20000)


_register_jieba_words(ALIAS_MAP)


def _clean_for_segmentation(text: str) -> str:
    """NFKC + lower-case, keep only letters/numbers/marks, others become spaces."""
    normalized = unicodedata.normalize("NFKC", str(text)).lower()
    pieces: list[str] = []
    for ch in normalized:
        category = unicodedata.category(ch)
        if ch.isalnum() or category.startswith("M"):
            pieces.append(ch)
        else:
            pieces.append(" ")
    return "".join(pieces)


def normalize_text(text: str) -> str:
    """Normalize for exact verification: lower-case, punctuation/space removed."""
    if not text:
        return ""
    return "".join(
        ch for ch in _clean_for_segmentation(text) if not ch.isspace()
    )


def _merge_floor_tokens(tokens: list[str]) -> list[str]:
    """Merge ``3`` + ``楼`` into ``3楼`` (jieba splits floors otherwise)."""
    merged: list[str] = []
    for token in tokens:
        if merged and _NUMERAL.match(merged[-1]) and token in _FLOOR_UNITS:
            merged[-1] = f"{merged[-1]}{token}"
        else:
            merged.append(token)
    return merged


def tokenize(text: str) -> list[str]:
    """Return normalized tokens (lower-case, alias-canonical, punctuation-free)."""
    if not text:
        return []

    cleaned = _clean_for_segmentation(text)
    if not any(ch.isalnum() for ch in cleaned):
        return []

    tokens: list[str] = []
    for raw_token in jieba.lcut(cleaned):
        token = raw_token.strip().lower()
        if not token or not any(ch.isalnum() for ch in token):
            continue
        tokens.append(ALIAS_MAP.get(token, token))

    return _merge_floor_tokens(tokens)


def tokens_str(text: str) -> str:
    """Space-joined tokens written to ``items.search_tokens``."""
    return " ".join(tokenize(text))


def sanitize_fts_tokens(tokens: list[str]) -> str:
    """Strip TSQuery operators/quotes and return a safe space-joined string."""
    safe: list[str] = []
    for token in tokens:
        cleaned = _FTS_UNSAFE.sub("", str(token)).strip()
        if cleaned:
            safe.append(cleaned)
    return " ".join(safe)


def token_coverage(answer_tokens: list[str], clue_tokens: list[str]) -> float:
    """Fraction of distinct clue tokens present in the answer (design §5.3)."""
    clue = {token.lower() for token in clue_tokens if token}
    if not clue:
        return 0.0
    answer = {token.lower() for token in answer_tokens if token}
    return len(clue & answer) / len(clue)


def rrf_fuse(
    ranked_lists: list[list[str]],
    *,
    k: int = 60,
    top_n: int = 15,
) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion: ``sum(1 / (k + rank))`` with 1-based ranks."""
    scores: dict[str, float] = {}
    first_seen: dict[str, int] = {}

    position = 0
    for ranked in ranked_lists or []:
        seen: set[str] = set()
        for rank, doc_id in enumerate(ranked, start=1):
            if doc_id in seen:
                continue
            seen.add(doc_id)
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
            first_seen.setdefault(doc_id, position)
            position += 1

    ordered = sorted(scores.items(), key=lambda item: (-item[1], first_seen[item[0]]))
    return ordered[:top_n]
