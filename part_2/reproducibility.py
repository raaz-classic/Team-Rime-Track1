"""Rime Track 1 Appendix A deterministic selection and Part 2 bootstrap.

This module deliberately uses SHA-256 rather than a PRNG.  It does not choose
generation candidates or rerank speech; it implements organizer-defined item
sampling and confidence intervals after scores and eligible IDs are frozen.
"""
from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Iterable, Mapping, Sequence

PART2_LANGUAGES = ("hi", "ta", "en")
PART2_MEASURES = {
    "speaker_similarity": "part2_speaker_similarity",
    "intelligibility": "part2_intelligibility",
    "naturalness": "part2_naturalness",
    "pronunciation": "part2_pronunciation",
}
BOOTSTRAP_REPLICATES = 1000
CI_LOW_INDEX = 24
CI_HIGH_INDEX = 974


def _seed_text(seed: int | str) -> str:
    s = str(seed)
    if not s.isascii() or not s.isdecimal() or str(int(s)) != s:
        raise ValueError("seed must be a nonnegative decimal integer without leading zeros")
    return s


def _sha_int(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest(), "big", signed=False)


def _id_bytes(item_id: str) -> bytes:
    if not isinstance(item_id, str) or not item_id:
        raise ValueError("item_id must be a nonempty string")
    if not re.fullmatch(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+", item_id, flags=re.ASCII):
        raise ValueError("pooled Appendix A IDs must be ASCII team_id/item_id using letters, digits, '.', '_' or '-'")
    return item_id.encode("ascii")


def selection_order(item_ids: Iterable[str], seed: int | str, selection: str) -> list[str]:
    """Sort IDs by uint256(SHA256(seed|selection|item_id)), then UTF-8 ID bytes."""
    s = _seed_text(seed)
    if not selection or "|" in selection:
        raise ValueError("selection must be nonempty and cannot contain the literal separator")
    ids = list(item_ids)
    if len(set(ids)) != len(ids):
        raise ValueError("item IDs must be unique in a submitted collection")
    for item_id in ids:
        _id_bytes(item_id)
    return sorted(ids, key=lambda item_id: (_sha_int(f"{s}|{selection}|{item_id}"), _id_bytes(item_id)))


def select_part2_items(candidates: Iterable[Mapping], seed: int | str, language: str,
                       *, exclude_team_id: str, limit: int = 25) -> list[str]:
    """Select up to 25 pooled Part 2 IDs for one language, excluding the user's team.

    Each candidate must contain ``item_id`` (formatted ``team_id/local_id``)
    and ``language``. The caller supplies the official owner team ID and the
    already released pooled candidate manifest.
    """
    if language not in PART2_LANGUAGES:
        raise ValueError(f"Part 2 language must be one of {PART2_LANGUAGES}")
    if limit < 0:
        raise ValueError("limit cannot be negative")
    ids = []
    for row in candidates:
        if row.get("language") != language:
            continue
        item_id = str(row.get("item_id", ""))
        if "/" not in item_id:
            raise ValueError(f"pooled item ID must be team_id/item_id: {item_id!r}")
        team_id, local_id = item_id.split("/", 1)
        if not team_id or not local_id:
            raise ValueError(f"invalid pooled item ID: {item_id!r}")
        if team_id != exclude_team_id:
            ids.append(item_id)
    return selection_order(ids, seed, f"part2_items_{language}")[:limit]


def bootstrap_positions(seed: int | str, measure_key: str, replicate: int,
                        draw_count: int, item_count: int) -> list[int]:
    """Return one replicate's Appendix A zero-based item positions."""
    s = _seed_text(seed)
    if not measure_key or "|" in measure_key:
        raise ValueError("measure key must be nonempty and cannot contain '|' ")
    if not 1 <= replicate <= BOOTSTRAP_REPLICATES or draw_count < 1 or item_count < 1:
        raise ValueError("replicate is 1-based; draw_count and item_count must be positive")
    return [
        _sha_int(f"{s}|bootstrap|{measure_key}|{replicate}|{j}") % item_count
        for j in range(draw_count)
    ]


def _mean(values: Sequence[float]) -> float:
    return math.fsum(values) / len(values)


def part2_paired_bootstrap(rows: Iterable[Mapping], seed: int | str, measure: str,
                           *, replicates: int = BOOTSTRAP_REPLICATES) -> dict:
    """Appendix A paired Part 2 system-minus-baseline percentile interval.

    Rows have ``item_id``, ``language``, ``system_value``, and
    ``baseline_value``. Each language is resampled independently with its exact
    Appendix A key; the three language differences are averaged equally in
    every replicate. Returns sorted-difference endpoints at indices 24 and 974.
    """
    if measure not in PART2_MEASURES:
        raise ValueError(f"unsupported Part 2 measure: {measure}")
    if replicates != BOOTSTRAP_REPLICATES:
        raise ValueError("Appendix A requires exactly 1,000 bootstrap replicates")
    s = _seed_text(seed)
    by_lang: dict[str, dict[str, tuple[float, float]]] = {lang: {} for lang in PART2_LANGUAGES}
    for row in rows:
        lang = str(row["language"])
        if lang not in by_lang:
            continue
        item_id = str(row["item_id"])
        _id_bytes(item_id)
        if item_id in by_lang[lang]:
            raise ValueError(f"duplicate item ID for {lang}: {item_id}")
        x, b = float(row["system_value"]), float(row["baseline_value"])
        if not (math.isfinite(x) and math.isfinite(b)):
            raise ValueError(f"non-finite score for {lang}/{item_id}")
        by_lang[lang][item_id] = (x, b)
    if any(not by_lang[lang] for lang in PART2_LANGUAGES):
        raise ValueError("Part 2 bootstrap requires eligible items in hi, ta, and en")

    point_per_language = {}
    for lang, items in by_lang.items():
        ids = sorted(items, key=_id_bytes)
        point_per_language[lang] = math.fsum(items[i][0] - items[i][1] for i in ids) / len(ids)
    point = _mean(list(point_per_language.values()))

    differences = []
    draw_counts = {lang: len(items) for lang, items in by_lang.items()}
    for r in range(1, BOOTSTRAP_REPLICATES + 1):
        language_diffs = []
        for lang in PART2_LANGUAGES:
            items = by_lang[lang]
            ids = sorted(items, key=_id_bytes)
            n = len(ids)
            key = f"{PART2_MEASURES[measure]}/{lang}"
            xs, bs = [], []
            for pos in bootstrap_positions(s, key, r, n, n):
                x, b = items[ids[pos]]
                xs.append(x)
                bs.append(b)
            language_diffs.append(_mean(xs) - _mean(bs))
        differences.append(_mean(language_diffs))
    differences.sort()
    return {
        "seed": int(s),
        "measure": measure,
        "bootstrap_key_prefix": PART2_MEASURES[measure],
        "replicates": BOOTSTRAP_REPLICATES,
        "eligible_items_per_language": draw_counts,
        "language_differences": point_per_language,
        "point_difference_equal_language_mean": point,
        "ci_95": [differences[CI_LOW_INDEX], differences[CI_HIGH_INDEX]],
        "ci_endpoint_zero_based_indices": [CI_LOW_INDEX, CI_HIGH_INDEX],
        "bootstrap_differences_sorted": differences,
    }
