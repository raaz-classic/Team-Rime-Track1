"""PS Appendix A (required sampling and bootstrap protocol), implemented exactly.

No random-number library is used anywhere: every random choice is a SHA-256 hash.

Random selection (Appendix A, "Random selection"):
  hash the UTF-8 text  seed|selection|item_id  (literal "|", no spaces, no BOM, no newline),
  sort candidates by the hash read as an unsigned hexadecimal integer (ties: ID in
  ascending UTF-8 byte order), take the first m.  Part 4 has no selection step: every
  eligible clip is evaluated.  It is implemented here for completeness and testing.

Bootstrap (Appendix A, "Bootstrap"):
  sort eligible items by ID in ascending UTF-8 byte order (pooled IDs team_id/item_id;
  a ranking pair's ID is its two pooled clip IDs, sorted, joined with "~");
  for r = 1..1000 make n draws j = 0..n-1, each selecting zero-based position
  int(sha256("seed|bootstrap|measure|r|j"), 16) mod n;
  store x - b per replicate, sort the 1,000 differences, CI = values at zero-based
  positions 24 and 974, no interpolation.  Never drop or redraw a replicate.
"""
from __future__ import annotations

import hashlib

REPLICATES = 1000
CI_LOW, CI_HIGH = 24, 974  # zero-based positions in the sorted 1,000 differences


def seed_text(seed) -> str:
    """The published nonnegative integer in decimal without leading zeros."""
    s = int(str(seed).strip())
    if s < 0:
        raise ValueError("the seed must be a nonnegative integer")
    return str(s)


def sha_int(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest(), 16)


def utf8_key(item_id: str) -> bytes:
    return item_id.encode("utf-8")


def utf8_sorted(ids):
    return sorted(ids, key=utf8_key)


def pair_id(a: str, b: str) -> str:
    return "~".join(utf8_sorted([a, b]))


def select(seed, selection: str, candidates, m: int):
    """Appendix A random selection: the first m candidates by SHA-256(seed|selection|item_id)."""
    s = seed_text(seed)
    ranked = sorted(candidates, key=lambda c: (sha_int(f"{s}|{selection}|{c}"), utf8_key(c)))
    return ranked[:m]


def draws(seed, measure: str, r: int, n: int):
    """Zero-based item positions drawn in replicate r (1-based) of the bootstrap for one measure key."""
    s = seed_text(seed)
    return [sha_int(f"{s}|bootstrap|{measure}|{r}|{j}") % n for j in range(n)]


def ci95(diffs):
    """CI endpoints of the sorted x - b differences: zero-based positions 24 and 974 (R = 1,000)."""
    if len(diffs) != REPLICATES:
        raise ValueError(f"Appendix A needs exactly {REPLICATES} replicates, got {len(diffs)}")
    d = sorted(diffs)
    return [float(d[CI_LOW]), float(d[CI_HIGH])]
