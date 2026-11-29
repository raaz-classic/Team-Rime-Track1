"""Transcript-level quality measurements."""

from __future__ import annotations

from collections import Counter


def transcript_quality(text):
    """Return word count and repetition ratio (share of the most frequent word)."""
    text = str(text).strip()

    words = text.split()

    if len(words) == 0:
        return {
            "word_count": 0,
            "repetition_ratio": 0,
            "empty": True,
        }

    counts = Counter(words)

    repetition_ratio = (
        max(counts.values()) / len(words)
    )

    return {
        "word_count": len(words),
        "repetition_ratio": repetition_ratio,
        "empty": False,
    }
