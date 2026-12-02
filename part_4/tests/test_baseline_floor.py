#!/usr/bin/env python
"""Verify explicit no-speech floors are the minima of the baseline metric scales."""
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from part4.fusion import load_config, score  # noqa: E402


def main():
    cfg = load_config(os.path.join(ROOT, "configs", "baseline.json"))
    feats = pd.DataFrame([{"lang": "hi", "is_mp": False}], index=["silent_clip"])
    out, _, _ = score(feats, cfg, no_speech=["silent_clip"])
    values = dict(zip(out["criterion"], out["score"]))
    assert values == {"naturalness": 1.0, "pronunciation": 0.0, "speaker_similarity": -1.0}, values
    print("ALL PASS")


if __name__ == "__main__":
    main()
