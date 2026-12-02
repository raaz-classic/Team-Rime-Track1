#!/usr/bin/env python
"""Freeze an evaluator config: recipe + per-language normalisation constants.

The constants (mean and sd of every used feature, per language; sd of every
minimal-pair margin) come from a development feature table written by
`evaluate.py --features-out`. They only fix the scale: Spearman and pairwise
order on any other set do not depend on them.

  python scripts/calibrate.py --recipe configs/recipe_indicjudge.json \
      --features dev_features.csv --out configs/indicjudge.json
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from part4.fusion import mp_margin  # noqa: E402,F401  (same margin definition as at run time)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe", required=True)
    ap.add_argument("--features", action="append", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rec = json.load(open(a.recipe, encoding="utf-8"))
    df = pd.concat([pd.read_csv(f, index_col=0, dtype={"target_word": str, "contrast": str}, keep_default_na=False)
                    for f in a.features])
    used = sorted({c["feature"] for crit in rec["criteria"].values() for comps in crit.values() for c in comps})
    norm = {}
    for L in ("hi", "ta"):
        g = df[df["lang"] == L]
        norm[L] = {}
        for f in used:
            if f not in g:
                sys.exit(f"feature {f} missing from the development table")
            v = pd.to_numeric(g[f], errors="coerce").dropna()
            if len(v) < 10:
                sys.exit(f"only {len(v)} values of {f} for {L}: need a larger development set")
            norm[L][f] = [float(v.mean()), float(v.std() + 1e-9)]
    rec["normalization"] = norm
    for c in rec["minimal_pair"]["components"]:
        v = pd.to_numeric(df[c["feature"]], errors="coerce")
        if c.get("minus"):
            v = v - c.get("lambda", 1.0) * pd.to_numeric(df[c["minus"]], errors="coerce")
        c["scale"] = {L: float(np.nanstd(v[df["lang"] == L]) + 1e-6) for L in ("hi", "ta")}
    rec["calibrated_on"] = {"files": [os.path.basename(f) for f in a.features],
                            "clips": {L: int((df["lang"] == L).sum()) for L in ("hi", "ta")}}
    json.dump(rec, open(a.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"wrote {a.out}: {len(used)} features, clips {rec['calibrated_on']['clips']}")


if __name__ == "__main__":
    main()
