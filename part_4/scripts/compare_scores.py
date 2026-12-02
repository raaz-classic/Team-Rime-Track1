#!/usr/bin/env python
"""Compare a scores.csv with a reference one (e.g. examples/expected/) to check a new install.

  python scripts/compare_scores.py results/examples/scores_indicjudge.csv examples/expected/scores_indicjudge.csv

PASS when every predicted_word matches and every score is within --tol of the
reference. GPU runs match to about 1e-3; CPU runs differ a little more (fp32
instead of fp16), so the default tolerance is 0.1 on a scale whose spread is ~1.
"""
import argparse
import sys

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("new")
    ap.add_argument("ref")
    ap.add_argument("--tol", type=float, default=0.1)
    a = ap.parse_args()
    key = ["clip_id", "criterion"]
    n = pd.read_csv(a.new, dtype={"predicted_word": str}, keep_default_na=False)
    r = pd.read_csv(a.ref, dtype={"predicted_word": str}, keep_default_na=False)
    m = r.merge(n, on=key, how="outer", suffixes=("_ref", "_new"), indicator=True)
    missing = m[m["_merge"] != "both"]
    m = m[m["_merge"] == "both"]
    d = (m["score_new"].astype(float) - m["score_ref"].astype(float)).abs()
    words = m[m["predicted_word_ref"] != m["predicted_word_new"]]
    print(f"{len(m)} rows compared; max |score difference| = {d.max():.4f} (tolerance {a.tol})")
    for crit, g in m.assign(d=d).groupby("criterion"):
        print(f"  {crit:20} max diff {g['d'].max():.4f}")
    if len(missing):
        print(f"rows present in only one file: {len(missing)}")
    if len(words):
        print("predicted_word differs:\n" + words[key + ["predicted_word_ref", "predicted_word_new"]].to_string())
    good = not len(missing) and not len(words) and d.max() <= a.tol
    print("PASS" if good else "FAIL")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
