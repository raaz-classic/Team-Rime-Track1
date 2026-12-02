"""Part 3 measures with Appendix A bootstrap confidence intervals.

Input CSV, one row per evaluated reply (pooled ID team_id/item_id), columns:
  item_id, system_correct, system_total, baseline_correct, baseline_total

  facts_and_names:        correct = facts and names heard correctly, summed over the reply's listeners;
                          total   = facts and names in the reply x number of listeners.
                          (With every listener scoring every fact, correct/total equals the PS's
                          "average over listeners of each listener's share".)
  mixed_language_reading: correct = listeners who passed the reply; total = listeners who heard it.

The measure follows the PS: the score of a reply is correct/total, and the MEASURE IS THE AVERAGE OVER
REPLIES (each reply counts equally). Points: 3 x measure (facts_and_names), 2 x measure (mixed_language_reading).

Bootstrap (Appendix A): items sorted by ID in UTF-8 byte order; 1,000 replicates; draw j of replicate r is the
item at position SHA-256("seed|bootstrap|measure|r|j") mod n; system and baseline use identical draws; CI
endpoints are the sorted values at zero-based positions 24 and 974.

Usage:
  python bootstrap_part3.py --seed 123 --measure facts_and_names --data facts.csv
"""
import argparse
import csv
import hashlib

MEASURES = {"facts_and_names": 3.0, "mixed_language_reading": 2.0}


def draw_positions(seed, measure, n, reps=1000):
    """reps lists of n zero-based item positions (Appendix A)."""
    out = []
    for r in range(1, reps + 1):
        out.append([int(hashlib.sha256(f"{seed}|bootstrap|{measure}|{r}|{j}".encode("utf-8")).hexdigest(), 16) % n
                    for j in range(n)])
    return out


def measure_of(scores, positions):
    """Average over the drawn replies of each reply's score."""
    return sum(scores[p] for p in positions) / len(positions)


def reply_scores(rows, c, t):
    scores = []
    for r in rows:
        correct, total = int(r[c]), int(r[t])
        if total <= 0 or not 0 <= correct <= total:
            raise SystemExit(f"bad counts for {r[0]}: {correct}/{total}")
        scores.append(correct / total)
    return scores


def bootstrap(seed, measure, rows):
    rows = sorted(rows, key=lambda r: r[0].encode("utf-8"))
    ids = [r[0] for r in rows]
    if len(set(ids)) != len(ids):
        raise SystemExit("duplicate item_id in the data")
    n = len(rows)
    sys_s, base_s = reply_scores(rows, 1, 2), reply_scores(rows, 3, 4)
    est = (measure_of(sys_s, range(n)), measure_of(base_s, range(n)))
    xs, bs, ds = [], [], []
    for pos in draw_positions(seed, measure, n):        # identical draws for system and baseline (paired)
        x, b = measure_of(sys_s, pos), measure_of(base_s, pos)
        xs.append(x)
        bs.append(b)
        ds.append(x - b)
    ci = lambda v: (sorted(v)[24], sorted(v)[974])
    return n, est, ci(xs), ci(bs), ci(ds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", required=True)
    ap.add_argument("--measure", required=True, choices=sorted(MEASURES))
    ap.add_argument("--data", required=True)
    a = ap.parse_args()
    if not a.seed.isdigit() or (len(a.seed) > 1 and a.seed[0] == "0"):
        raise SystemExit("seed must be a nonnegative integer in decimal without leading zeros")
    with open(a.data, encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        next(reader)  # header
        rows = [r for r in reader if r]
    n, (x, b), cx, cb, cd = bootstrap(a.seed, a.measure, rows)
    w = MEASURES[a.measure]
    print(f"{a.measure} over {n} replies (95% CI, 1,000 replicates, seed {a.seed}):")
    print(f"  system   {x:.4f}  [{cx[0]:.4f}, {cx[1]:.4f}]  -> {w * x:.3f} of {w:g} points")
    print(f"  baseline {b:.4f}  [{cb[0]:.4f}, {cb[1]:.4f}]  -> {w * b:.3f} of {w:g} points (reported, not scored)")
    print(f"  difference (system - baseline) {x - b:+.4f}  [{cd[0]:+.4f}, {cd[1]:+.4f}]")


if __name__ == "__main__":
    main()
