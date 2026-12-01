#!/usr/bin/env python3
"""Appendix A 1,000-replicate SHA-256 bootstrap CI & gap-closed calculator."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


def bootstrap_voice_gain(seed: int, item_scores: dict[str, float]) -> dict:
    """Compute observed preference x, gap closed g, 95% CI, and Part 1 level/points."""
    sorted_ids = sorted(item_scores.keys(), key=lambda s: s.encode("utf-8"))
    n = len(sorted_ids)
    if n == 0:
        raise ValueError("item_scores must contain at least one sentence.")
    vals = [item_scores[k] for k in sorted_ids]

    x_obs = sum(vals) / n
    b = 0.5
    diffs = []

    for r in range(1, 1001):
        draw_sum = 0.0
        for j in range(n):
            payload = f"{seed}|bootstrap|voice_gain|{r}|{j}".encode("utf-8")
            idx = int(hashlib.sha256(payload).hexdigest(), 16) % n
            draw_sum += vals[idx]
        diffs.append((draw_sum / n) - b)

    diffs.sort()
    ci_low, ci_high = diffs[24], diffs[974]
    g = (x_obs - b) / (1.0 - b)

    if ci_high < 0:
        level = 0
    elif ci_low <= 0 <= ci_high:
        level = 1
    elif g < 0.25:
        level = 2
    elif g < 0.50:
        level = 3
    else:
        level = 4

    return {
        "n_sentences": n,
        "x": x_obs,
        "b": b,
        "gap_closed": g,
        "ci_95": [ci_low, ci_high],
        "level": level,
        "points": 2.5 * (level / 4.0),
    }


def load_scores(path: Path) -> dict[str, float]:
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        return {str(k): float(v) for k, v in data.items()}
    scores: dict[str, float] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            scores[str(row["item_id"])] = float(row["score"])
    return scores


def main() -> int:
    part1_vg_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Compute Appendix A bootstrap CI for Part 1 Voice Gain.")
    parser.add_argument("--seed", type=int, required=True, help="Official Appendix A seed.")
    parser.add_argument("--scores-file", type=Path, required=True, help="CSV (item_id,score) or JSON dict.")
    parser.add_argument("--output-dir", type=Path, default=part1_vg_root / "evaluation")
    args = parser.parse_args()

    item_scores = load_scores(args.scores_file)
    result = bootstrap_voice_gain(args.seed, item_scores)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "bootstrap_results.json"
    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    csv_path = args.output_dir / "bootstrap_summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["n_sentences", "x", "b", "gap_closed", "ci_95_low", "ci_95_high", "level", "points"],
        )
        writer.writeheader()
        writer.writerow({
            "n_sentences": result["n_sentences"],
            "x": f"{result['x']:.6f}",
            "b": f"{result['b']:.6f}",
            "gap_closed": f"{result['gap_closed']:.6f}",
            "ci_95_low": f"{result['ci_95'][0]:.6f}",
            "ci_95_high": f"{result['ci_95'][1]:.6f}",
            "level": result["level"],
            "points": f"{result['points']:.3f}",
        })

    print(json.dumps(result, indent=2))
    print(f"Saved: {json_path} and {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
