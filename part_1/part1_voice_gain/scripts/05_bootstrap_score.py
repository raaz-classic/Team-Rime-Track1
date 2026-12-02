#!/usr/bin/env python3
"""Appendix A 1,000-replicate SHA-256 bootstrap CI & gap-closed calculator."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from appendix_a import sha256_uint, validate_pooled_id


def bootstrap_voice_gain(seed: int, item_scores: dict[str, float]) -> dict:
    """Compute observed preference x, gap closed g, 95% CI, and Part 1 level/points."""
    if seed < 0:
        raise ValueError("seed must be a non-negative integer.")
    sorted_ids = sorted(item_scores.keys(), key=lambda s: s.encode("utf-8"))
    n = len(sorted_ids)
    if n == 0:
        raise ValueError("item_scores must contain at least one sentence.")
    for item_id in sorted_ids:
        validate_pooled_id(item_id)
        if not math.isfinite(item_scores[item_id]):
            raise ValueError(f"Score for {item_id!r} must be finite.")
    vals = [item_scores[k] for k in sorted_ids]

    x_obs = sum(vals) / n
    b = 0.5
    diffs = []

    for r in range(1, 1001):
        draw_sum = 0.0
        for j in range(n):
            idx = sha256_uint(f"{seed}|bootstrap|voice_gain|{r}|{j}") % n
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


def _unique_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate score ID in JSON: {key!r}.")
        result[key] = value
    return result


def load_scores(path: Path) -> dict[str, float]:
    if path.suffix.lower() == ".json":
        data = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_unique_json_object,
        )
        if not isinstance(data, dict):
            raise ValueError(f"{path} must contain a JSON object mapping item IDs to scores.")
        raw_scores = data.items()
    elif path.suffix.lower() == ".csv":
        raw_scores = None
    else:
        raise ValueError(f"Unsupported scores file {path}; use CSV or JSON.")

    scores: dict[str, float] = {}
    if raw_scores is not None:
        for item_id, value in raw_scores:
            _add_score(scores, str(item_id), value)
        return scores

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not {"item_id", "score"}.issubset(reader.fieldnames):
            raise ValueError(f"{path} must have CSV columns 'item_id' and 'score'.")
        for row_number, row in enumerate(reader, start=2):
            item_id = row.get("item_id")
            value = row.get("score")
            if item_id is None or value is None:
                raise ValueError(f"{path} row {row_number} is missing item_id or score.")
            _add_score(scores, item_id, value)
    return scores


def _add_score(scores: dict[str, float], item_id: str, raw_value: object) -> None:
    validate_pooled_id(item_id)
    if item_id in scores:
        raise ValueError(f"Duplicate score for item ID {item_id!r}.")
    try:
        score = float(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid score for {item_id!r}: {raw_value!r}.") from exc
    if not math.isfinite(score):
        raise ValueError(f"Score for {item_id!r} must be finite.")
    scores[item_id] = score


def validate_scores_match_selection(
    item_scores: dict[str, float],
    selection_manifest: Path,
    seed: int,
) -> None:
    manifest = json.loads(selection_manifest.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or not isinstance(manifest.get("selected_sentences"), list):
        raise ValueError(
            f"{selection_manifest} must contain a selected_sentences array."
        )
    if manifest.get("seed") != seed:
        raise ValueError(
            f"Score seed {seed} does not match selection seed {manifest.get('seed')!r}."
        )
    expected_ids = []
    for item in manifest["selected_sentences"]:
        if not isinstance(item, dict) or "item_id" not in item:
            raise ValueError(f"{selection_manifest} contains a sentence without item_id.")
        item_id = str(item["item_id"])
        validate_pooled_id(item_id)
        expected_ids.append(item_id)
    if len(expected_ids) != len(set(expected_ids)):
        raise ValueError(f"{selection_manifest} contains duplicate selected sentence IDs.")

    expected = set(expected_ids)
    provided = set(item_scores)
    missing = sorted(expected - provided, key=lambda value: value.encode("utf-8"))
    extra = sorted(provided - expected, key=lambda value: value.encode("utf-8"))
    if missing or extra:
        details = []
        if missing:
            details.append(f"missing scores for {missing}")
        if extra:
            details.append(f"unexpected score IDs {extra}")
        raise ValueError("Score file does not match the selected sentences: " + "; ".join(details))


def main() -> int:
    part1_vg_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Compute Appendix A bootstrap CI for Part 1 Voice Gain.")
    parser.add_argument("--seed", type=int, required=True, help="Official non-negative Appendix A seed.")
    parser.add_argument("--scores-file", type=Path, required=True, help="CSV (item_id,score) or JSON dict.")
    parser.add_argument(
        "--selection-manifest",
        type=Path,
        default=part1_vg_root / "selection" / "selected_items.json",
        help="Selection output to verify score IDs and seed against.",
    )
    parser.add_argument("--output-dir", type=Path, default=part1_vg_root / "evaluation")
    args = parser.parse_args()

    try:
        if args.seed < 0:
            raise ValueError("seed must be a non-negative integer.")
        item_scores = load_scores(args.scores_file)
        validate_scores_match_selection(item_scores, args.selection_manifest, args.seed)
        result = bootstrap_voice_gain(args.seed, item_scores)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))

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
