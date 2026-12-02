#!/usr/bin/env python3
"""Apply the Rime Appendix A selection/bootstrap to organizer-provided CSVs.

Selection input columns: item_id (team_id/item_id), language. It must be the
organizer's pooled candidate manifest. Bootstrap input columns: item_id,
language, system_value, baseline_value for one official measure at a time.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reproducibility import PART2_MEASURES, part2_paired_bootstrap, select_part2_items


def read_csv(path: str) -> list[dict]:
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    sel = sub.add_parser("select", help="select up to 25 pooled Part 2 items per language")
    sel.add_argument("--manifest", required=True)
    sel.add_argument("--seed", required=True, help="organizer-published decimal seed")
    sel.add_argument("--team-id", required=True, help="your own team ID, excluded from pooled candidates")
    sel.add_argument("--output", required=True)
    boot = sub.add_parser("bootstrap", help="paired 1,000-replicate CI for one Part 2 measure")
    boot.add_argument("--scores", required=True)
    boot.add_argument("--seed", required=True, help="organizer-published decimal seed")
    boot.add_argument("--measure", required=True, choices=tuple(PART2_MEASURES))
    boot.add_argument("--output", required=True)
    args = ap.parse_args()

    if args.command == "select":
        candidates = read_csv(args.manifest)
        selected = []
        for lang in ("hi", "ta", "en"):
            ids = select_part2_items(candidates, args.seed, lang, exclude_team_id=args.team_id, limit=25)
            selected.extend({"language": lang, "item_id": item_id,
                             "selection": f"part2_items_{lang}", "seed": str(int(args.seed))}
                            for item_id in ids)
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with Path(args.output).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=("language", "item_id", "selection", "seed"))
            w.writeheader(); w.writerows(selected)
        print(f"Selected {len(selected)} items; wrote {args.output}")
        return

    result = part2_paired_bootstrap(read_csv(args.scores), args.seed, args.measure)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}; delta={result['point_difference_equal_language_mean']:.6f}; "
          f"95% CI=[{result['ci_95'][0]:.6f}, {result['ci_95'][1]:.6f}]")


if __name__ == "__main__":
    main()
