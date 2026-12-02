#!/usr/bin/env python3
"""Select Appendix A Part 2 items and run the fixed ensemble per enrolled speaker.

Convert the organizer's *inputs* (never answers/) to a CSV with columns:
item_id,language,speaker_id,reference_wav,ref_lang,text. Pooled item IDs must
be team_id/item_id. This adapter groups selected items by enrollment speaker,
then calls the existing run_all.py once per speaker so each speaker's reference
is used only for that speaker's selected sentences.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reproducibility import PART2_LANGUAGES, select_part2_items


FIELDS = ("item_id", "language", "speaker_id", "reference_wav", "ref_lang", "text")
REF_LANGS = {"hi", "ta", "en"}


def read_catalog(path: Path, input_root: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        missing = set(FIELDS) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"catalog missing required columns: {', '.join(sorted(missing))}")
        rows = []
        seen = set()
        for line, raw in enumerate(reader, start=2):
            row = {k: (raw.get(k) or "").strip() for k in FIELDS}
            if any(not row[k] for k in FIELDS):
                raise ValueError(f"{path}:{line}: every required field must be nonempty")
            if row["item_id"] in seen:
                raise ValueError(f"{path}:{line}: duplicate item_id {row['item_id']!r}")
            seen.add(row["item_id"])
            if row["language"] not in PART2_LANGUAGES:
                raise ValueError(f"{path}:{line}: target language must be hi, ta, or en")
            if row["ref_lang"] not in REF_LANGS:
                raise ValueError(f"{path}:{line}: enrollment language must be hi, ta, or en")
            wav = Path(row["reference_wav"])
            if not wav.is_absolute():
                wav = input_root / wav
            wav = wav.resolve()
            if not wav.is_file():
                raise FileNotFoundError(f"{path}:{line}: enrollment audio not found: {wav}")
            row["reference_wav"] = str(wav)
            rows.append(row)
    if not rows:
        raise ValueError("catalog has no candidate items")
    return rows


def write_csv(path: Path, fields: tuple[str, ...], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--catalog", type=Path, required=True,
                    help="normalized CSV built only from organizer inputs/")
    ap.add_argument("--input-root", type=Path, default=None,
                    help="base for relative reference_wav paths (default: catalog directory)")
    ap.add_argument("--seed", required=True, help="published Appendix A decimal selection seed")
    ap.add_argument("--team-id", required=True, help="official team ID; own items are excluded")
    ap.add_argument("--out", type=Path, required=True, help="dedicated output-lock work directory")
    ap.add_argument("--mode", choices=("FULL",), default="FULL")
    ap.add_argument("--n", type=int, default=4, help="candidate count per engine; keep frozen config value")
    ap.add_argument("--execute", action="store_true", help="run generation; otherwise only write selection/command plan")
    args = ap.parse_args()

    catalog_path = args.catalog.resolve()
    input_root = (args.input_root or catalog_path.parent).resolve()
    out = args.out.resolve()
    catalog = read_catalog(catalog_path, input_root)
    by_id = {row["item_id"]: row for row in catalog}
    selected = []
    for lang in PART2_LANGUAGES:
        chosen = select_part2_items(catalog, args.seed, lang, exclude_team_id=args.team_id, limit=25)
        if len(chosen) != 25:
            raise SystemExit(f"{lang}: Appendix A requires 25 eligible selected items, found {len(chosen)}; "
                             "check the organizer input manifest and own-team exclusion")
        selected.extend({"item_id": item_id, "language": lang,
                         "selection": f"part2_items_{lang}", "seed": str(int(args.seed)),
                         "speaker_id": by_id[item_id]["speaker_id"],
                         "reference_wav": by_id[item_id]["reference_wav"],
                         "ref_lang": by_id[item_id]["ref_lang"], "text": by_id[item_id]["text"]}
                        for item_id in chosen)
    if not selected:
        raise SystemExit("selection produced zero items; check the pooled catalog and team ID")
    if len(selected) != 75:
        raise SystemExit(f"expected 75 selected items (25 each in hi/ta/en), got {len(selected)}")

    work = out / "part2_work"
    selection_rows = [{k: r[k] for k in ("item_id", "language", "selection", "seed")} for r in selected]
    write_csv(work / "selected_items.csv", ("item_id", "language", "selection", "seed"), selection_rows)

    groups: dict[str, list[dict]] = defaultdict(list)
    for row in selected:
        groups[row["speaker_id"]].append(row)
    commands = []
    outputs = []
    for speaker_id, rows in sorted(groups.items()):
        ref_specs = {(r["reference_wav"], r["ref_lang"]) for r in rows}
        if len(ref_specs) != 1:
            raise ValueError(f"speaker_id {speaker_id!r} maps to multiple enrollment clips/languages")
        ref_wav, ref_lang = next(iter(ref_specs))
        # run_all uses safe sentence IDs as output filenames; the sidecar preserves official pooled IDs.
        id_map = {r["item_id"]: "item_" + hashlib.sha256(r["item_id"].encode("utf-8")).hexdigest()[:20]
                  for r in rows}
        if len(set(id_map.values())) != len(id_map):
            raise ValueError("sentence ID hash collision; stop and choose a longer ID digest")
        sentence_rows = [{"sentence_id": id_map[r["item_id"]], "language": r["language"], "text": r["text"]}
                         for r in rows]
        group_csv = work / "by_speaker" / (hashlib.sha256(speaker_id.encode("utf-8")).hexdigest()[:20] + ".csv")
        write_csv(group_csv, ("sentence_id", "language", "text"), sentence_rows)
        cmd = [sys.executable, str(ROOT / "run_all.py"), "--refs", ref_wav, "--ref-lang", ref_lang,
               "--mode", args.mode, "--n", str(args.n), "--sentences-file", str(group_csv),
               "--out", str(out), "--stages", "text", "preprocess", "svara_ft", "indicf5", "rerank"]
        commands.append({"speaker_id": speaker_id, "reference_wav": ref_wav,
                         "sentence_count": len(rows), "command": cmd})
        speaker_key = Path(ref_wav).stem
        for r in rows:
            rel = Path("final") / speaker_key / f"{id_map[r['item_id']]}.wav"
            outputs.append({"item_id": r["item_id"], "language": r["language"],
                            "speaker_id": speaker_id, "reference_wav": ref_wav,
                            "ref_lang": ref_lang, "sentence_id": id_map[r["item_id"]],
                            "text": r["text"], "output_wav": str(out / rel)})

    (work / "command_plan.json").write_text(json.dumps(commands, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.execute:
        for entry in commands:
            print(f"Running selected Part 2 items for speaker {entry['speaker_id']} ({entry['sentence_count']} items)", flush=True)
            subprocess.run(entry["command"], cwd=ROOT, check=True)
        missing = [r["output_wav"] for r in outputs if not Path(r["output_wav"]).is_file()]
        if missing:
            raise SystemExit(f"generation did not produce {len(missing)} expected final WAV(s); first: {missing[0]}")
        write_csv(work / "outputs_manifest.csv",
                  ("item_id", "language", "speaker_id", "reference_wav", "ref_lang", "sentence_id", "text", "output_wav"),
                  outputs)
        print(f"Generated and mapped {len(outputs)} selected output files.")
    else:
        print(f"Selected {len(selected)} items across {len(groups)} speakers; no audio generated.")
        print(f"Review selection and planned commands under {work}.")


if __name__ == "__main__":
    main()
