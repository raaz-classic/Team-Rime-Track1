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
            if "answers" in {part.casefold() for part in wav.parts}:
                raise ValueError(f"{path}:{line}: enrollment reference resolves under an answers/ directory; use inputs/ only")
            try:
                wav.relative_to(input_root.resolve())
            except ValueError as exc:
                raise ValueError(f"{path}:{line}: reference audio must be inside --input-root ({input_root})") from exc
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


def verify_system_run(out: Path, speaker_id: str, expected_svara_repo: str, expected_items: int) -> None:
    reports = out / "reports"
    stage_path = reports / "stage_status.json"
    status = json.loads(stage_path.read_text()) if stage_path.is_file() else {}
    failed = {name: status.get(name, "MISSING") for name in ("svara_ft", "indicf5", "english_f5", "rerank")
              if not str(status.get(name, "")).startswith("EXECUTED")}
    if failed:
        raise SystemExit(f"ensemble stages failed for {speaker_id}: {failed}; see {stage_path}")
    memory_path = reports / "engine_memory.json"
    memory = json.loads(memory_path.read_text()) if memory_path.is_file() else {}
    actual_svara = memory.get("svara_ft", {}).get("repo")
    if actual_svara != expected_svara_repo:
        raise SystemExit(f"Svara fine-tune mismatch for {speaker_id}: expected {expected_svara_repo!r}, "
                         f"loaded {actual_svara!r}; refusing to label a fallback as the frozen system")
    selections_path = reports / "selections.json"
    selections = json.loads(selections_path.read_text()) if selections_path.is_file() else []
    cell_rows = [x for x in selections if x.get("speaker") == speaker_id]
    bad = [x for x in cell_rows if x.get("status") != "EXECUTED" or x.get("guard_failed_all")]
    if len(cell_rows) != expected_items or bad:
        raise SystemExit(f"selection/guard validation failed for {speaker_id}: {len(cell_rows)}/{expected_items} "
                         f"cells, {len(bad)} failed/all-guard-fail; see {selections_path}")


def verify_baseline_run(out: Path, speaker_id: str, expected_items: list[dict], repo: str, revision: str | None) -> None:
    status_path = out / "reports" / "stage_status.json"
    status = json.loads(status_path.read_text()) if status_path.is_file() else {}
    stage = str(status.get("midterm_baseline", "MISSING"))
    if not stage.startswith("EXECUTED"):
        raise SystemExit(f"mid-term baseline failed for {speaker_id}: {stage}; see {status_path}")
    for row in expected_items:
        wav = Path(row["baseline_wav"])
        sidecar = wav.with_suffix(".json")
        if not wav.is_file() or not sidecar.is_file():
            raise SystemExit(f"baseline output/metadata missing for {row['item_id']}: {wav}")
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
        if (meta.get("repo") != repo or meta.get("revision") != revision or
                meta.get("system") != "midterm_svara4k" or not meta.get("complete_eos") or
                meta.get("reference_kind") != "baseline" or meta.get("text_field") != "raw"):
            raise SystemExit(f"baseline provenance/completeness mismatch for {row['item_id']}: {sidecar}")


def capture_run_provenance(out: Path, seed: str, team_id: str, mode: str, n: int) -> None:
    top = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--show-toplevel"],
                         check=True, capture_output=True, text=True).stdout.strip()
    commit = subprocess.run(["git", "-C", top, "rev-parse", "HEAD"],
                            check=True, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", top, "status", "--porcelain"],
                           check=True, capture_output=True, text=True).stdout.strip()
    if dirty:
        raise SystemExit("refusing frozen output run from a dirty Git worktree; commit the code/config first")
    report_dir = out / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    config_path, models_path = ROOT / "config.yaml", ROOT / "models.yaml"
    (report_dir / "config_frozen.yaml").write_bytes(config_path.read_bytes())
    (report_dir / "models_frozen.yaml").write_bytes(models_path.read_bytes())
    pinned = json.loads(json.dumps(__import__("yaml").safe_load(config_path.read_text(encoding="utf-8")).get("model_revisions", {})))
    record = {"git_commit": commit, "git_worktree_clean_before_run": True,
              "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
              "models_sha256": hashlib.sha256(models_path.read_bytes()).hexdigest(),
              "selection_seed": str(int(seed)), "official_team_id": team_id,
              "mode": mode, "candidates_per_engine": n, "model_revisions": pinned,
              "checkpoint_manifest": str(ROOT / "checkpoint_hashes_a4000.json"),
              "checkpoint_verification": str(report_dir / "frozen_checkpoint_verification.json"),
              "environment_manifest": str(report_dir / "environment_manifest.json")}
    (report_dir / "run_provenance.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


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
    if args.execute and ((out / "outputs.zip").exists() or (out / "outputs_hash.txt").exists()):
        raise SystemExit(f"an output lock already exists in {out}; use a new --out directory; locked archives are immutable")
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
    speaker_keys = []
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
               "--out", str(out), "--skip-iteration1-ablation", "--stages", "text", "preprocess",
               "svara_ft", "indicf5", "english_f5", "rerank"]
        commands.append({"speaker_id": speaker_id, "reference_wav": ref_wav,
                         "sentence_count": len(rows), "command": cmd})
        speaker_key = Path(ref_wav).stem
        speaker_keys.append(speaker_key)
        baseline_cmd = [sys.executable, str(ROOT / "run_all.py"), "--refs", ref_wav, "--ref-lang", ref_lang,
                        "--mode", args.mode, "--n", str(args.n), "--sentences-file", str(group_csv),
                        "--out", str(out), "--stages", "midterm_baseline"]
        for r in rows:
            rel = Path("final") / speaker_key / f"{id_map[r['item_id']]}.wav"
            baseline_rel = Path("midterm_baseline") / speaker_key / f"{id_map[r['item_id']]}.wav"
            outputs.append({"item_id": r["item_id"], "language": r["language"],
                            "speaker_id": speaker_id, "reference_wav": ref_wav,
                            "ref_lang": ref_lang, "sentence_id": id_map[r["item_id"]],
                            "text": r["text"], "output_wav": str(out / rel),
                            "baseline_wav": str(out / baseline_rel),
                            "system_status": "PENDING", "baseline_status": "PENDING"})
        commands[-1]["baseline_command"] = baseline_cmd

    if len(set(speaker_keys)) != len(speaker_keys):
        raise ValueError("different speaker_id values resolve to the same reference filename stem; use unique enrollment filenames")

    (work / "command_plan.json").write_text(json.dumps(commands, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.execute:
        import yaml
        frozen_cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
        expected_svara_repo = frozen_cfg["engines"]["svara"]["finetuned_repo"]
        capture_run_provenance(out, args.seed, args.team_id, args.mode, args.n)
        env_cmd = [sys.executable, str(ROOT / "scripts" / "env_manifest.py"),
                   "--output", str(out / "reports" / "environment_manifest.json")]
        subprocess.run(env_cmd, cwd=ROOT, check=True)
        verify_cmd = [sys.executable, str(ROOT / "scripts" / "verify_frozen_checkpoints.py"),
                      "--manifest", str(ROOT / "checkpoint_hashes_a4000.json"),
                      "--out", str(out / "reports" / "frozen_checkpoint_verification.json")]
        subprocess.run(verify_cmd, cwd=ROOT, check=True)  # local-cache-only; mismatched/unavailable files stop the lock
        outputs_manifest = work / "outputs_manifest.csv"
        manifest_fields = ("item_id", "language", "speaker_id", "reference_wav", "ref_lang", "sentence_id",
                           "text", "output_wav", "baseline_wav", "system_status", "baseline_status")
        write_csv(outputs_manifest, manifest_fields, outputs)
        for entry in commands:
            print(f"Running selected Part 2 items for speaker {entry['speaker_id']} ({entry['sentence_count']} items)", flush=True)
            subprocess.run(entry["command"], cwd=ROOT, check=True)
            stage_file = out / "reports" / "stage_status.json"
            verify_system_run(out, entry["speaker_id"], expected_svara_repo, entry["sentence_count"])
            for r in outputs:
                if r["speaker_id"] == entry["speaker_id"]:
                    r["system_status"] = "EXECUTED"
            write_csv(outputs_manifest, manifest_fields, outputs)

            subprocess.run(entry["baseline_command"], cwd=ROOT, check=True)
            speaker_outputs = [r for r in outputs if r["speaker_id"] == entry["speaker_id"]]
            repo = expected_svara_repo
            revision = frozen_cfg.get("model_revisions", {}).get(repo)
            verify_baseline_run(out, entry["speaker_id"], speaker_outputs, repo, revision)
            for r in outputs:
                if r["speaker_id"] == entry["speaker_id"]:
                    r["baseline_status"] = "EXECUTED"
            write_csv(outputs_manifest, manifest_fields, outputs)

        missing = [f"{key}={r[key]}" for r in outputs for key in ("output_wav", "baseline_wav")
                   if not Path(r[key]).is_file()]
        if missing:
            raise SystemExit(f"generation did not produce {len(missing)} expected WAVs; first: {missing[0]}")
        score_cmd = [sys.executable, str(ROOT / "scripts" / "score_part2_pair.py"), "--manifest",
                     str(outputs_manifest), "--selection-seed", str(int(args.seed)), "--out", str(out)]
        subprocess.run(score_cmd, cwd=ROOT, check=True)
        package_cmd = [sys.executable, str(ROOT / "scripts" / "package_part2_outputs.py"),
                       "--manifest", str(outputs_manifest), "--out", str(out)]
        subprocess.run(package_cmd, cwd=ROOT, check=True)
        print(f"Generated {len(outputs)} ensemble/baseline pairs; item scores, Appendix A intervals, outputs.zip, "
              "and outputs_hash.txt are ready under the output root.")
    else:
        print(f"Selected {len(selected)} items across {len(groups)} speakers; no audio generated.")
        print(f"Review selection and planned commands under {work}.")


if __name__ == "__main__":
    main()
