#!/usr/bin/env python
"""Rime Part 4 evaluator (command-line tool).

  python evaluate.py --manifest inputs/manifest.csv --out scores_indicjudge.csv --evaluator indicjudge
  python evaluate.py --manifest inputs/manifest.csv --out scores_baseline.csv   --evaluator baseline

Input: the PS manifest (clip_id, audio_path, language, text, reference_audio_path,
target_word, contrast). Output: one row per clip and criterion with
clip_id, criterion, score, predicted_word.

  --evaluator indicjudge   our system (configs/indicjudge.json)
  --evaluator baseline     public evaluators used as-is (configs/baseline.json)
  --evaluator <file.json>  any other frozen config

Also written next to the output: <out>.report.json (every input problem, clip
error and failed stage) and, with --features-out, the raw feature table.
Exit code 0 = valid output for every clip; 2 = output written but with
problems listed in the report; 1 = no output (bad manifest).
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--evaluator", default="indicjudge")
    ap.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    ap.add_argument("--cache", default=None, help="feature cache folder (default: <out folder>/.part4_cache)")
    ap.add_argument("--features-out", default=None, help="also write the per-clip feature table (CSV)")
    ap.add_argument("--explain-out", default=None, help="IndicJudge: write per-clip mispronunciation explanations")
    a = ap.parse_args()

    import pandas as pd
    import torch

    from part4.fusion import load_config, score
    from part4.manifest import ManifestError, read_table
    from part4.runner import extract
    from part4.validate import check, constant_scores

    t0 = time.time()
    cfg_path = a.evaluator if a.evaluator.endswith(".json") else os.path.join(ROOT, "configs", f"{a.evaluator}.json")
    if not os.path.exists(cfg_path):
        sys.exit(f"error: no evaluator config {cfg_path}")
    cfg = load_config(cfg_path)
    try:
        n = len(read_table(a.manifest))
    except (ManifestError, FileNotFoundError, UnicodeDecodeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = os.path.dirname(os.path.abspath(a.out))
    os.makedirs(out_dir, exist_ok=True)
    cache = a.cache or os.path.join(out_dir, ".part4_cache")
    log = lambda m: print(m, file=sys.stderr, flush=True)  # noqa: E731
    log(f"[{cfg['name']}] {n} clips, device={device}, stages={cfg['stages']}")

    feats, report = extract(a.manifest, cfg["stages"], cache, device, log)
    scores, no_evidence, margin = score(feats, cfg, report["no_speech_clips"])

    tmp = a.out + ".tmp"
    scores.to_csv(tmp, index=False, encoding="utf-8")
    os.replace(tmp, a.out)
    if a.features_out:
        feats.assign(mp_margin=margin).to_csv(a.features_out, encoding="utf-8")
    if a.explain_out:
        cols = [c for c in ("pr_mms_explain", "pr_vak_explain", "pr_whisper_hyp") if c in feats]
        feats[["lang"] + cols].to_csv(a.explain_out, encoding="utf-8")

    problems = check(pd.read_csv(a.out, dtype=str, keep_default_na=False), a.manifest)
    report.update({"evaluator": cfg["name"], "config": os.path.relpath(cfg_path, ROOT), "clips": n,
                   "rows": len(scores), "device": device, "seconds": round(time.time() - t0, 1),
                   "criteria_without_evidence": no_evidence,
                   "constant_score_warnings": constant_scores(scores, a.manifest),
                   "output_contract_problems": problems})
    with open(a.out + ".report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)

    nb = {k: len(report[k]) for k in ("input_issues", "clip_errors", "failed_stages", "criteria_without_evidence")}
    log(f"[{cfg['name']}] wrote {a.out}: {len(scores)} rows for {n} clips in {report['seconds']}s")
    log(f"[{cfg['name']}] clips with input issues={nb['input_issues']}, clips with model errors={nb['clip_errors']}, "
        f"failed stages={nb['failed_stages']}, clips missing a criterion's evidence={nb['criteria_without_evidence']}")
    if problems or report["failed_stages"]:
        log(f"[{cfg['name']}] PROBLEMS - see {a.out}.report.json")
        for p in (problems + [f"stage {k}: {v}" for k, v in report["failed_stages"].items()])[:10]:
            log("   " + p)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
