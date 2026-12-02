#!/usr/bin/env python3
"""Score a small English baseline/system manifest with the Part 2 WavLM-SV and Whisper CER tools.

Manifest columns: item_id, language, speaker_id, reference_wav, text, output_wav, baseline_wav.
This small diagnostic does not calculate Appendix A pooled-item bootstrap intervals.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    out = a.out.resolve()
    os.environ["RIME_OUT"] = str(out)

    from score_part2_pair import score_rows
    import audio_utils as au
    import evaluate

    with a.manifest.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    required = {"item_id", "language", "speaker_id", "reference_wav", "text", "output_wav", "baseline_wav"}
    if not rows or required - set(rows[0]):
        raise ValueError(f"manifest must contain: {sorted(required)}")
    if any(r["language"] != "en" for r in rows):
        raise ValueError("English diagnostic manifest must contain only language=en")
    if len({r["item_id"] for r in rows}) != len(rows):
        raise ValueError("duplicate item_id")
    for r in rows:
        for k in ("reference_wav", "output_wav", "baseline_wav"):
            r[k] = str(Path(r[k]).expanduser().resolve())
            if not Path(r[k]).is_file():
                raise FileNotFoundError(r[k])

    def loader(path):
        return au.load_mono(path)
    loader.resample = au.resample

    def asr(y16, lang):
        return au.transcribe(y16, lang, au.CFG["preprocess"]["asr"]["whisper_gpu"])

    scored = score_rows(rows, audio_loader=loader, embed_fn=evaluate.wavlm_embed,
                        transcribe_fn=asr, cosine_fn=au.cosine, cer_fn=evaluate.ps_cer)
    au.release_whisper()
    evaluate._wavlm.cache_clear()
    rep = out / "reports"
    rep.mkdir(parents=True, exist_ok=True)
    csv_path = rep / "english_pair_scores.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(scored[0]))
        wr.writeheader(); wr.writerows(scored)
    sim_sys = [r["ensemble_wavlm_similarity"] for r in scored]
    sim_base = [r["midterm_svara4k_wavlm_similarity"] for r in scored]
    cer_sys = [r["ensemble_whisper_cer"] for r in scored]
    cer_base = [r["midterm_svara4k_whisper_cer"] for r in scored]
    summary = {"status": "EXECUTED", "items": len(scored),
               "system_mean_wavlm_similarity": sum(sim_sys) / len(sim_sys),
               "baseline_mean_wavlm_similarity": sum(sim_base) / len(sim_base),
               "system_mean_whisper_cer": sum(cer_sys) / len(cer_sys),
               "baseline_mean_whisper_cer": sum(cer_base) / len(cer_base),
               "note": "Small English diagnostic only; not an Appendix A pooled-item result."}
    (rep / "english_pair_score_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
