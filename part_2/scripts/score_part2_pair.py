#!/usr/bin/env python3
"""Score locked ensemble and mid-term Svara outputs with the official automatic metrics.

This post-generation scorer reads only the output manifest, its enrollment references, and target text.
It never opens organizer answers/. It writes per-item WavLM-SV/Whisper CER pairs and the exact Appendix A
1,000-replicate intervals for speaker similarity and intelligibility.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def read_manifest(path: Path) -> list[dict]:
    required = {"item_id", "language", "speaker_id", "reference_wav", "text", "output_wav", "baseline_wav",
                "system_status", "baseline_status"}
    with path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"manifest missing columns: {', '.join(sorted(missing))}")
        rows = []
        seen = set()
        for line, row in enumerate(reader, start=2):
            row = {k: (v or "").strip() for k, v in row.items()}
            if not all(row.get(k) for k in required):
                raise ValueError(f"{path}:{line}: missing required value")
            if row["item_id"] in seen:
                raise ValueError(f"{path}:{line}: duplicate item_id {row['item_id']}")
            if row["language"] not in {"hi", "ta", "en"}:
                raise ValueError(f"{path}:{line}: unsupported Part 2 language {row['language']!r}")
            for key in ("system_status", "baseline_status"):
                if not row[key].startswith("EXECUTED"):
                    raise ValueError(f"{path}:{line}: {key} is not EXECUTED")
            for key in ("reference_wav", "output_wav", "baseline_wav"):
                p = Path(row[key]).expanduser().resolve()
                if not p.is_file():
                    raise FileNotFoundError(f"{path}:{line}: {key} missing: {p}")
                row[key] = str(p)
            seen.add(row["item_id"])
            rows.append(row)
    counts = Counter(r["language"] for r in rows)
    if len(rows) != 75 or counts != {"hi": 25, "ta": 25, "en": 25}:
        raise ValueError(f"expected the frozen Appendix A set of 75 items (25/language), got {len(rows)} {dict(counts)}")
    return rows


def _write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields)
        wr.writeheader()
        wr.writerows(rows)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def score_rows(rows: list[dict], *, audio_loader, embed_fn, transcribe_fn, cosine_fn, cer_fn,
               cache_dir: Path | None = None, cache_identity: dict | None = None) -> list[dict]:
    """Small injectable scoring core; injections keep the pairing logic unit-testable without model downloads."""
    ref_embeds: dict[str, object] = {}
    scored = []
    for row in rows:
        cache_path = None
        if cache_dir is not None:
            identity = {"item_id": row["item_id"], "language": row["language"], "text": row["text"],
                        "files": {k: _sha256_file(row[k]) for k in ("reference_wav", "output_wav", "baseline_wav")},
                        "models": cache_identity or {}}
            key = hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
            cache_path = cache_dir / f"{key}.json"
            if cache_path.is_file():
                scored.append(json.loads(cache_path.read_text(encoding="utf-8")))
                continue
        ref = row["reference_wav"]
        if ref not in ref_embeds:
            yr, sr = audio_loader(ref)
            y16r = audio_loader.resample(yr, sr, 16000)
            ref_embeds[ref] = None if len(y16r) < 8000 else embed_fn(y16r)
        entry = {k: row[k] for k in ("item_id", "language", "speaker_id", "reference_wav", "text", "output_wav", "baseline_wav")}
        for system, path in (("ensemble", row["output_wav"]), ("midterm_svara4k", row["baseline_wav"])):
            y, sr = audio_loader(path)
            y16 = audio_loader.resample(y, sr, 16000)
            yemb = None if len(y16) < 8000 else embed_fn(y16)
            refemb = ref_embeds[ref]
            sim = None if yemb is None or refemb is None else float(cosine_fn(yemb, refemb))
            hyp = transcribe_fn(y16, row["language"])
            cer = float(cer_fn(row["text"], hyp))
            entry[f"{system}_wavlm_similarity"] = sim
            entry[f"{system}_whisper_hyp"] = hyp
            entry[f"{system}_whisper_cer"] = cer
        a, b = entry["ensemble_wavlm_similarity"], entry["midterm_svara4k_wavlm_similarity"]
        entry["wavlm_delta_ensemble_minus_baseline"] = None if a is None or b is None else a - b
        entry["cer_delta_ensemble_minus_baseline"] = entry["ensemble_whisper_cer"] - entry["midterm_svara4k_whisper_cer"]
        scored.append(entry)
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
            tmp.replace(cache_path)
    return scored


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--selection-seed", required=True, help="organizer Appendix A seed, canonical decimal")
    ap.add_argument("--out", type=Path, required=True, help="same output-lock root used by generation")
    args = ap.parse_args()
    out = args.out.resolve()
    os.environ["RIME_OUT"] = str(out)  # set before importing config-dependent modules
    rows = read_manifest(args.manifest.resolve())

    import audio_utils as au
    import evaluate
    from reproducibility import part2_paired_bootstrap

    def loader(path):
        return au.load_mono(path)
    loader.resample = au.resample
    def transcribe(y16, lang):
        return au.transcribe(y16, lang, au.CFG["preprocess"]["asr"]["whisper_gpu"])

    scored = score_rows(rows, audio_loader=loader, embed_fn=evaluate.wavlm_embed,
                        transcribe_fn=transcribe, cosine_fn=au.cosine, cer_fn=evaluate.ps_cer,
                        cache_dir=out / "reports" / "part2_score_cache",
                        cache_identity={"wavlm": [au.CFG["evaluate"]["wavlm_models"][0],
                                                   au.CFG["evaluate"]["wavlm_revision"]],
                                        "asr": [au.CFG["preprocess"]["asr"]["whisper_gpu"],
                                                au.model_revision(au.CFG["preprocess"]["asr"]["whisper_gpu"])]})
    au.release_whisper()
    evaluate._wavlm.cache_clear()
    reports = out / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    fields = list(scored[0])
    _write_csv(reports / "part2_item_scores.csv", scored, fields)

    invalid = [r["item_id"] for r in scored if any(
        r.get(k) is None or not math.isfinite(float(r[k])) for k in
        ("ensemble_wavlm_similarity", "midterm_svara4k_wavlm_similarity",
         "ensemble_whisper_cer", "midterm_svara4k_whisper_cer"))]
    if invalid:
        status = {"status": "NOT EXECUTED - non-finite required metric(s)", "items": invalid,
                  "per_item_csv": str(reports / "part2_item_scores.csv")}
        (reports / "part2_pair_score_status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        raise SystemExit(f"Cannot compute paired bootstrap: required metric missing/non-finite for {len(invalid)} items; "
                         f"see {reports / 'part2_item_scores.csv'}")

    paired_similarity = [{"item_id": r["item_id"], "language": r["language"],
                          "system_value": r["ensemble_wavlm_similarity"],
                          "baseline_value": r["midterm_svara4k_wavlm_similarity"]} for r in scored]
    paired_cer = [{"item_id": r["item_id"], "language": r["language"],
                   "system_value": r["ensemble_whisper_cer"],
                   "baseline_value": r["midterm_svara4k_whisper_cer"]} for r in scored]
    _write_csv(reports / "part2_paired_speaker_similarity.csv", paired_similarity,
               ["item_id", "language", "system_value", "baseline_value"])
    _write_csv(reports / "part2_paired_intelligibility.csv", paired_cer,
               ["item_id", "language", "system_value", "baseline_value"])
    boot = {
        metric: part2_paired_bootstrap(values, args.selection_seed, metric)
        for metric, values in (("speaker_similarity", paired_similarity), ("intelligibility", paired_cer))
    }
    (reports / "part2_paired_bootstrap.json").write_text(json.dumps(boot, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    summary = {"metrics": {}}
    for system, prefix in (("ensemble", "ensemble"), ("midterm_svara4k", "midterm_svara4k")):
        per = {}
        for lang in ("hi", "ta", "en"):
            group = [r for r in scored if r["language"] == lang]
            per[lang] = {"n": len(group),
                         "speaker_similarity_mean": sum(r[f"{prefix}_wavlm_similarity"] for r in group) / len(group),
                         "whisper_cer_mean": sum(r[f"{prefix}_whisper_cer"] for r in group) / len(group)}
        summary["metrics"][system] = {"per_language": per,
            "equal_language_mean": {k: sum(per[l][k] for l in per) / 3 for k in
                                     ("speaker_similarity_mean", "whisper_cer_mean")}}
    summary["appendix_a"] = {m: {"point_difference_ensemble_minus_baseline": boot[m]["point_difference_equal_language_mean"],
                                   "ci_95": boot[m]["ci_95"], "replicates": boot[m]["replicates"]}
                             for m in boot}
    summary["definitions"] = {
        "speaker_similarity": "WavLM-SV cosine between each output and its mapped raw enrollment WAV",
        "whisper_cer": "Whisper-large-v3 CER against raw organizer input text using PS NFC/lowercase/punctuation/whitespace normalization",
        "positive_similarity_delta": "ensemble has higher cosine",
        "negative_cer_delta": "ensemble has lower CER",
        "paired_bootstrap": "Appendix A, 1,000 SHA-256 replicates, separate language resampling, equal hi/ta/en average; CI positions 24 and 974",
    }
    (reports / "part2_baseline_score_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (reports / "part2_pair_score_status.json").write_text(json.dumps({"status": "EXECUTED", "items": len(scored)},
                                                                       indent=2) + "\n", encoding="utf-8")
    print(f"Scored {len(scored)} paired items; wrote per-item scores and Appendix A intervals under {reports}")


if __name__ == "__main__":
    main()
