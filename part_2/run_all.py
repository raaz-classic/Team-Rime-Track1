"""Single entry point.

  python run_all.py --refs ../spk1_hi.wav ../spk2_en.wav ../spk3_ta.wav --mode auto
  python run_all.py --refs ... --stages svara_ft svara_base     # run selected stages only

Stages (in order): probe text preprocess svara_ft svara_base indicf5 rerank evaluate report. The
separate `midterm_baseline` stage is opt-in and runs the 4k Svara-only baseline on raw text/light references.
Every candidate is checkpointed to outputs/candidates/<speaker>/<lang>/ (wav + json) and skipped if present, so a crash
never restarts everything. Engines are loaded one at a time and freed before the next.
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
if "--out" in sys.argv[:-1]:   # must be set before audio_utils loads config.yaml (it rewrites outputs/* paths)
    import os
    os.environ["RIME_OUT"] = str(Path(sys.argv[sys.argv.index("--out") + 1]).expanduser().resolve())
import audio_utils as au  # noqa: E402

CFG = au.CFG
log = logging.getLogger("rime.run")
STAGES = ["probe", "text", "preprocess", "svara_ft", "svara_base", "indicf5", "english_f5", "rerank", "evaluate", "report"]
SPEAKER_LANG = {"spk1_hi": "hi", "spk2_en": "en", "spk3_ta": "ta"}
REP = ROOT / CFG["paths"]["reports"]


def setup_logging():
    handlers = [logging.StreamHandler()]
    log_file_error = None
    try:
        log_dir = ROOT / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_dir / "run_all.log"))
    except OSError as exc:
        # A read-only checkout or an evicted/broken external logs symlink must
        # not prevent inference; console logging remains available.
        log_file_error = exc
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s", handlers=handlers)
    if log_file_error:
        logging.getLogger("rime.run").warning("File logging unavailable; continuing with console only: %s", log_file_error)
    for n in ("httpx", "httpcore", "huggingface_hub", "urllib3", "filelock"):
        logging.getLogger(n).setLevel(logging.WARNING)


def resolve_mode(mode: str) -> str:
    if mode != "auto":
        return mode.upper()
    p = REP / "env.json"
    if not p.exists():                      # fresh --out folder: probe now
        import env_probe
        p.write_text(json.dumps(env_probe.probe(), indent=2))
    return json.loads(p.read_text())["execution_mode"]


def load_texts() -> dict:
    return {d["id"]: d for d in json.loads((REP / "normalized_text.json").read_text())}


def subset_ids(mode: str, texts: dict) -> list[str]:
    return CFG["lite"]["subset"] if mode == "LITE" else list(texts)


def cand_dir(spk, lang):
    d = ROOT / CFG["paths"]["candidates"] / spk / lang
    d.mkdir(parents=True, exist_ok=True)
    return d


def anchor_paths(spk):
    a = ROOT / CFG["paths"]["anchors"] / spk
    return {"anchor24": a / "anchor_24k.wav", "anchor16": a / "anchor_16k.wav", "anchor_snac": a / "anchor_snac.pt",
            "ref_text": (a / "ref_text.txt").read_text().strip(),
            "baseline24": a / "baseline_24k.wav", "baseline_snac": a / "baseline_snac.pt",
            "baseline_ref_text": (a / "baseline_ref_text.txt").read_text().strip()}


def save_cand(path: Path, audio: np.ndarray, meta: dict):
    sf.write(str(path.with_suffix(".wav")), np.clip(audio, -1, 1) if len(audio) else np.zeros(1), 24000, subtype="FLOAT")
    path.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))


def jobs_for(engine: str, mode: str, texts: dict, speakers: list[str]):
    """Yield (spk, sid, variant, k, ref_kind, text_field)."""
    ids = subset_ids(mode, texts)
    n = CFG["engines"]["n_candidates"][mode]
    svara_ok = set(CFG["lite"]["svara_subset"]) if mode == "LITE" else set(ids)
    me = "svara" if engine.startswith("svara") else ("f5tts" if engine == "english_f5" else "indicf5")
    over = CFG["engines"].get("n_candidates_override", {}).get(mode, {}).get(me, {})   # e.g. LITE svara en: 4
    for spk in speakers:
        for sid in ids:
            t = texts[sid]
            n = over.get(t["language"], CFG["engines"]["n_candidates"][mode])
            if t["engine"] != me:
                # ensemble: the non-router engine also generates N candidates ('final_alt'); rerank picks across engines
                if CFG["engines"].get("ensemble") and engine in ("svara_ft", "indicf5", "english_f5"):
                    if engine == "indicf5" and t["language"] not in CFG["engines"]["indicf5"]["languages"]:
                        continue
                    if engine == "english_f5" and t["language"] != "en":
                        continue
                    for k in range(n):
                        yield spk, sid, "final_alt", k, "anchor", "normalized"
                continue
            if engine.startswith("svara") and sid not in svara_ok:
                continue
            if engine in ("svara_ft", "indicf5"):
                for k in range(n):
                    yield spk, sid, "final", k, "anchor", "normalized"
                if not CFG.get("skip_iteration1_ablation", False):
                    yield spk, sid, "baseline", 0, "baseline", "raw"  # internal ablation: raw ref + raw text, N=1
            if engine == "svara_base":
                yield spk, sid, "base_svara", 0, "anchor", "normalized"  # fine-tune ablation, seed/temp of candidate 0


def base_svara_repo() -> str:
    sv = CFG["engines"]["svara"]
    p = Path(sv["base_repo"]).expanduser()
    return str(p) if p.exists() else sv["base_repo_hub"]


def split_clauses(text: str, max_s: float, s_per_char: float) -> list[str]:
    """Split at clause punctuation (; , . : ? !) and greedily re-merge so each chunk's expected duration (spoken
    characters x s_per_char) stays <= max_s. A single clause longer than max_s is kept whole (never split mid-clause)."""
    import re
    import guards
    import math
    import text_pipeline as tp
    raw_parts = [p.strip() for p in re.findall(r"[^;,.:?!।]+[;,.:?!।]*", text) if p.strip()]
    digit_words = {w for ws in tp.DIGIT_WORDS.values() for w in ws}
    parts = []
    for p in raw_parts:   # a comma between digit groups ("four eight two, nine one zero") is not a clause boundary
        if parts and parts[-1].endswith(",") and p.split()[0].strip(",.") in digit_words:
            parts[-1] = f"{parts[-1]} {p}"
        else:
            parts.append(p)
    if not parts:
        return [text]
    dur = lambda x: guards.char_count(x) * s_per_char
    k = max(1, math.ceil(dur(text) / max_s))
    target = dur(text) / k                       # balanced chunks: no tiny tail clause on its own
    chunks, cur = [], ""
    for p in parts:
        cand = f"{cur} {p}".strip()
        # close the chunk at the boundary closest to the target length
        if cur and len(chunks) < k - 1 and abs(dur(cur) - target) <= abs(dur(cand) - target):
            chunks.append(cur); cur = p
        else:
            cur = cand
    chunks.append(cur)
    i = 0
    while len(chunks) > 1 and i < len(chunks):   # never leave a fragment < 2.5 s on its own: merge into a neighbour
        if dur(chunks[i]) < 2.5:
            j = i - 1 if i > 0 else i + 1
            lo, hi = sorted((i, j))
            chunks[lo:hi + 1] = [f"{chunks[lo]} {chunks[hi]}"]
            i = 0
        else:
            i += 1
    return chunks


def svara_generate(eng, text, ref_tok, ref_text, *, s_per_char, split: bool, **kw):
    """Svara generation; texts expected longer than svara.split_above_s are generated clause by clause with the same
    reference prompt and joined with a short pause (the 1400-token cap is ~16.7 s; long English sentences hit it
    without EOS and came out truncated or garbled, RUN_LOG.md 2026-11-29)."""
    import guards
    sv = CFG["engines"]["svara"]
    exp = guards.char_count(text) * s_per_char
    chunks = split_clauses(text, sv["split_above_s"], s_per_char) if split and exp > sv["split_above_s"] else [text]
    if len(chunks) == 1:
        audio, codes, meta = eng.generate(text, ref_tok, ref_text, **kw)
        meta["chunks"] = 1
        return audio, codes, meta
    pause = np.zeros(int(sv["split_pause_s"] * 24000), np.float32)
    auds, codes, metas = [], [], []
    for c in chunks:
        ckw = dict(kw, max_s=min(kw["max_s"], max(2.0, 1.6 * guards.char_count(c) * s_per_char)))
        for retry in range(sv.get("chunk_eos_retries", 2) + 1):   # a chunk without EOS is incomplete: retry it alone
            a, cd, m = eng.generate(c, ref_tok, ref_text, **ckw)
            if m["hit_eos"]:
                break
            ckw = dict(ckw, seed=ckw["seed"] + 1000, repetition_penalty=min(sv["rep_penalty_max"],
                                                                           ckw["repetition_penalty"] + sv["rep_penalty_step"]))
        m["chunk_retries"] = retry
        auds += [a, pause]; codes += cd; metas.append(m)
    meta = {"prompt_tokens": metas[0]["prompt_tokens"], "new_tokens": sum(m["new_tokens"] for m in metas),
            "gen_s": round(sum(m["gen_s"] for m in metas), 2), "hit_eos": all(m["hit_eos"] for m in metas),
            "non_audio_tokens": sum(m["non_audio_tokens"] for m in metas), "max_new_tokens": metas[0]["max_new_tokens"],
            "weights": metas[0]["weights"], "chunks": len(chunks), "chunk_texts": chunks}
    return np.concatenate(auds[:-1]), codes, meta


def run_svara(stage: str, mode: str, texts: dict, speakers: list[str]):
    import torch
    import guards
    from engines import SvaraEngine
    sv = CFG["engines"]["svara"]
    repo = sv["finetuned_repo"] if stage == "svara_ft" else base_svara_repo()
    todo = [j for j in jobs_for(stage, mode, texts, speakers)]
    todo = [j for j in todo if not (cand_dir(j[0], texts[j[1]]["language"]) / f"{j[1]}__{j[2]}__c{j[3]}.json").exists()]
    log.info(f"[{stage}] {len(todo)} generations to run")
    if not todo:
        return {}
    try:
        eng = SvaraEngine(repo)
    except Exception as e:  # noqa
        log.error(f"[{stage}] Svara load FAILED: {type(e).__name__}: {e}")
        if stage == "svara_ft":
            log.error("falling back to base Svara for Final, labelled 'base model, no fine-tune'")
            eng = SvaraEngine(base_svara_repo()); repo = "base (fallback)"
        else:
            raise
    peak = 0.0
    retries = sv["loop_retries"][mode]
    for spk, sid, variant, k, ref_kind, tfield in todo:
        t = texts[sid]; lang = t["language"]; ap = anchor_paths(spk)
        text = t[tfield]
        ref_tok = torch.load(ap["anchor_snac"] if ref_kind == "anchor" else ap["baseline_snac"])["svara_prompt_tokens"].tolist()
        ref_text = ap["ref_text"] if ref_kind == "anchor" else ap["baseline_ref_text"]
        tmin, tmax = guards.duration_bounds(t["normalized"])
        exp = guards.char_count(t["normalized"]) * sv["expected_s_per_char"][guards.script_of(text)]
        max_s = min(tmax, sv["max_dur_factor"] * exp)
        rp = sv["rep_penalty_start"]
        temp = sv.get("temperatures_by_lang", {}).get(lang, sv["temperatures"])[k]
        attempts = []
        for attempt in range(retries + 1):
            audio, codes, meta = svara_generate(eng, text, ref_tok, ref_text,
                                                s_per_char=sv["expected_s_per_char"][guards.script_of(text)],
                                                split=variant != "baseline", temperature=temp, top_p=sv["top_p"],
                                                repetition_penalty=rp, seed=sv["seeds"][k], max_s=max_s)
            loop_tok, nrep = guards.token_loop(codes)
            loop_env, acf = guards.envelope_loop(audio, 24000) if len(audio) else (False, 0)
            meta.update(attempt=attempt, repetition_penalty=rp, token_loop=loop_tok, token_repeat=nrep,
                        envelope_loop=loop_env, acf=round(acf, 3), duration_s=round(len(audio) / 24000, 2))
            attempts.append(meta)
            peak = max(peak, au.peak_memory_gb())
            log.info(f"[{stage}] {spk} {sid} {variant} c{k} try{attempt} rp={rp:.2f} {meta['new_tokens']} tok "
                     f"{meta['gen_s']}s eos={meta['hit_eos']} loop={loop_tok or loop_env} dur={meta['duration_s']}s")
            if not (loop_tok or loop_env or not meta["hit_eos"]) or rp >= sv["rep_penalty_max"]:
                break
            rp = min(sv["rep_penalty_max"], rp + sv["rep_penalty_step"])
        out = cand_dir(spk, lang) / f"{sid}__{variant}__c{k}"
        save_cand(out, audio, {"engine": "svara", "repo": repo, "speaker": spk, "sid": sid, "lang": lang, "variant": variant,
                               "k": k, "ref": ref_kind, "text_used": text, "ref_text": ref_text, "snac_codes": codes,
                               "attempts": attempts, "seed": sv["seeds"][k], "temperature": temp})
    eng.close(); del eng
    au.free_memory()
    mem = {"stage": stage, "repo": repo, "device": au.device(), "dtype": "float16" if au.device() == "mps" else "bf16/fp32",
           "weights": "int8 weight-only" if au.device() == "mps" and sv.get("mps_int8_weights") else "same as dtype",
           "peak_memory_gb": round(peak, 2)}
    _merge_json(REP / "engine_memory.json", stage, mem)
    return mem


def _sha256_file(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def midterm_baseline_jobs(mode: str, texts: dict, speakers: list[str]) -> list[tuple[str, str]]:
    """One Svara-only baseline output for every speaker × selected target item, independent of engine routing."""
    return [(spk, sid) for spk in speakers for sid in subset_ids(mode, texts)]


def run_midterm_baseline(mode: str, texts: dict, speakers: list[str]):
    """Generate one mid-term-style Svara-4k output per cell, without ensemble or text normalization.

    Uses the lightly processed baseline reference export (trim/resample, no curated anchor/enhancement/normalization)
    and the raw sentence text. This stage is opt-in and never changes `outputs/final` or ensemble selections.
    """
    import torch
    import guards
    from engines import SvaraEngine

    sv = CFG["engines"]["svara"]
    bc = sv.get("midterm_baseline", {})
    if not bc.get("enabled", False):
        raise RuntimeError("midterm baseline stage is disabled in config.yaml")
    repo = sv["finetuned_repo"]  # no fallback: the baseline is specifically the submitted Svara 4k model
    rev = CFG.get("model_revisions", {}).get(repo)
    raw_field = bc.get("text_field", "raw")
    ref_field = bc.get("reference_field", "baseline")
    todo = midterm_baseline_jobs(mode, texts, speakers)
    ref_hashes: dict[str, str] = {}
    tasks = []
    for spk, sid in todo:
        t = texts[sid]
        ap = anchor_paths(spk)
        ref_wav = ap["baseline24"] if ref_field == "baseline" else ap["anchor24"]
        ref_tokens_path = ap["baseline_snac"] if ref_field == "baseline" else ap["anchor_snac"]
        ref_text = ap["baseline_ref_text"] if ref_field == "baseline" else ap["ref_text"]
        if raw_field not in t:
            raise KeyError(f"text record {sid!r} has no configured field {raw_field!r}")
        raw_text = t[raw_field]
        dest = ROOT / CFG["paths"]["midterm_baseline"] / spk / f"{sid}.wav"
        sidecar = dest.with_suffix(".json")
        if str(ref_wav) not in ref_hashes:
            ref_hashes[str(ref_wav)] = _sha256_file(ref_wav)
        identity = {"model": repo, "revision": rev, "reference_sha256": ref_hashes[str(ref_wav)],
                    "reference_transcript": ref_text, "text": raw_text, "sampling": bc,
                    "runtime_mode": mode}
        fingerprint = __import__("hashlib").sha256(
            json.dumps(identity, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
        existing = None
        if dest.is_file() and sidecar.is_file():
            try:
                existing = json.loads(sidecar.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                existing = None
        reusable = bool(existing and existing.get("fingerprint") == fingerprint and
                        existing.get("complete_eos") and dest.is_file())
        tasks.append((spk, sid, t, ref_wav, ref_tokens_path, ref_text, raw_text, dest, sidecar, fingerprint, reusable))
    missing = [x for x in tasks if not x[-1]]
    log.info("[midterm_baseline] %d new or stale outputs; %d resumable outputs", len(missing), len(tasks)-len(missing))
    if not missing:
        return {"stage": "midterm_baseline", "generated": 0, "reused": len(tasks), "repo": repo}

    eng = SvaraEngine(repo)
    peak = 0.0
    try:
        for spk, sid, t, ref_wav, ref_tokens_path, ref_text, raw_text, dest, sidecar, fingerprint, _ in missing:
            codes_obj = torch.load(ref_tokens_path, map_location="cpu", weights_only=False)
            token_obj = codes_obj["svara_prompt_tokens"]
            ref_tokens = token_obj.tolist() if hasattr(token_obj, "tolist") else list(token_obj)
            script = guards.script_of(raw_text)
            rate = sv["expected_s_per_char"][script]
            expected = guards.char_count(raw_text) * rate
            _, max_dur = guards.duration_bounds(raw_text)
            max_s = min(max_dur, sv["max_dur_factor"] * max(0.8, expected))
            temp = float(bc["temperature"])
            top_p = float(bc["top_p"])
            rp = float(sv["rep_penalty_start"])
            seed = int(bc["seed"])
            attempts = []
            for retry in range(int(bc["max_eos_retries"]) + 1):
                audio, snac_codes, gen = svara_generate(
                    eng, raw_text, ref_tokens, ref_text, s_per_char=rate,
                    split=bool(bc["split_long_texts"]), temperature=temp, top_p=top_p,
                    repetition_penalty=rp, seed=seed, max_s=max_s)
                attempts.append({**gen, "retry": retry, "seed": seed, "repetition_penalty": rp})
                peak = max(peak, au.peak_memory_gb())
                if gen.get("hit_eos"):
                    break
                seed += 1000
                rp = min(float(sv["rep_penalty_max"]), rp + float(sv["rep_penalty_step"]))
            dest.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(dest), np.clip(audio, -1, 1) if len(audio) else np.zeros(1), 24000, subtype="PCM_16")
            meta = {"system": "midterm_svara4k", "engine": "svara", "repo": repo, "revision": rev,
                    "speaker": spk, "sid": sid, "language": t["language"], "reference_wav": str(ref_wav),
                    "reference_kind": ref_field, "reference_transcript": ref_text, "text_field": raw_field,
                    "text_used": raw_text, "fingerprint": fingerprint, "attempts": attempts,
                    "complete_eos": bool(attempts[-1].get("hit_eos")), "duration_s": len(audio) / 24000,
                    "sampling_config": bc}
            sidecar.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
            log.info("[midterm_baseline] %s %s seed=%s eos=%s duration=%.2fs",
                     spk, sid, attempts[-1]["seed"], meta["complete_eos"], meta["duration_s"])
            if not meta["complete_eos"]:
                raise RuntimeError(f"{spk}/{sid}: baseline did not reach EOS after configured retries; output retained "
                                   "for diagnosis but is not eligible for a locked submission")
    finally:
        eng.close()
        del eng
        au.free_memory()
    mem = {"stage": "midterm_baseline", "repo": repo, "revision": rev, "device": au.device(),
           "peak_memory_gb": round(peak, 2), "generated": len(missing), "reused": len(tasks)-len(missing)}
    REP.mkdir(parents=True, exist_ok=True)
    _merge_json(REP / "engine_memory.json", "midterm_baseline", mem)
    return mem


def run_indicf5(mode: str, texts: dict, speakers: list[str]):
    from engines import IndicF5Engine
    todo = [j for j in jobs_for("indicf5", mode, texts, speakers)]
    todo = [j for j in todo if not (cand_dir(j[0], texts[j[1]]["language"]) / f"{j[1]}__{j[2]}__c{j[3]}.json").exists()]
    log.info(f"[indicf5] {len(todo)} generations to run")
    if not todo:
        return {}
    eng = IndicF5Engine()
    peak = 0.0
    seeds = CFG["engines"]["indicf5"]["seeds"]
    for spk, sid, variant, k, ref_kind, tfield in todo:
        t = texts[sid]; ap = anchor_paths(spk)
        wav = ap["anchor24"] if ref_kind == "anchor" else ap["baseline24"]
        rt = ap["ref_text"] if ref_kind == "anchor" else ap["baseline_ref_text"]
        audio, _, meta = eng.generate(t[tfield], wav, rt, seed=seeds[k])
        peak = max(peak, au.peak_memory_gb())
        log.info(f"[indicf5] {spk} {sid} {variant} c{k} {meta['gen_s']}s dur={len(audio) / 24000:.2f}s")
        save_cand(cand_dir(spk, t["language"]) / f"{sid}__{variant}__c{k}", audio,
                  {"engine": "indicf5", "repo": eng.repo, "speaker": spk, "sid": sid, "lang": t["language"],
                   "variant": variant, "k": k, "ref": ref_kind, "text_used": t[tfield], "ref_text": rt, "seed": seeds[k], **meta})
    eng.close(); del eng
    au.free_memory()
    mem = {"stage": "indicf5", "device": au.device(), "peak_memory_gb": round(peak, 2)}
    _merge_json(REP / "engine_memory.json", "indicf5", mem)
    return mem


def run_english_f5(mode: str, texts: dict, speakers: list[str]):
    """English-only F5-TTS candidate branch; IndicF5 is not an English synthesizer."""
    from engines import EnglishF5Engine
    todo = [j for j in jobs_for("english_f5", mode, texts, speakers)]
    todo = [j for j in todo if not (cand_dir(j[0], "en") / f"{j[1]}__{j[2]}__c{j[3]}.json").exists()]
    log.info("[english_f5] %d generations to run", len(todo))
    if not todo:
        return {}
    eng = EnglishF5Engine()
    peak = 0.0
    seeds = CFG["engines"]["english_f5"]["seeds"]
    for spk, sid, variant, k, ref_kind, tfield in todo:
        t = texts[sid]; ap = anchor_paths(spk)
        audio, _, meta = eng.generate(t[tfield], str(ap["anchor24"]), ap["ref_text"], seed=seeds[k])
        peak = max(peak, au.peak_memory_gb())
        log.info("[english_f5] %s %s %s c%d %.1fs dur=%.2fs", spk, sid, variant, k, meta["gen_s"], len(audio)/24000)
        save_cand(cand_dir(spk, "en") / f"{sid}__{variant}__c{k}", audio,
                  {"engine":"english_f5", "repo":eng.repo, "revision":eng.revision, "speaker":spk,
                   "sid":sid, "lang":"en", "variant":variant, "k":k, "ref":"anchor",
                   "text_used":t[tfield], "ref_text":ap["ref_text"], "seed":seeds[k], **meta})
    eng.close(); del eng
    au.free_memory()
    mem = {"stage":"english_f5", "repo":CFG["engines"]["english_f5"]["repo"], "device":au.device(),
           "peak_memory_gb":round(peak, 2)}
    _merge_json(REP / "engine_memory.json", "english_f5", mem)
    return mem


def _merge_json(path: Path, key: str, val):
    d = json.loads(path.read_text()) if path.exists() else {}
    d[key] = val
    path.write_text(json.dumps(d, indent=2))


def run_rerank(mode: str, texts: dict, speakers: list[str], only: set | None = None):
    """Guards on every candidate, Best-of-N on the 'final' survivors, copy the winner to outputs/final.
    only={(speaker, sid), ...} re-ranks just those cells and merges them into the existing result files."""
    import pandas as pd
    import guards
    import rerank
    asr_model = CFG["rerank"]["asr_model_gpu"] if au.device() in ("cuda", "mps") else CFG["rerank"]["asr_model_cpu"]
    # MMS-1B CTC confidence for Maithili L_ASR. Never executed in the local run (3.9 GB, 8 GB Mac) -> off by default;
    # enable in config.yaml on a GPU after a one-sentence smoke test.
    use_mms = bool(CFG["rerank"].get("use_mms_for_maithili", False))
    guard_rows, score_rows, selections = [], [], []
    for spk in speakers:
        ap = anchor_paths(spk)
        a16, _ = au.load_mono(ap["anchor16"])
        for sid in subset_ids(mode, texts):
            if only is not None and (spk, sid) not in only:
                continue
            t = texts[sid]; d = cand_dir(spk, t["language"])
            metas = sorted(d.glob(f"{sid}__*.json"))
            if not metas:
                selections.append({"speaker": spk, "sid": sid, "lang": t["language"], "engine": t["engine"],
                                   "status": "NOT EXECUTED (no candidates; see stage status)"})
                continue
            finals = []
            for mp in metas:
                m = json.loads(mp.read_text())
                y, sr = au.load_mono(mp.with_suffix(".wav"))
                g, y_norm = guards.check(y, sr, t["normalized"], m.get("snac_codes"))
                g.metrics["expected_s"] = round(guards.char_count(t["normalized"]) *
                                                CFG["engines"]["svara"]["expected_s_per_char"][guards.script_of(t["normalized"])], 2)
                g.metrics["unsupported_script"] = (m.get("engine") == "indicf5" and guards.script_of(t["normalized"]) == "latin")
                last = (m.get("attempts") or [{}])[-1]
                if CFG["rerank"].get("reject_svara_no_eos") and m.get("engine") == "svara" and last.get("hit_eos") is False:
                    g.passed = False   # generation stopped at the length limit: the sentence is incomplete (user listening)
                    g.reasons.append("no_eos (cut at the length limit; incomplete)")
                au.write_pcm16(mp.with_name(mp.stem + "_norm.wav"), y_norm, 24000)
                guard_rows.append({"speaker": spk, "sid": sid, "variant": m["variant"], "k": m["k"], "engine": m["engine"],
                                   "passed": g.passed, "reasons": "; ".join(g.reasons), **g.metrics})
                if m["variant"] in ("final", "final_alt"):
                    finals.append((m, g, y_norm, mp))
            if not finals:
                continue
            surv = guards.select_survivors([f[1] for f in finals])
            cid = lambda fm: f"{sid}__{fm[0]['variant']}__c{fm[0]['k']}"
            cands = [{"id": cid(finals[i]), "audio24": finals[i][2]} for i in surv]
            rows = rerank.score_candidates(cands, t["normalized"], t["language"], a16, asr_model, use_mms=use_mms)
            eng_of = {cid(fm): fm[0]["engine"] for fm in finals}
            for r in rows:
                r.update(speaker=spk, sid=sid, lang=t["language"], engine=t["engine"], cand_engine=eng_of[r["candidate"]],
                         n_survivors=len(surv), n_candidates=len(finals))
            score_rows += rows
            best = next(r for r in rows if r["selected"])
            src = next(fm for fm in finals if cid(fm) == best["candidate"])[3]
            # single-engine ablation: best candidate of the router engine alone (by the same pooled L_rerank)
            prim = [r for r in rows if r["cand_engine"] == t["engine"]]
            pbest = min(prim, key=lambda r: r["L_rerank"]) if prim else None
            psrc = next(fm for fm in finals if cid(fm) == pbest["candidate"])[3] if pbest else None
            if pbest is None:   # no router-engine survivor in the pool: what that engine alone would ship (its own fallback)
                own = [fm for fm in finals if fm[0]["engine"] == t["engine"]]
                if own:
                    fb = own[guards.select_survivors([fm[1] for fm in own])[0]]
                    pbest, psrc = {"candidate": cid(fb)}, fb[3]
            dst = ROOT / CFG["paths"]["final"] / spk / f"{sid}.wav"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(src.with_name(src.stem + "_norm.wav"), dst)
            selections.append({"speaker": spk, "sid": sid, "lang": t["language"], "engine": t["engine"],
                               "selected": best["candidate"], "selected_engine": best["cand_engine"],
                               "L_rerank": best["L_rerank"], "final_wav": str(dst.relative_to(ROOT)),
                               "single_engine_candidate": pbest["candidate"] if pbest else None,
                               "single_engine_wav": str(psrc.with_name(psrc.stem + "_norm.wav").relative_to(ROOT)) if psrc else None,
                               "guard_failed_all": len(surv) == 1 and not finals[surv[0]][1].passed, "status": "EXECUTED"})
            log.info(f"[rerank] {spk} {sid}: picked {best['candidate']} [{best['cand_engine']}] (L={best['L_rerank']})")
            if only is not None:   # merge mode: checkpoint after every cell so a stalled process loses nothing
                _write_rerank(guard_rows, score_rows, selections, only & {(x["speaker"], x["sid"]) for x in selections})
                only = only - {(spk, sid)}
                guard_rows, score_rows, selections = [], [], []
            au.free_memory()   # release MPS cache between sentences (rerun at 11:16 swapped to 4.7 GB; RUN_LOG.md)
    au.release_whisper()
    _write_rerank(guard_rows, score_rows, selections, only)


def _write_rerank(guard_rows, score_rows, selections, only):
    import pandas as pd
    g_new, s_new = pd.DataFrame(guard_rows), pd.DataFrame(score_rows)
    if only is not None:          # merge: keep every other cell's rows, replace the re-ranked cells
        keep = lambda df: df[~df.apply(lambda r: (r.speaker, r.sid) in only, axis=1)] if len(df) else df
        g_new = pd.concat([keep(pd.read_csv(REP / "guard_results.csv")), g_new], ignore_index=True)
        s_new = pd.concat([keep(pd.read_csv(REP / "rerank_scores.csv")), s_new], ignore_index=True)
        new_sel = {(x["speaker"], x["sid"]): x for x in selections}
        selections = [new_sel.get((x["speaker"], x["sid"]), x)
                      for x in json.loads((REP / "selections.json").read_text())]
    g_new.to_csv(REP / "guard_results.csv", index=False)
    s_new.to_csv(REP / "rerank_scores.csv", index=False)
    (REP / "selections.json").write_text(json.dumps(selections, ensure_ascii=False, indent=1))


def rescore_rerank():
    """Re-select every cell from the raw terms already in rerank_scores.csv under the current rerank.normalization
    (no audio is re-measured), then update selections.json and outputs/final. Used after the 2026-11-25 switch from
    per-sentence min-max to fixed-scale normalization (RUN_LOG.md)."""
    import pandas as pd
    import rerank
    df = pd.read_csv(REP / "rerank_scores.csv")
    sel = json.loads((REP / "selections.json").read_text())
    by_cell = {(x["speaker"], x["sid"]): x for x in sel}
    out = []
    for (spk, sid), g in df.groupby(["speaker", "sid"], sort=False):
        rows = rerank.rescore(g.to_dict("records"))
        out += rows
        x = by_cell.get((spk, sid))
        if not x or x.get("status") != "EXECUTED":
            continue
        best = next(r for r in rows if r["selected"])
        d = cand_dir(spk, x["lang"])
        x.update(selected=best["candidate"], selected_engine=best["cand_engine"], L_rerank=best["L_rerank"])
        shutil.copy(d / f"{best['candidate']}_norm.wav", ROOT / x["final_wav"])
        prim = [r for r in rows if r["cand_engine"] == x["engine"]]
        if prim:   # otherwise keep the router engine's own guard fallback recorded by run_rerank
            pb = min(prim, key=lambda r: r["L_rerank"])
            x.update(single_engine_candidate=pb["candidate"],
                     single_engine_wav=str((d / f"{pb['candidate']}_norm.wav").relative_to(ROOT)))
        log.info(f"[rescore] {spk} {sid}: {best['candidate']} [{best['cand_engine']}] L={best['L_rerank']}")
    pd.DataFrame(out).to_csv(REP / "rerank_scores.csv", index=False)
    (REP / "selections.json").write_text(json.dumps(sel, ensure_ascii=False, indent=1))


def custom_sentences(a) -> list[dict] | None:
    """--sentences-file / --text -> [{'id', 'language', 'text'}], or None for the built-in test sentences."""
    import csv
    langs = ("hi", "en", "ta", "mai")
    rows = []
    if a.sentences_file:
        with open(a.sentences_file, newline="", encoding="utf-8") as fh:
            for i, r in enumerate(csv.DictReader(fh)):
                lang = (r.get("language") or a.text_lang or "").strip()
                if lang not in langs:
                    raise SystemExit(f"{a.sentences_file} row {i + 1}: language {lang!r} not in {langs} "
                                     "(add a language column or pass --text-lang)")
                rows.append({"id": (r.get("sentence_id") or f"s{i:03d}").strip(), "language": lang, "text": r["text"].strip()})
    if a.text:
        if a.text_lang not in langs:
            raise SystemExit(f"--text needs --text-lang in {langs}")
        rows += [{"id": f"custom_{i:02d}", "language": a.text_lang, "text": t} for i, t in enumerate(a.text)]
    return rows or None


def main():
    setup_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", nargs="+", required=True)
    ap.add_argument("--mode", default="auto", choices=["auto", "FULL", "LITE", "OFFLINE", "full", "lite", "offline"])
    ap.add_argument("--n", type=int, default=None, help="override candidates per sentence")
    ap.add_argument("--skip-iteration1-ablation", action="store_true",
                    help="skip the internal raw-reference ablation; used by official paired runs with a separate baseline")
    ap.add_argument("--subset", nargs="*", default=None, help="override sentence ids")
    ap.add_argument("--stages", nargs="*", default=STAGES)
    ap.add_argument("--ref-lang", nargs="+", default=None,
                    help="enrollment language per --refs file (hi/en/ta); default: from the filename suffix, e.g. name_en.wav")
    ap.add_argument("--sentences-file", default=None,
                    help="CSV with columns sentence_id,text[,language] (PS inputs/sentences.csv format); replaces the "
                         "built-in test sentences")
    ap.add_argument("--text", nargs="+", default=None, help="one or more sentences to synthesise (needs --text-lang)")
    ap.add_argument("--text-lang", default=None, help="language of --text / of a sentences file without a language "
                                                      "column: hi, en, ta or mai")
    ap.add_argument("--out", default=None, help="output folder for this run (default: outputs/)")
    ap.add_argument("--eval-only", nargs="+", default=None, metavar="SPK:SID",
                    help="evaluate only these cells and merge into the existing evaluation tables")
    ap.add_argument("--rescore", action="store_true",
                    help="rerank stage: re-select from the stored rerank_scores.csv raw terms (no re-measurement)")
    ap.add_argument("--rerank-only", nargs="+", default=None, metavar="SPK:SID",
                    help="re-rank only these cells (e.g. spk2_en:mai_07) and merge into the existing rerank files")
    a = ap.parse_args()
    if a.ref_lang and len(a.ref_lang) != len(a.refs):
        ap.error("--ref-lang needs one language per --refs file")
    for r in a.refs:
        if not Path(r).exists():
            ap.error(f"reference not found: {r}")
    REP.mkdir(parents=True, exist_ok=True)
    speakers = [Path(r).stem for r in a.refs]
    status = json.loads((REP / "stage_status.json").read_text()) if (REP / "stage_status.json").exists() else {}

    def mark(stage, s):
        status[stage] = s
        (REP / "stage_status.json").write_text(json.dumps(status, indent=2))

    if "probe" in a.stages:
        import env_probe
        info = env_probe.probe(); (REP / "env.json").write_text(json.dumps(info, indent=2)); mark("probe", "EXECUTED")
    mode = resolve_mode(a.mode)
    if a.n:
        CFG["engines"]["n_candidates"][mode] = a.n
    CFG["skip_iteration1_ablation"] = a.skip_iteration1_ablation
    if a.subset:
        CFG["lite"]["subset"] = a.subset
    log.info(f"EXECUTION MODE: {mode}")
    custom = custom_sentences(a)
    if custom is not None:
        import text_pipeline
        (REP / "test_sentences.json").write_text(json.dumps(custom, ensure_ascii=False, indent=1))
        text_pipeline.run(REP / "normalized_text.json", rows=custom); mark("text", f"EXECUTED (custom: {len(custom)} sentences)")
        ids = [r["id"] for r in custom]
        CFG["lite"]["subset"] = ids; CFG["lite"]["svara_subset"] = ids     # every custom sentence, both engines
    elif "text" in a.stages:
        import sentences, text_pipeline
        sentences.build(REP / "test_sentences.json"); text_pipeline.run(REP / "normalized_text.json"); mark("text", "EXECUTED")
    texts = load_texts()
    if "preprocess" in a.stages:
        import preprocess_pipeline as pp
        pp.run_speakers(a.refs, mode, skip_existing=True, langs=a.ref_lang)
        mark("preprocess", "EXECUTED")
    if mode == "OFFLINE":
        for s in ("svara_ft", "svara_base", "indicf5", "rerank", "evaluate"):
            mark(s, "NOT EXECUTED - OFFLINE mode")
        if "midterm_baseline" in a.stages:
            mark("midterm_baseline", "NOT EXECUTED - OFFLINE mode")
        return
    for stage in ("svara_ft", "svara_base", "indicf5", "english_f5"):
        if stage in a.stages:
            t0 = time.time()
            try:
                if stage.startswith("svara"):
                    run_svara(stage, mode, texts, speakers)
                elif stage == "indicf5":
                    run_indicf5(mode, texts, speakers)
                else:
                    run_english_f5(mode, texts, speakers)
                mark(stage, f"EXECUTED ({time.time() - t0:.0f}s)")
            except Exception as e:  # noqa
                log.exception(f"{stage} failed")
                mark(stage, f"NOT EXECUTED - {type(e).__name__}: {str(e)[:200]}")
    if "midterm_baseline" in a.stages:
        t0 = time.time()
        try:
            result = run_midterm_baseline(mode, texts, speakers)
            mark("midterm_baseline", f"EXECUTED ({time.time() - t0:.0f}s; {result.get('generated', 0)} new, "
                                     f"{result.get('reused', 0)} reused)")
        except Exception as e:  # noqa
            log.exception("midterm_baseline failed")
            mark("midterm_baseline", f"NOT EXECUTED - {type(e).__name__}: {str(e)[:200]}")
    def _evaluate():
        import evaluate
        evaluate.run(mode, texts, speakers,
                     {tuple(x.split(":")) for x in a.eval_only} if a.eval_only else None)

    def _report():
        import report
        report.write(mode)

    for stage, fn in (("rerank", lambda: rescore_rerank() if a.rescore else run_rerank(mode, texts, speakers,
                                                     {tuple(x.split(":")) for x in a.rerank_only} if a.rerank_only else None)), ("evaluate", _evaluate), ("report", _report)):
        if stage in a.stages:
            t0 = time.time()
            try:
                fn()
                mark(stage, f"EXECUTED ({time.time() - t0:.0f}s)")
            except Exception as e:  # noqa
                log.exception(f"{stage} failed")
                mark(stage, f"NOT EXECUTED - {type(e).__name__}: {str(e)[:200]}")
                if stage == "rerank":      # evaluate/report need the finals rerank writes
                    break


if __name__ == "__main__":
    main()
