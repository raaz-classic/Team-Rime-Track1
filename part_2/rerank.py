"""Leak-free Best-of-N reranker.

L_rerank = 0.40*L_ECAPA + 0.30*L_ASR + 0.20*L_NISQA + 0.10*L_prosody, argmin over the guard survivors.
  L_ECAPA   = 1 - cos(ECAPA(cand@16k), ECAPA(anchor@16k))
  L_ASR     = Whisper CER vs normalised text (Maithili: (1-w)*CER + w*(1 - MMS-1B CTC confidence), if MMS available)
  L_NISQA   = (5 - MOS) / 4
  L_prosody = pYIN F0 in log-Hz, z-normalised by the anchor's voiced-frame mean/std:
              |mean z| + |std z - 1| + 0.5*|declination slope_cand - slope_anchor|
Normalisation: each raw term is min-max normalised across the candidates of ONE sentence (a constant term
becomes 0 for every candidate), then the weighted sum is taken. Raw and normalised terms are saved.

Held-out evaluators are never imported here (enforced by tests/test_leakage_and_secrets.py).
"""
from __future__ import annotations

import logging
from functools import lru_cache

import numpy as np

import audio_utils as au

R = au.CFG["rerank"]
log = logging.getLogger("rime.rerank")
TERMS = ("ecapa", "asr", "nisqa", "prosody")


def f0_logstats(y16: np.ndarray) -> dict:
    import librosa
    f0, vflag, _ = librosa.pyin(y16, fmin=60, fmax=500, sr=16000, frame_length=1024, hop_length=160)
    f = np.log(f0[vflag & np.isfinite(f0)]) if np.any(vflag) else np.array([])
    if len(f) < 10:
        return {"mu": np.nan, "sd": np.nan, "slope": np.nan, "lf0": f}
    t = np.linspace(0, 1, len(f))
    return {"mu": float(f.mean()), "sd": float(f.std() + 1e-6), "slope": float(np.polyfit(t, f, 1)[0]), "lf0": f}


def prosody_loss(cand: dict, anchor: dict) -> float:
    if not np.isfinite(cand["mu"]) or not np.isfinite(anchor["mu"]):
        return 3.0  # unvoiced / failed pitch track -> heavy but finite penalty
    z = (cand["lf0"] - anchor["mu"]) / anchor["sd"]
    return float(abs(z.mean()) + abs(z.std() - 1) + 0.5 * abs((cand["slope"] - anchor["slope"]) / anchor["sd"]))


@lru_cache(maxsize=1)
def _mms():
    from transformers import AutoProcessor, Wav2Vec2ForCTC
    revision = au.model_revision(R["maithili_ctc_model"])
    proc = AutoProcessor.from_pretrained(R["maithili_ctc_model"], target_lang="mai", revision=revision)
    model = Wav2Vec2ForCTC.from_pretrained(R["maithili_ctc_model"], target_lang="mai",
                                           ignore_mismatched_sizes=True, revision=revision).eval()
    return proc, model


def mms_ctc_confidence(y16: np.ndarray) -> float:
    """Mean per-frame max posterior over non-blank frames (CTC confidence)."""
    import torch
    proc, model = _mms()
    with torch.no_grad():
        logits = model(**proc(y16, sampling_rate=16000, return_tensors="pt")).logits[0]
    p = logits.softmax(-1)
    best = p.max(-1)
    blank = proc.tokenizer.pad_token_id
    keep = best.indices != blank
    return float(best.values[keep].mean()) if keep.any() else 0.0


def spoken_form(hyp: str, lang: str) -> str:
    """Whisper writes numbers/IDs as digits ("OTP 482910") while the reference is the normalised spoken form
    ("ओ टी पी चार आठ ..."). Run the hypothesis through the same Branch-2 normaliser so L_ASR measures what was SAID,
    not how Whisper formats it (RUN_LOG.md: rerank CER was ~0.43 even for correct audio)."""
    try:
        import text_pipeline as tp
        return tp.normalize(hyp, lang).normalized
    except Exception:  # noqa  (never let the scorer crash on an odd hypothesis)
        return hyp


def repetition_penalty(hyp: str) -> float:
    """Bounded penalty for pathological consecutive repeated words in ASR text.

    This catches Whisper-visible loops such as 'hey hey hey hey' without treating
    ordinary repeated function words elsewhere in a sentence as a loop.
    """
    import re
    cfg = R.get("repetition_guard", {})
    if not cfg.get("enabled", True):
        return 0.0
    toks = re.findall(r"[\w']+", hyp.casefold())
    if not toks:
        return 0.0
    longest = run = 1
    for prev, cur in zip(toks, toks[1:]):
        run = run + 1 if cur == prev else 1
        longest = max(longest, run)
    excess = max(0, longest - int(cfg.get("free_repeat_tokens", 2)))
    return float(min(float(cfg.get("max_penalty", 1.0)), excess / max(1, len(toks))))


def _cached(kind: str, y: np.ndarray, fn):
    """Disk cache for the CPU-only terms (pYIN F0 stats, NISQA), keyed by a SHA-1 of the exact float32 samples, so a
    cached value is bit-for-bit the value fn(y) would return. Lets scripts/precompute_rerank_cpu.py fill it while an
    engine still runs on the GPU."""
    import hashlib
    import pickle
    from pathlib import Path
    d = Path(__file__).parent / au.CFG["paths"]["outputs"] / "cache" / "rerank_cpu"
    h = hashlib.sha1(np.ascontiguousarray(y, dtype=np.float32).tobytes()).hexdigest()
    p = d / f"{kind}_{h}.pkl"
    if p.exists():
        try:
            return pickle.loads(p.read_bytes())
        except Exception:  # noqa
            pass
    v = fn(y)
    d.mkdir(parents=True, exist_ok=True)
    p.write_bytes(pickle.dumps(v))
    return v


def minmax(v: np.ndarray) -> np.ndarray:
    lo, hi = np.nanmin(v), np.nanmax(v)
    return np.zeros_like(v) if hi - lo < 1e-12 else (v - lo) / (hi - lo)


# Fixed scales for normalization: absolute. Each raw term is mapped to [0, 1] on its own natural range, so a
# candidate's score does not depend on the other candidates of the sentence:
#   ecapa = 1 - cosine (clip 0..1); asr = CER (clip 0..1); nisqa = (5 - MOS) / 4 (clip 0..1);
#   prosody = loss / 3 (3.0 is prosody_loss's own "pitch track failed" value).
ABS_SCALE = {"ecapa": 1.0, "asr": 1.0, "nisqa": 1.0, "prosody": 3.0}


def absolute(v: np.ndarray, k: str) -> np.ndarray:
    return np.clip(np.asarray(v, float) / ABS_SCALE[k], 0.0, 1.0)


def combine(raw: dict[str, np.ndarray], weights: dict | None = None,
            normalization: str | None = None) -> tuple[np.ndarray, dict]:
    """Weighted sum of the four loss terms. 'minmax' (the original spec) rescales each term per sentence; one garbage
    candidate (e.g. a Whisper loop with CER 11) then squashes the CER gap between the others to ~0 and voice match
    decides alone. 'absolute' (default since 2026-11-25, RUN_LOG.md) uses the fixed scales above."""
    w = weights or R["weights"]
    mode = normalization or R.get("normalization", "absolute")
    f = (lambda v, k: minmax(np.asarray(v, float))) if mode == "minmax" else absolute
    norm = {k: f(raw[k], k) for k in TERMS}
    total = sum(w[k] * norm[k] for k in TERMS)
    return total, norm


def pick(total: np.ndarray, cers, lang: str) -> int:
    """argmin of L_rerank, except for languages in rerank.intelligibility_gate.langs: there a take must first be
    understood (rerank-Whisper CER <= max_whisper_cer) and only then does the weighted score choose between those
    takes. If no take passes, the takes with the lowest CER compete. Added 2026-11-30 after the A4000 FULL run, where
    the 0.40 voice weight picked voice-matching but unintelligible IndicF5 takes for 7/27 English cells (post-hoc;
    RUN_LOG.md)."""
    total = np.asarray(total, float)
    g = R.get("intelligibility_gate") or {}
    c = np.asarray([np.nan if x is None else x for x in cers], float)
    if lang not in g.get("langs", []) or np.all(np.isnan(c)):
        return int(np.argmin(total))
    c = np.where(np.isnan(c), np.inf, c)
    ok = c <= g.get("max_whisper_cer", 0.30)
    if not ok.any():
        ok = c <= c.min()
    return int(np.flatnonzero(ok)[np.argmin(total[ok])])


def rescore(rows: list[dict], normalization: str | None = None) -> list[dict]:
    """Recompute L_*_norm, L_rerank and 'selected' for one sentence's rows from their stored L_*_raw terms
    (the raw terms are what score_candidates measured; nothing is re-measured)."""
    raw = {k: np.array([r[f"L_{k}_raw"] for r in rows], float) for k in TERMS}
    total, norm = combine(raw, normalization=normalization)
    best = pick(total, [r.get("asr_gate_loss", r.get("whisper_cer")) for r in rows], rows[0].get("lang", ""))
    for i, r in enumerate(rows):
        for k in TERMS:
            r[f"L_{k}_norm"] = round(float(norm[k][i]), 4)
        r["L_rerank"] = round(float(total[i]), 4)
        r["selected"] = i == best
    return rows


def window_cosines(y16: np.ndarray, a_emb: np.ndarray) -> list[float]:
    """ECAPA cosine to the anchor on sliding windows (rerank.ecapa_window.win_s / hop_s). Utterance-level similarity
    averages a few drifting words away; the low percentile of these windows does not (2026-11-29, user listening)."""
    cw = R.get("ecapa_window", {})
    w, h = int(cw.get("win_s", 2.0) * 16000), int(cw.get("hop_s", 1.0) * 16000)
    if not cw or len(y16) < w:
        return []
    return [au.cosine(au.ecapa_embed(y16[i:i + w]), a_emb) for i in range(0, len(y16) - w + 1, h)]


def score_candidates(cands: list[dict], text: str, lang: str, anchor16: np.ndarray, asr_model: str,
                     use_mms: bool = False) -> list[dict]:
    """cands: [{'id':..., 'audio24': np.ndarray}]. Returns rows with raw/normalised terms, L_rerank and 'selected'."""
    if len(cands) == 1:   # guard fallback left one take: nothing to choose, so nothing is measured (no ASR load)
        return [{"candidate": cands[0]["id"], "ecapa_cos": np.nan, "ecapa_win_low": np.nan, "whisper_hyp": None,
                 "whisper_cer": np.nan, "mms_ctc_conf": None, "nisqa_mos": np.nan, "prosody_raw": np.nan,
                 **{f"L_{k}_{t}": np.nan for k in TERMS for t in ("raw", "norm")}, "L_rerank": 0.0, "selected": True}]
    a_emb = au.ecapa_embed(anchor16)
    a_f0 = _cached("f0", anchor16, f0_logstats)
    raw = {k: [] for k in TERMS}
    rows = []
    for c in cands:
        y16 = au.resample(c["audio24"], 24000, 16000)
        cos_whole = au.cosine(au.ecapa_embed(y16), a_emb)
        win = window_cosines(y16, a_emb)
        cw = R.get("ecapa_window", {})
        low = float(np.percentile(win, cw.get("percentile", 10))) if len(win) else cos_whole
        wl = cw.get("weight_low", 0.0)
        e = 1 - ((1 - wl) * cos_whole + wl * low)   # whole-clip match + the weakest windows (drift on single words)
        hyp = _cached(f"asr_{asr_model.split('/')[-1]}_{lang}", y16,
                      lambda y: au.transcribe(y, lang, asr_model, loop_guard=bool(R.get("whisper_loop_guard", False))))
        cer_ = au.cer(text, spoken_form(hyp, lang))
        rep_penalty = repetition_penalty(hyp)
        asr_l = min(float(R.get("repetition_guard", {}).get("max_penalty", 1.0)),
                    cer_ + rep_penalty)
        conf = None
        if lang == "mai" and use_mms:
            conf = mms_ctc_confidence(y16)
            asr_l = (1 - R["maithili_ctc_weight"]) * cer_ + R["maithili_ctc_weight"] * (1 - conf)
        q = _cached("nisqa24", c["audio24"], lambda y: au.nisqa(y, 24000))
        pr = prosody_loss(_cached("f0", y16, f0_logstats), a_f0)
        for k, v in zip(TERMS, (e, asr_l, (5 - q["mos"]) / 4, pr)):
            raw[k].append(v)
        rows.append({"candidate": c["id"], "ecapa_cos": round(cos_whole, 4), "ecapa_win_low": round(low, 4), "whisper_hyp": hyp, "whisper_cer": round(cer_, 4),
                     "asr_repetition_penalty": round(rep_penalty, 4), "asr_gate_loss": round(asr_l, 4),
                     "mms_ctc_conf": None if conf is None else round(conf, 4), "nisqa_mos": round(q["mos"], 3),
                     "prosody_raw": round(pr, 4)})
    total, norm = combine({k: np.array(v) for k, v in raw.items()})
    best = pick(total, [r["asr_gate_loss"] for r in rows], lang)
    for i, r in enumerate(rows):
        for k in TERMS:
            r[f"L_{k}_raw"] = round(float(raw[k][i]), 4)
            r[f"L_{k}_norm"] = round(float(norm[k][i]), 4)
        r["L_rerank"] = round(float(total[i]), 4)
        r["selected"] = i == best
    return rows
