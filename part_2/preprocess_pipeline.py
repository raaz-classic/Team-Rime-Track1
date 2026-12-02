"""Branch 1: reference audio -> curated 10-12 s anchor + exports, per speaker.

Leak-free by construction: this module never imports the held-out evaluators (see tests/test_leakage.py).
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch

import audio_utils as au

CFG = au.CFG
P = CFG["preprocess"]
log = logging.getLogger("rime.preprocess")
ROOT = Path(__file__).parent


# ---------------------------------------------------------------- VAD
def silero_segments(y16: np.ndarray) -> list[tuple[float, float]]:
    from silero_vad import get_speech_timestamps, load_silero_vad
    v = P["vad"]
    model = load_silero_vad()
    ts = get_speech_timestamps(torch.from_numpy(y16), model, sampling_rate=16000, threshold=v["tau_on"],
                               neg_threshold=v["tau_off"], min_silence_duration_ms=v["min_silence_ms"],
                               speech_pad_ms=v["speech_pad_ms"], return_seconds=False)
    return [(t["start"] / 16000, t["end"] / 16000) for t in ts]


def energy_flatness_segments(y16: np.ndarray) -> list[tuple[float, float]]:
    """Fallback VAD: frame energy above (noise floor + margin) AND spectral flatness below max, then the same
    min-silence / pad rules as Silero."""
    v = P["vad"]
    fl = int(16000 * v["fallback_frame_ms"] / 1000)
    n = len(y16) // fl
    fr = y16[: n * fl].reshape(n, fl)
    e_db = 10 * np.log10(np.mean(fr ** 2, axis=1) + 1e-12)
    spec = np.abs(np.fft.rfft(fr * np.hanning(fl), axis=1)) + 1e-12
    flat = np.exp(np.mean(np.log(spec), axis=1)) / np.mean(spec, axis=1)
    floor = np.percentile(e_db, 10)
    speech = (e_db > floor + v["fallback_energy_db_above_floor"]) & (flat < v["fallback_flatness_max"])
    return _bool_to_segments(speech, fl / 16000, len(y16) / 16000)


def _bool_to_segments(mask, hop_s, total_s):
    v = P["vad"]
    segs, start = [], None
    for i, s in enumerate(mask):
        if s and start is None:
            start = i
        if not s and start is not None:
            segs.append([start * hop_s, i * hop_s]); start = None
    if start is not None:
        segs.append([start * hop_s, len(mask) * hop_s])
    merged = []
    for s in segs:
        if merged and s[0] - merged[-1][1] < v["min_silence_ms"] / 1000:
            merged[-1][1] = s[1]
        else:
            merged.append(s)
    pad = v["speech_pad_ms"] / 1000
    return [(max(0, a - pad), min(total_s, b + pad)) for a, b in merged]


def _longest_pause_split(y16, a, b):
    """Split [a,b] at the quietest 200 ms window in its middle 60 % (proxy for the longest internal pause)."""
    seg = y16[int(a * 16000): int(b * 16000)]
    hop, win = 160, 3200
    e = np.convolve(seg ** 2, np.ones(win) / win, mode="same")[::hop]
    lo, hi = int(len(e) * 0.2), int(len(e) * 0.8)
    k = lo + int(np.argmin(e[lo:hi]))
    t = a + k * hop / 16000
    return (a, t), (t, b)


def enforce_bounds(segs, y16):
    v = P["vad"]
    out = []
    stack = list(segs)
    while stack:  # split long
        a, b = stack.pop(0)
        if b - a > v["seg_max_s"]:
            s1, s2 = _longest_pause_split(y16, a, b)
            stack[:0] = [s1, s2]
        else:
            out.append([a, b])
    changed = True
    while changed:  # merge short with nearest neighbour if the merged span stays <= max
        changed = False
        for i, (a, b) in enumerate(out):
            if b - a >= v["seg_min_s"]:
                continue
            cands = []
            if i > 0:
                cands.append((a - out[i - 1][1], i - 1))
            if i + 1 < len(out):
                cands.append((out[i + 1][0] - b, i + 1))
            for gap, j in sorted(cands):
                lo, hi = min(out[j][0], a), max(out[j][1], b)
                if hi - lo <= v["seg_max_s"]:
                    out[min(i, j)] = [lo, hi]
                    del out[max(i, j)]
                    changed = True
                    break
            if changed:
                break
    dropped = [s for s in out if s[1] - s[0] < v["seg_min_s"]]
    kept = [s for s in out if s[1] - s[0] >= v["seg_min_s"]]
    return kept, dropped


# ---------------------------------------------------------------- enhancement
_ENH = {"available": None, "reason": ""}


def resemble_enhance(y: np.ndarray, sr: int) -> tuple[np.ndarray | None, str]:
    if _ENH["available"] is False:
        return None, _ENH["reason"]
    try:
        from resemble_enhance.enhancer.inference import enhance
    except Exception as e:  # noqa
        _ENH.update(available=False, reason=f"resemble-enhance not importable: {type(e).__name__}: {e}")
        return None, _ENH["reason"]
    e = P["enhance"]
    t0 = time.time()
    dev = au.device()
    try:
        from huggingface_hub import snapshot_download
        run_dir = Path(snapshot_download(e.get("repo", "ResembleAI/resemble-enhance"),
                                        revision=e.get("revision"),
                                        allow_patterns=["enhancer_stage2/*"])) / "enhancer_stage2"
        from resemble_enhance.enhancer.inference import load_enhancer
        load_enhancer(run_dir, dev)                        # cached; model load is excluded from the per-segment timing
        torch.manual_seed(e.get("seed", 0))               # flow-matching sampler is stochastic; seed for reproducibility
        t0 = time.time()
        out, osr = enhance(torch.from_numpy(y).float(), sr, dev, nfe=e["nfe"], solver="midpoint", lambd=e["lambd"],
                           tau=e["tau"], run_dir=run_dir)
    except Exception as ex:  # noqa
        _ENH.update(available=False, reason=f"resemble-enhance failed: {type(ex).__name__}: {ex}")
        return None, _ENH["reason"]
    dt = time.time() - t0
    _ENH["available"] = True
    seg_s = len(y) / sr
    if au.device() != "cuda" and dt > e["max_seconds_per_segment_lite"]:
        _ENH.update(available=False, reason=f"LITE: enhancement took {dt:.0f}s > {e['max_seconds_per_segment_lite']}s per segment")
    return au.resample(out.cpu().numpy(), osr, sr), f"applied ({dt:.1f}s for {seg_s:.1f}s audio)"


def release_enhancer():
    """Drop the functools.cache'd Resemble-Enhance model so its MPS/CUDA memory is free before Whisper loads."""
    try:
        from resemble_enhance.enhancer.inference import load_enhancer
        load_enhancer.cache_clear()
    except Exception:  # noqa
        pass
    au.free_memory()


# ---------------------------------------------------------------- anchor
def q_score(m):
    w = P["nisqa_gate"]["weights"]
    return w["mos"] * m["mos"] + w["noi"] * m["noi"] + w["dis"] * m["dis"] + w["col"] * m["col"]


def cut_at_pause(y, sr, max_s, search_frac=0.4):
    """Truncate to <= max_s at the quietest 40 ms frame in the last `search_frac` of the allowed span (not mid-word),
    with a 15 ms fade-out."""
    n = int(max_s * sr)
    hop = int(0.01 * sr); win = int(0.04 * sr)
    lo = int(n * (1 - search_frac))
    e = np.convolve(y[:n] ** 2, np.ones(win) / win, mode="same")
    idx = lo + int(np.argmin(e[lo:n:hop])) * hop
    out = y[:idx].copy()
    f = min(len(out), int(0.015 * sr))
    out[-f:] *= np.linspace(1, 0, f, dtype=np.float32)
    return out


def assemble_anchor(segments, sr, warnings):
    """Pick by Q (passing segments first), keep chronological order, join with 250 ms silence, 10-12 s."""
    a = P["anchor"]
    gap = np.zeros(int(sr * a["join_silence_ms"] / 1000), np.float32)
    total_avail = sum(len(s["audio"]) for s in segments) / sr + max(0, len(segments) - 1) * len(gap) / sr
    order = sorted(segments, key=lambda s: (not s["passed"], -s["Q"]))
    chosen, dur = [], 0.0
    for s in order:
        d = len(s["audio"]) / sr + (len(gap) / sr if chosen else 0)
        if dur >= a["min_s"]:
            break
        if dur + d <= a["max_s"]:
            chosen.append(dict(s)); dur += d
            if not s["passed"]:
                warnings.append(f"anchor uses non-passing segment {s['idx']} to reach {a['min_s']} s")
        else:
            room = a["max_s"] - dur - (len(gap) / sr if chosen else 0)
            if room >= 1.0 and dur < a["min_s"]:
                c = dict(s); c["audio"] = cut_at_pause(s["audio"], sr, room); c["truncated"] = True
                chosen.append(c); dur += room + (len(gap) / sr if len(chosen) > 1 else 0)
                if not s["passed"]:
                    warnings.append(f"anchor uses non-passing segment {s['idx']} (truncated)")
    if total_avail < a["min_s"]:
        warnings.append(f"total usable reference {total_avail:.2f}s < {a['min_s']}s: using all of it")
    chosen.sort(key=lambda s: s["t0"])
    parts = []
    for i, s in enumerate(chosen):
        if i:
            parts.append(gap)
        parts.append(s["audio"])
    anchor = np.concatenate(parts) if parts else np.zeros(0, np.float32)
    if len(anchor) > a["max_s"] * sr:
        anchor = anchor[: int(a["max_s"] * sr)]
    return anchor, [s["idx"] for s in chosen]


# ---------------------------------------------------------------- SNAC export
def snac_tokens(y24: np.ndarray) -> dict:
    from snac import SNAC
    sv = CFG["engines"]["svara"]
    m = SNAC.from_pretrained(sv["snac_repo"], revision=sv.get("snac_revision")).eval()
    with torch.no_grad():
        codes = m.encode(torch.from_numpy(y24).float().view(1, 1, -1))
    off = [128266 + i * 4096 for i in range(7)]
    flat = []
    for i in range(codes[0].shape[1]):
        flat += [int(codes[0][0][i]) + off[0], int(codes[1][0][2 * i]) + off[1], int(codes[2][0][4 * i]) + off[2],
                 int(codes[2][0][4 * i + 1]) + off[3], int(codes[1][0][2 * i + 1]) + off[4],
                 int(codes[2][0][4 * i + 2]) + off[5], int(codes[2][0][4 * i + 3]) + off[6]]
    del m
    return {"codes": [c.cpu() for c in codes], "svara_prompt_tokens": torch.tensor(flat, dtype=torch.long),
            "bands": 7, "frames": int(codes[0].shape[1])}


# ---------------------------------------------------------------- main per speaker
def process_speaker(path: Path, lang: str, mode: str = "LITE") -> dict:
    name = path.stem
    outdir = ROOT / CFG["paths"]["anchors"] / name
    outdir.mkdir(parents=True, exist_ok=True)
    warnings: list[str] = []
    rep: dict = {"speaker": name, "language": lang, "source": str(path), "mode": mode, "stages": {}}

    raw, sr0 = au.load_mono(path)
    rep["input"] = {"duration_s": round(len(raw) / sr0, 3), "sr": sr0, "channels": 1}
    sr = P["work_sr"]
    y = au.resample(raw, sr0, sr)
    y = au.highpass(y, sr)
    rep["stages"]["hpf"] = "EXECUTED"
    y16 = au.resample(y, sr, 16000)

    try:
        segs = silero_segments(y16); rep["stages"]["vad"] = "EXECUTED (silero)"
    except Exception as e:  # noqa
        warnings.append(f"Silero VAD failed ({e}); using energy+flatness fallback")
        segs = energy_flatness_segments(y16); rep["stages"]["vad"] = "FALLBACK (energy+flatness)"
    rep["vad_raw_segments"] = [[round(a, 3), round(b, 3)] for a, b in segs]
    segs, dropped = enforce_bounds(segs, y16)
    rep["vad_dropped_short"] = [[round(a, 3), round(b, 3)] for a, b in dropped]

    seg_rows = []
    enh_cfg = P["enhance"]
    for i, (a, b) in enumerate(segs):
        s = y[int(a * sr): int(b * sr)]
        s16 = au.resample(s, sr, 16000)
        m_raw = au.nisqa(s, sr)
        row = {"idx": i, "t0": round(a, 3), "t1": round(b, 3), "dur_s": round(b - a, 3), "nisqa_raw": m_raw,
               "enhance_applied": False, "enhance_status": "bypassed (MOS_raw >= trigger)", "ecapa_lock": None}
        chosen = s
        if m_raw["mos"] < enh_cfg["nisqa_mos_trigger"]:
            enh, status = resemble_enhance(s, sr)
            row["enhance_status"] = status
            if enh is not None:
                lock = au.ecapa_cos(s16, au.resample(enh, sr, 16000))
                row["ecapa_lock"] = round(lock, 4)
                if lock >= enh_cfg["ecapa_lock"]:
                    chosen, row["enhance_applied"] = enh, True
                else:
                    row["enhance_status"] += f"; REJECTED (ECAPA {lock:.3f} < {enh_cfg['ecapa_lock']})"
            if not row["enhance_applied"]:
                g = au.spectral_gate(s, sr)
                lock = au.ecapa_cos(s16, au.resample(g, sr, 16000))
                row["spectral_gate_ecapa"] = round(lock, 4)
                if lock >= enh_cfg["ecapa_lock"]:
                    chosen = g
                    row["enhance_status"] += f"; spectral-gate fallback used (ECAPA {lock:.3f})"
                else:
                    row["enhance_status"] += f"; spectral-gate rejected (ECAPA {lock:.3f}); raw kept"
        chosen = au.loudness_normalize(chosen, sr)
        row["lufs_after"] = round(au.lufs(chosen, sr), 2)
        row["true_peak_after"] = round(au.true_peak(chosen), 4)
        m = au.nisqa(chosen, sr)
        row["nisqa_final"] = m
        g = P["nisqa_gate"]
        row["passed"] = m["mos"] >= g["mos_min"] and m["noi"] >= g["noi_min"] and m["dis"] >= g["dis_min"]
        row["Q"] = round(q_score(m), 4)
        row["audio"] = chosen
        seg_rows.append(row)
        log.info(f"[{name}] seg{i} {a:.2f}-{b:.2f}s MOS_raw={m_raw['mos']:.2f} MOS={m['mos']:.2f} "
                 f"Noi={m['noi']:.2f} Dis={m['dis']:.2f} pass={row['passed']} {row['enhance_status']}")
    if not any(r["passed"] for r in seg_rows):
        warnings.append("WARNING: no segment passed the NISQA gate; keeping top-2 by Q")
        for r in sorted(seg_rows, key=lambda r: -r["Q"])[: P["nisqa_gate"]["fallback_top_k"]]:
            r["passed_by_fallback"] = True
    release_enhancer()
    rep["stages"]["enhance"] = ("NOT EXECUTED - " + _ENH["reason"]) if _ENH["available"] is False else (
        "EXECUTED" if _ENH["available"] else "BYPASSED (all MOS_raw >= trigger)")
    pool = [dict(r, passed=r["passed"] or r.get("passed_by_fallback", False)) for r in seg_rows]
    anchor, used = assemble_anchor(pool, sr, warnings)
    rep["anchor"] = {"segments_used": used, "duration_s": round(len(anchor) / sr, 3),
                     "lufs": round(au.lufs(anchor, sr), 2), "true_peak": round(au.true_peak(anchor), 4)}
    rep["anchor"]["nisqa"] = au.nisqa(anchor, sr)

    a24, a16 = au.resample(anchor, sr, 24000), au.resample(anchor, sr, 16000)
    au.write_pcm16(outdir / "anchor_24k.wav", a24, 24000)
    au.write_pcm16(outdir / "anchor_16k.wav", a16, 16000)
    rep["anchor"]["ecapa_vs_raw_reference"] = round(au.ecapa_cos(a16, au.resample(raw, sr0, 16000)), 4)

    # Light enrollment export for the separate mid-term Svara-4k baseline: librosa trim + naive 24 kHz resample,
    # uncurated, <= 30 s, no enhancement or loudness normalisation. This is not the selected ensemble anchor.
    import librosa
    b24 = librosa.resample(raw, orig_sr=sr0, target_sr=24000)
    b24, _ = librosa.effects.trim(b24, top_db=P["baseline"]["trim_top_db"])
    b24 = b24[: int(P["baseline"]["max_s"] * 24000)]
    au.write_pcm16(outdir / "baseline_24k.wav", b24, 24000)
    b16 = au.resample(b24, 24000, 16000)
    au.write_pcm16(outdir / "baseline_16k.wav", b16, 16000)

    # dual ASR ref_text. Only ONE Whisper model is resident at a time (8 GB unified memory: holding large-v3 and
    # medium together pushed the Mac into swap for hours and finally OOM'd - see RUN_LOG.md).
    asr = P["asr"]
    gpu = au.device() in ("cuda", "mps")
    primary = asr["whisper_gpu"] if gpu else asr["second_asr"]
    second = asr["second_asr"] if gpu else asr["whisper_cpu"]
    t1 = au.transcribe(a16, lang, primary)
    bt = au.transcribe(b16, lang, primary)
    au.release_whisper()
    t2 = au.transcribe(a16, lang, second)
    au.release_whisper()
    c = au.cer(t1, t2)
    rep["ref_text"] = {"primary_model": primary, "primary": t1, "second_model": second, "second": t2,
                       "cer_between": round(c, 4)}
    if c > asr["consensus_cer_warn"]:
        warnings.append(f"WARNING: dual-ASR CER {c:.3f} > {asr['consensus_cer_warn']} (both transcripts saved)")
    (outdir / "ref_text.txt").write_text(t1 + "\n", encoding="utf-8")
    (outdir / "ref_text_second.txt").write_text(t2 + "\n", encoding="utf-8")
    (outdir / "baseline_ref_text.txt").write_text(bt + "\n", encoding="utf-8")
    rep["stages"]["asr"] = f"EXECUTED ({primary} + {second})"
    rep["baseline"] = {"duration_s": round(len(b24) / 24000, 3), "ref_text": bt}

    tok = snac_tokens(a24)
    torch.save(tok, outdir / "anchor_snac.pt")
    rep["snac"] = {"frames": tok["frames"], "tokens": int(len(tok["svara_prompt_tokens"])), "bands": 7}
    torch.save(snac_tokens(b24), outdir / "baseline_snac.pt")
    rep["stages"]["snac"] = "EXECUTED"

    au.write_pcm16(outdir / "raw_16k.wav", au.resample(raw, sr0, 16000), 16000)

    for r in seg_rows:
        r.pop("audio")
    rep["segments"] = seg_rows
    rep["warnings"] = warnings
    (outdir / "preprocess_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2))
    return rep


SPEAKER_LANG = {"spk1_hi": "hi", "spk2_en": "en", "spk3_ta": "ta"}
REF_LANGS = ("hi", "en", "ta")          # PS Part 2 enrollment languages


def ref_language(path: Path, explicit: str | None = None) -> str:
    """Language of an enrollment clip: --ref-lang > known test speaker > filename suffix (name_hi.wav) > error.
    (Previously any unknown file silently defaulted to Hindi, which gives a wrong ref_text for e.g. an English clip.)"""
    if explicit:
        if explicit not in REF_LANGS:
            raise ValueError(f"--ref-lang {explicit!r} not in {REF_LANGS}")
        return explicit
    if path.stem in SPEAKER_LANG:
        return SPEAKER_LANG[path.stem]
    suf = path.stem.rsplit("_", 1)[-1].lower()
    if suf in REF_LANGS:
        return suf
    raise ValueError(f"cannot tell the language of {path.name}: pass --ref-lang (one of {REF_LANGS}) for each --refs file")


def run_speakers(refs, mode: str = "LITE", skip_existing: bool = False, langs: list[str] | None = None) -> list[dict]:
    """Process each speaker in its OWN subprocess. On 8 GB unified memory, models freed after one speaker were not
    returned to the OS in time and the third speaker's Whisper thrashed swap (RUN_LOG.md); a fresh process per speaker
    makes memory independent of the speaker order."""
    import subprocess
    import sys
    reps = []
    langs = langs or [None] * len(refs)
    for r, lg in zip(refs, langs):
        p = Path(r)
        lang = ref_language(p, lg)
        rp = ROOT / CFG["paths"]["anchors"] / p.stem / "preprocess_report.json"
        if not (skip_existing and rp.exists()):
            if rp.exists():
                rp.unlink()
            subprocess.run([sys.executable, str(ROOT / "preprocess_pipeline.py"), "--one", str(p), "--mode", mode,
                            "--lang", lang], check=True, cwd=ROOT)
        reps.append(json.loads(rp.read_text()))
    out = ROOT / CFG["paths"]["reports"] / "preprocess_report.json"
    out.write_text(json.dumps(reps, ensure_ascii=False, indent=2))
    return reps


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    for n in ("httpx", "httpcore", "huggingface_hub", "urllib3"):
        logging.getLogger(n).setLevel(logging.WARNING)
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", nargs="+")
    ap.add_argument("--one", help="internal: process a single speaker in this process")
    ap.add_argument("--mode", default="LITE")
    ap.add_argument("--skip-existing", action="store_true", help="reuse per-speaker reports that already exist")
    ap.add_argument("--lang", default=None, help="enrollment language of --one (hi/en/ta)")
    a = ap.parse_args()
    if a.one:
        p = Path(a.one)
        process_speaker(p, ref_language(p, a.lang), a.mode)
    else:
        run_speakers(a.refs, a.mode, a.skip_existing)
        print("saved ->", ROOT / CFG["paths"]["reports"] / "preprocess_report.json")
