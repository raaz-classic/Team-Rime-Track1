"""Physical integrity guards, applied to every candidate.

Order: resample to 24 kHz -> NaN/silence -> clipping (on the raw engine output, before any gain) -> SNAC codebook
range (Svara) -> duration bounds -> cyclic loop detector (token n-gram for Svara + envelope autocorrelation for all)
-> loudness normalise to -23 LUFS for downstream scoring.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

import numpy as np

import audio_utils as au

G = au.CFG["guards"]


@dataclass
class GuardResult:
    passed: bool
    reasons: list = field(default_factory=list)
    metrics: dict = field(default_factory=dict)


def script_of(text: str) -> str:
    if re.search(r"[஀-௿]", text):
        return "tamil"
    if re.search(r"[ऀ-ॿ]", text):
        return "devanagari"
    return "latin"


def char_count(text: str) -> int:
    """Letters, digits AND combining marks (Unicode L*, N*, M*). Indic vowel signs / virama are category M, which
    `str.isalnum()` and `re` `\\W` both drop -> Devanagari/Tamil were under-counted by ~35 % (RUN_LOG.md)."""
    return sum(unicodedata.category(c)[0] in "LNM" for c in text)


def duration_bounds(text: str) -> tuple[float, float]:
    """[Tmin, Tmax] from character count of the normalised text (spaces/punctuation removed), per script."""
    chars = char_count(text)
    k = G["dur_per_char_s"][script_of(text)]
    return max(G["dur_abs_min_s"], chars * k["min"]), chars * k["max"] + G["dur_pad_s"]


def snac_range_ok(tokens: list[int] | None) -> tuple[bool, str]:
    if tokens is None:
        return True, "n/a"
    if len(tokens) == 0 or len(tokens) % 7:
        return False, f"token count {len(tokens)} not a positive multiple of 7"
    t = np.asarray(tokens).reshape(-1, 7) - np.arange(7) * G["loop"]["snac_codebook_size"]
    if t.min() < 0 or t.max() >= G["loop"]["snac_codebook_size"]:
        return False, f"codebook index out of range [{t.min()}, {t.max()}]"
    return True, "ok"


def token_loop(tokens: list[int] | None) -> tuple[bool, int]:
    """Longest run of an identical repeated block of 1..4 SNAC frames (7 tokens each)."""
    if not tokens or len(tokens) < 14:
        return False, 0
    fr = [tuple(tokens[i:i + 7]) for i in range(0, len(tokens) - 6, 7)]
    best = 0
    for p in range(1, 5):
        run = 0
        for i in range(p, len(fr)):
            run = run + 1 if fr[i] == fr[i - p] else 0
            best = max(best, run // p)
    return best > G["loop"]["max_repeat_frames"], best


def envelope_loop(y: np.ndarray, sr: int) -> tuple[bool, float]:
    """Cyclic-loop detector: normalised autocorrelation of the 100 Hz log-energy envelope. A strong peak at a lag of
    0.4-3 s means the same chunk is being repeated."""
    hop = sr // 100
    n = len(y) // hop
    if n < 300:                                      # needs >= 3 s to see a repeat
        return False, 0.0
    env = np.log(np.mean(y[: n * hop].reshape(n, hop) ** 2, axis=1) + 1e-8)
    env = (env - env.mean()) / (env.std() + 1e-9)
    ac = np.correlate(env, env, mode="full")[n - 1:] / np.arange(n, 0, -1)
    lo, hi = int(G["loop"]["acf_min_lag_s"] * 100), min(int(G["loop"]["acf_max_lag_s"] * 100), n // 2)
    if hi <= lo:
        return False, 0.0
    peak = float(np.max(ac[lo:hi]))
    return peak > G["loop"]["acf_threshold"], peak


def check(y: np.ndarray, sr: int, text: str, snac: list[int] | None = None) -> tuple[GuardResult, np.ndarray]:
    reasons, m = [], {}
    y = au.resample(np.asarray(y, np.float32), sr, G["sr"])
    sr = G["sr"]
    if not np.all(np.isfinite(y)):
        reasons.append("nan_or_inf")
        y = np.nan_to_num(y)
    rms_db = 20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-12) if len(y) else -999
    m["rms_db"] = round(float(rms_db), 2)
    if len(y) == 0 or rms_db < G["silence_rms_db"]:
        reasons.append("silence")
    clip_frac = float(np.mean(np.abs(y) >= G["clip_threshold"])) if len(y) else 0.0
    m["clip_frac"] = clip_frac
    if clip_frac > 0:
        reasons.append(f"clipping ({clip_frac:.4%} samples >= {G['clip_threshold']})")
    ok, why = snac_range_ok(snac)
    if not ok:
        reasons.append("snac_range: " + why)
    dur = len(y) / sr
    tmin, tmax = duration_bounds(text)
    m.update(duration_s=round(dur, 3), tmin=round(tmin, 2), tmax=round(tmax, 2))
    if not (tmin <= dur <= tmax):
        reasons.append(f"duration {dur:.2f}s outside [{tmin:.2f}, {tmax:.2f}]")
    tl, rep = token_loop(snac)
    el, peak = envelope_loop(y, sr)
    m.update(token_repeat_frames=rep, envelope_acf_peak=round(peak, 3))
    if tl:
        reasons.append(f"token_loop ({rep} repeated frames)")
    if el:
        reasons.append(f"envelope_loop (acf {peak:.2f})")
    m["loop"] = bool(tl or el)
    y_norm = au.loudness_normalize(y, sr) if "silence" not in reasons else y
    return GuardResult(not reasons, reasons, m), y_norm


def select_survivors(results: list[GuardResult]) -> list[int]:
    """Indices that may enter the reranker. Never drop everything: if all fail, keep the one with fewest failures
    (tie-break: no loop, then smallest clipping) and flag it."""
    ok = [i for i, r in enumerate(results) if r.passed]
    if ok:
        return ok
    # Severity, not count: silence / duration / NaN / SNAC-range / loop failures mean missing or wrong content, while
    # clipping is a few peak samples. A count-only key once kept a 2.8 s truncated clip over a full 14 s clip with
    # 0.01 % clipped samples (spk2_en mai_07, RUN_LOG.md 2026-11-24).
    # 2026-11-29 (user listening): an engine reading a script it was never trained on (IndicF5 on Latin text) gives
    # fluent-sounding babble that passes every signal check, so in this fallback it counts as a content failure; and
    # among equal failures the take whose duration is closest to the expected one wins (a 3.8 s take of a 13.5 s
    # sentence lost to a full-length one only by list order before).
    hard = lambda r: sum(not x.startswith("clipping") for x in r.reasons)
    unsup = lambda r: bool(r.metrics.get("unsupported_script"))   # wrong-script output loses to any supported take
    def dur_dev(r):
        d, e = r.metrics.get("duration_s"), r.metrics.get("expected_s")
        return abs(np.log(d / e)) if d and e else 0.0
    best = min(range(len(results)), key=lambda i: (unsup(results[i]), hard(results[i]), results[i].metrics.get("loop", False),
                                                    round(dur_dev(results[i]), 2), results[i].metrics.get("clip_frac", 0)))
    results[best].reasons.append("KEPT_DESPITE_FAILURE (all candidates failed guards)")
    return [best]
