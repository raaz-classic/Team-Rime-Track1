"""Shared DSP + model helpers used by Branch 1, guards and the reranker.

Held-out evaluators (WavLM-SV, IndicConformer) are deliberately NOT in this module; they live only in evaluate.py.
"""
from __future__ import annotations

import gc
import logging
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import yaml
from scipy.signal import butter, resample_poly, sosfiltfilt

CFG = yaml.safe_load((Path(__file__).parent / "config.yaml").read_text())
MODEL_REVISIONS = CFG.get("model_revisions", {})


def model_revision(repo_id: str):
    """Return the pinned Hub commit for a model ID; local filesystem paths use no revision kwarg."""
    if repo_id.startswith(("/", "./", "../", "~")) or Path(repo_id).expanduser().exists():
        return None
    return MODEL_REVISIONS.get(repo_id)
# run_all.py --out DIR sets RIME_OUT before anything imports this module: every outputs/* path moves under DIR,
# so a new voice / sentence set never overwrites another run's results.
if __import__("os").environ.get("RIME_OUT"):
    _o = Path(__import__("os").environ["RIME_OUT"])
    CFG["paths"] = {k: str(_o / Path(v).relative_to("outputs")) if v.startswith("outputs") and v != "outputs" else
                    (str(_o) if v == "outputs" else v) for k, v in CFG["paths"].items()}
log = logging.getLogger("rime")


def device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def free_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def peak_memory_gb() -> float:
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / 1e9
    if device() == "mps":
        return torch.mps.driver_allocated_memory() / 1e9
    import psutil
    return psutil.Process().memory_info().rss / 1e9


# ---------------------------------------------------------------- I/O + resampling
def load_mono(path, sr: int | None = None) -> tuple[np.ndarray, int]:
    y, s = sf.read(str(path), dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if sr and s != sr:
        y, s = resample(y, s, sr), sr
    return y.astype(np.float32), s


def resample(y: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return y.astype(np.float32)
    g = np.gcd(sr_in, sr_out)
    return resample_poly(y, sr_out // g, sr_in // g).astype(np.float32)


def write_pcm16(path, y: np.ndarray, sr: int):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(y, -1.0, 1.0), sr, subtype="PCM_16")


# ---------------------------------------------------------------- DSP
def highpass(y: np.ndarray, sr: int, fc: float | None = None, order: int | None = None) -> np.ndarray:
    fc = fc or CFG["preprocess"]["hpf_fc_hz"]
    order = order or CFG["preprocess"]["hpf_order"]
    sos = butter(order, fc, btype="highpass", fs=sr, output="sos")
    return sosfiltfilt(sos, y).astype(np.float32)


def lufs(y: np.ndarray, sr: int) -> float:
    import pyloudnorm as pyln
    return float(pyln.Meter(sr).integrated_loudness(y.astype(np.float64)))


def true_peak(y: np.ndarray, oversample: int = 4) -> float:
    return float(np.max(np.abs(resample_poly(y, oversample, 1)))) if len(y) else 0.0


def soft_limiter(y: np.ndarray, ceiling: float | None = None, knee: float | None = None) -> np.ndarray:
    """Soft-knee tanh limiter: identity below knee*ceiling, tanh compression above, never reaches the ceiling."""
    c = ceiling or CFG["preprocess"]["loudness"]["true_peak_linear"]
    k = (knee or CFG["preprocess"]["loudness"]["limiter_knee"]) * c
    a = np.abs(y)
    over = a > k
    out = y.copy()
    out[over] = np.sign(y[over]) * (k + (c - k) * np.tanh((a[over] - k) / (c - k)))
    return out.astype(np.float32)


def loudness_normalize(y: np.ndarray, sr: int, target: float | None = None) -> np.ndarray:
    """-23 LUFS integrated loudness, then soft limiter; re-gain once to compensate limiter loss, and finally make sure
    the 4x-oversampled true peak is below the ceiling."""
    target = CFG["preprocess"]["loudness"]["target_lufs"] if target is None else target
    c = CFG["preprocess"]["loudness"]["true_peak_linear"]
    if len(y) < int(0.5 * sr) or np.max(np.abs(y)) < 1e-6:
        return y
    ceil = c
    for _ in range(8):
        L = lufs(y, sr)
        if not np.isfinite(L):
            return y
        y = (y * 10 ** ((target - L) / 20)).astype(np.float32)
        y = soft_limiter(y, ceil)
        tp = true_peak(y)
        if tp > c:                      # inter-sample overshoot: tighten the sample-domain ceiling
            ceil *= (c / tp) * 0.995
        if abs(lufs(y, sr) - target) < 0.2 and tp <= c:
            break
    tp = true_peak(y)
    if tp > c:
        y = (y * (c / tp) * 0.999).astype(np.float32)
    return y


def spectral_gate(y: np.ndarray, sr: int) -> np.ndarray:
    import noisereduce as nr
    return nr.reduce_noise(y=y, sr=sr, stationary=False,
                           prop_decrease=CFG["preprocess"]["enhance"]["spectral_gate_prop_decrease"]).astype(np.float32)


# ---------------------------------------------------------------- models used upstream (NOT held-out evaluators)
@lru_cache(maxsize=1)
def ecapa_model():
    from speechbrain.inference.speaker import EncoderClassifier
    from speechbrain.utils.fetching import FetchConfig
    rev = model_revision("speechbrain/spkrec-ecapa-voxceleb")
    return EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb",
                                          savedir=str(Path("~/.cache/rime/ecapa").expanduser()),
                                          fetch_config=FetchConfig(revision=rev),
                                          run_opts={"device": "cpu"})


def ecapa_embed(y16k: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        e = ecapa_model().encode_batch(torch.from_numpy(y16k).float().unsqueeze(0)).squeeze().cpu().numpy()
    return e / (np.linalg.norm(e) + 1e-9)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def ecapa_cos(y1_16k: np.ndarray, y2_16k: np.ndarray) -> float:
    return cosine(ecapa_embed(y1_16k), ecapa_embed(y2_16k))


def nisqa(y: np.ndarray, sr: int) -> dict:
    """NISQA v2 via torchmetrics: returns MOS, Noi, Dis, Col, Loud."""
    from torchmetrics.functional.audio.nisqa import non_intrusive_speech_quality_assessment as nq
    # NISQA v2 accepts at most 1300 mel windows x hop 4 x 10 ms = 52 s. Longer audio (seen: 58-60 s IndicF5 outputs,
    # RUN_LOG.md) is split into n equal chunks of <= 40 s and the scores are duration-weighted.
    if len(y) < int(0.5 * sr):   # NISQA needs >= ~0.2 s of frames; sub-0.5 s outputs (e.g. a 0.09 s early stop)
        return {"mos": 1.0, "noi": 1.0, "dis": 1.0, "col": 1.0, "loud": 1.0, "nisqa_too_short": True}  # scale minimum
    n = max(1, math.ceil(len(y) / sr / 40.0))
    parts = np.array_split(y, n)
    vals = np.array([nq(torch.from_numpy(np.ascontiguousarray(p)).float(), sr).cpu().numpy() for p in parts])
    w = np.array([len(p) for p in parts], float)
    v = (vals * w[:, None]).sum(0) / w.sum()
    out = dict(zip(["mos", "noi", "dis", "col", "loud"], [float(x) for x in v]))
    if n > 1:
        out["nisqa_chunks"] = n
    return out


_WHISPER: dict = {}


def whisper(model_id: str):
    if model_id not in _WHISPER:
        from transformers import pipeline
        dev = device()
        rev = model_revision(model_id)
        _WHISPER[model_id] = pipeline("automatic-speech-recognition", model=model_id,
                                      revision=rev,
                                      dtype=torch.float16 if dev != "cpu" else torch.float32, device=dev)
    return _WHISPER[model_id]


def release_whisper():
    _WHISPER.clear()
    free_memory()


WHISPER_LANG = {"hi": "hindi", "en": "english", "ta": "tamil", "mai": "hindi"}  # Whisper has no Maithili


LOOP_CR = 2.4   # Whisper's own compression_ratio_threshold default (openai/whisper transcribe.py)


def compression_ratio(text: str) -> float:
    import zlib
    b = text.encode("utf-8")
    return len(b) / max(1, len(zlib.compress(b)))


def transcribe(y16k: np.ndarray, lang: str, model_id: str, loop_guard: bool = False) -> str:
    """loop_guard (reranker only): if the greedy transcript is a decoding loop (gzip compression ratio > 2.4, Whisper's
    own default), decode again with no_repeat_ngram_size=5 so one ASR failure does not score a good take as garbage.
    The evaluation keeps the plain decode (the PS measuring tool is not modified)."""
    asr = whisper(model_id)
    gk = {"language": WHISPER_LANG[lang], "task": "transcribe"}
    ts = len(y16k) > 30 * 16000
    text = asr({"raw": y16k, "sampling_rate": 16000}, generate_kwargs=gk, return_timestamps=ts)["text"].strip()
    if loop_guard and compression_ratio(text) > LOOP_CR:
        log.info(f"[asr] loop detected (cr={compression_ratio(text):.2f}); re-decoding with no_repeat_ngram_size=5")
        text = asr({"raw": y16k, "sampling_rate": 16000}, generate_kwargs={**gk, "no_repeat_ngram_size": 5},
                   return_timestamps=ts)["text"].strip()
    return text


# ---------------------------------------------------------------- text metrics
def _lev(a, b) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def text_norm(s: str) -> str:
    import re
    import unicodedata
    s = unicodedata.normalize("NFC", s.lower())
    s = re.sub(r"[^\w\sऀ-ॿ஀-௿]", " ", s)
    s = s.replace("।", " ")
    return re.sub(r"\s+", " ", s).strip()


def cer(ref: str, hyp: str) -> float:
    r, h = text_norm(ref).replace(" ", ""), text_norm(hyp).replace(" ", "")
    return _lev(r, h) / max(1, len(r))


def wer(ref: str, hyp: str) -> float:
    r, h = text_norm(ref).split(), text_norm(hyp).split()
    return _lev(r, h) / max(1, len(r))
