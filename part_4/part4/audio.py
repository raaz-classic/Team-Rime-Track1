"""Robust audio loading: any common format -> 16 kHz mono float32.

A clip is never dropped. Problems are reported with a status string so the
run report can list them, and the clip still gets scored:
  ok         read normally
  missing    file not found            -> 1 s of silence is scored instead
  unreadable decoder failed            -> 1 s of silence is scored instead
  empty      zero samples              -> 1 s of silence is scored instead
  silent     readable but (near) silent
  short      under 0.5 s, zero-padded to 0.5 s (some models need a minimum length)
"""
from __future__ import annotations

import os

import numpy as np

from .settings import MAX_SECONDS_REFERENCE, MIN_SECONDS, SAMPLE_RATE

SR = SAMPLE_RATE
MIN_SAMPLES = int(SR * MIN_SECONDS)


def _decode(path: str):
    import librosa  # soundfile first, audioread/ffmpeg for mp3, m4a, ...; same loader the weights were tuned with
    w, sr = librosa.load(path, sr=None, mono=True)
    return w.astype(np.float32), sr


def load_audio(path: str, max_seconds: float | None = None) -> tuple[np.ndarray, str]:
    if not path or not os.path.isfile(path):
        return np.zeros(SR, dtype=np.float32), "missing"
    try:
        w, sr = _decode(path)
    except Exception:
        return np.zeros(SR, dtype=np.float32), "unreadable"
    w = np.nan_to_num(np.asarray(w, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if w.size == 0:
        return np.zeros(SR, dtype=np.float32), "empty"
    if sr != SR:
        import librosa
        w = librosa.resample(w, orig_sr=sr, target_sr=SR, res_type="soxr_hq").astype(np.float32)
    if max_seconds:
        w = w[: int(max_seconds * SR)]
    peak = float(np.abs(w).max()) if w.size else 0.0
    if peak > 1.0:
        w = w / peak
    status = "ok"
    if peak < 1e-4:
        status = "silent"
    if w.size < MIN_SAMPLES:
        w = np.pad(w, (0, MIN_SAMPLES - w.size))
        status = "short" if status == "ok" else status
    return w.astype(np.float32), status
