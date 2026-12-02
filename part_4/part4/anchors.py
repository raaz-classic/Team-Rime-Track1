"""TTS anchors for minimal-pair calibration (IndicJudge only).

A model's margin d = log p(sentence with target) - log p(sentence with contrast)
is biased per word pair. We render the sentence both ways with public MMS-TTS
(fixed seeds), score those renders with the same model, and put the decision
threshold at the midpoint of the two anchor margins. Renders are cached on
disk keyed by SHA-256 of model repository/revision, language, text, seed and sample rate,
so a cached render from another model revision cannot be reused.
"""
from __future__ import annotations

import hashlib
import os

import numpy as np
import torch

from .models import MMS_TTS, rev
from .settings import ANCHOR_SEEDS as SEEDS, SAMPLE_RATE
_TTS = {}


def cache_dir():
    d = os.environ.get("PART4_ANCHOR_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "rime_part4", "anchors")
    os.makedirs(d, exist_ok=True)
    return d


def _tts(lang, device):
    if lang not in _TTS:
        from transformers import AutoTokenizer, VitsModel
        tok = AutoTokenizer.from_pretrained(MMS_TTS[lang], revision=rev(MMS_TTS[lang]))
        m = VitsModel.from_pretrained(MMS_TTS[lang], revision=rev(MMS_TTS[lang])).to(device).eval()
        _TTS[lang] = (tok, m)
    return _TTS[lang]


@torch.inference_mode()
def render(lang, text, seed, device="cuda"):
    import librosa
    import soundfile as sf
    cache_id = f"{MMS_TTS[lang]}@{rev(MMS_TTS[lang])}|{lang}|{text}|{seed}|{SAMPLE_RATE}"
    key = hashlib.sha256(cache_id.encode("utf-8")).hexdigest()[:24]
    p = os.path.join(cache_dir(), f"{key}.wav")
    if os.path.exists(p):
        return sf.read(p, dtype="float32")[0]
    tok, m = _tts(lang, device)
    torch.manual_seed(seed)
    x = tok(text, return_tensors="pt").to(device)
    w = m(**x).waveform[0].float().cpu().numpy()
    w = librosa.resample(w, orig_sr=m.config.sampling_rate, target_sr=SAMPLE_RATE).astype(np.float32)
    sf.write(p + ".tmp.wav", w, SAMPLE_RATE)
    os.replace(p + ".tmp.wav", p)
    return w


def anchor_pairs(lang, text_target, text_contrast, device="cuda"):
    """[(+1, wav) for target renders, (-1, wav) for contrast renders]."""
    out = []
    for s in SEEDS:
        out.append((+1, render(lang, text_target, s, device)))
        out.append((-1, render(lang, text_contrast, s, device)))
    return out


def free():
    _TTS.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
