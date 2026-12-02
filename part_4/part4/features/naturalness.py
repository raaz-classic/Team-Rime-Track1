"""Naturalness features.

  nat_utmos22   UTMOS22-strong (SpeechMOS)           public evaluator, used by the baseline
  nat_utmosv2   UTMOSv2, 5 folds x 3 crops, averaged  IndicJudge
  nat_f0_range  F0 range in semitones (pYIN)          IndicJudge: flat read-style prosody cue
"""
from __future__ import annotations

import numpy as np
import torch

from ..models import INDIRECT_REVISIONS, UTMOS22_HUB, UTMOSV2, rev
from ..settings import UTMOSV2_FOLDS, UTMOSV2_REPETITIONS, UTMOSV2_SEED
from .common import free_gpu, per_clip


class _PinnedLoader:
    """Wraps a transformers Auto* class so that from_pretrained uses the pinned revision.
    utmosv2 calls AutoModel/AutoFeatureExtractor.from_pretrained("facebook/wav2vec2-base") with
    no revision (floating "main"); this pins it without modifying the package."""

    def __init__(self, cls):
        self._cls = cls

    def from_pretrained(self, name, *args, **kwargs):
        if name in INDIRECT_REVISIONS:
            kwargs.setdefault("revision", INDIRECT_REVISIONS[name])
        return self._cls.from_pretrained(name, *args, **kwargs)


def _utmosv2_checkpoint(fold):
    """The fold weights at the pinned Hugging Face revision. (utmosv2's own downloader fetches
    .../resolve/main/... and only prints a failure.) Same bytes as the weights behind our results."""
    from huggingface_hub import hf_hub_download
    return hf_hub_download(UTMOSV2, f"fold{fold}_s{UTMOSV2_SEED}_best_model.pth", revision=rev(UTMOSV2))


def stage_utmos22(clips, device, errors):
    pred = torch.hub.load(UTMOS22_HUB[0], UTMOS22_HUB[1], trust_repo=True).to(device).eval()

    @torch.inference_mode()
    def one(c):
        x = torch.from_numpy(c["wav16"]).float()[None].to(device)
        return {"nat_utmos22": float(pred(x, 16000).reshape(-1)[0])}

    out = per_clip(clips, one, errors, "utmos22")
    del pred
    free_gpu()
    return out


def stage_utmosv2(clips, device, errors, folds=UTMOSV2_FOLDS, reps=UTMOSV2_REPETITIONS):
    import utmosv2
    import utmosv2.model.ssl as utmosv2_ssl
    import timm

    utmosv2_ssl.AutoModel = _PinnedLoader(utmosv2_ssl.AutoModel)
    utmosv2_ssl.AutoFeatureExtractor = _PinnedLoader(utmosv2_ssl.AutoFeatureExtractor)
    acc = {c["clip_id"]: [] for c in clips}
    for fold in folds:
        torch.manual_seed(UTMOSV2_SEED)
        # Upstream requests a floating timm initializer even though the complete
        # fold checkpoint replaces it. Build without that download, then strictly
        # load the immutable full checkpoint.
        checkpoint = _utmosv2_checkpoint(fold)
        create_model = timm.create_model

        def no_pretrained(model_name, *args, **kwargs):
            kwargs["pretrained"] = False
            return create_model(model_name, *args, **kwargs)

        timm.create_model = no_pretrained
        try:
            m = utmosv2.create_model(pretrained=False, fold=fold, seed=UTMOSV2_SEED, device=device)
        finally:
            timm.create_model = create_model
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        m.load_state_dict(state, strict=True)

        def one(c):
            torch.manual_seed(UTMOSV2_SEED)
            np.random.seed(UTMOSV2_SEED)
            s = m.predict(data=c["wav16"], sr=16000, num_repetitions=reps, device=device, verbose=False)
            acc[c["clip_id"]].append(float(np.asarray(s).reshape(-1)[0]))

        per_clip(clips, one, errors, f"utmosv2_fold{fold}")
        del m
        free_gpu()
    return {k: ({"nat_utmosv2": float(np.mean(v))} if v else {}) for k, v in acc.items()}


def f0_range_semitones(w):
    import librosa
    f0, _, _ = librosa.pyin(w, fmin=60, fmax=500, sr=16000, frame_length=1024)
    f0 = f0[np.isfinite(f0)]
    if len(f0) < 5:
        return 0.0  # no voiced speech: no pitch movement at all
    return float(np.std(12 * np.log2(f0 / np.median(f0))))


def stage_prosody(clips, device, errors):
    return per_clip(clips, lambda c: {"nat_f0_range": f0_range_semitones(c["wav16"])}, errors, "prosody")
