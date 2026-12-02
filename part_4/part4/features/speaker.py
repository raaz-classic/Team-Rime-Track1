"""Speaker-similarity features: cosine between the clip's speaker embedding and
the reference audio's.

  spk_{m}_whole     cosine to one embedding of the whole reference (public-evaluator usage)
  spk_{m}_centroid  cosine to the centroid of 4 s windows (2 s hop) of the reference
                    (IndicJudge: steadier for long, varied references)
Models: wavlm = microsoft/wavlm-base-plus-sv (PS fixed tool), ecapa = SpeechBrain
ECAPA-TDNN, resnet293 / resnet221 = WeSpeaker (ONNX).
"""
from __future__ import annotations

import numpy as np
import torch

from ..models import ECAPA, WAVLM_SV, WESPEAKER, rev
from .common import free_gpu, per_clip


def _windows(w, win=4.0, hop=2.0, sr=16000):
    n, h = int(win * sr), int(hop * sr)
    if len(w) <= n:
        return [w]
    return [w[s: s + n] for s in range(0, len(w) - n + 1, h)]


def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / (np.linalg.norm(v) + 1e-9)


def _score(embed, clips, name, errors, centroid=True):
    refs = {}

    def one(c):
        if c["ref16"] is None:
            return {}
        k = c["ref_path"]
        if k not in refs:
            whole = _unit(embed(c["ref16"]))
            cent = _unit(np.mean([_unit(embed(w)) for w in _windows(c["ref16"])], axis=0)) if centroid else None
            refs[k] = (whole, cent)
        whole, cent = refs[k]
        e = _unit(embed(c["wav16"]))
        row = {f"spk_{name}_whole": float(e @ whole)}
        if cent is not None:
            row[f"spk_{name}_centroid"] = float(e @ cent)
        return row

    return per_clip(clips, one, errors, f"spk_{name}")


def stage_wavlm(clips, device, errors):
    from transformers import AutoFeatureExtractor, WavLMForXVector
    fe = AutoFeatureExtractor.from_pretrained(WAVLM_SV, revision=rev(WAVLM_SV))
    m = WavLMForXVector.from_pretrained(WAVLM_SV, revision=rev(WAVLM_SV)).to(device).eval()

    @torch.inference_mode()
    def embed(w):
        x = fe(w, sampling_rate=16000, return_tensors="pt").to(device)
        return m(**x).embeddings[0].float().cpu().numpy()

    out = _score(embed, clips, "wavlm", errors)
    del m
    free_gpu()
    return out


def stage_ecapa(clips, device, errors):
    import os

    from speechbrain.inference.speaker import EncoderClassifier
    save = os.path.join(os.path.expanduser("~"), ".cache", "rime_part4", "spkrec-ecapa-voxceleb")
    m = EncoderClassifier.from_hparams(ECAPA, run_opts={"device": device}, savedir=save, revision=rev(ECAPA))

    @torch.inference_mode()
    def embed(w):
        return m.encode_batch(torch.from_numpy(w).float()[None].to(device))[0, 0].cpu().numpy()

    out = _score(embed, clips, "ecapa", errors)
    del m
    free_gpu()
    return out


def stage_wespeaker(clips, device, errors, tag):
    import onnxruntime as ort
    import torchaudio
    from huggingface_hub import hf_hub_download

    repo, fn = WESPEAKER[tag]
    path = hf_hub_download(repo, fn, revision=rev(repo))
    prov = ([("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"}), "CPUExecutionProvider"]
            if device == "cuda" else ["CPUExecutionProvider"])
    sess = ort.InferenceSession(path, providers=prov)
    inp = sess.get_inputs()[0].name

    def embed(w):
        x = torch.from_numpy(w).float()[None] * (1 << 15)
        fb = torchaudio.compliance.kaldi.fbank(x, num_mel_bins=80, frame_length=25, frame_shift=10, dither=0.0,
                                               sample_frequency=16000, window_type="hamming", use_energy=False)
        fb = fb - fb.mean(0, keepdim=True)
        return sess.run(None, {inp: fb[None].numpy()})[0][0]

    return _score(embed, clips, tag, errors)
