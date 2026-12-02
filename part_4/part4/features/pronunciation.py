"""Pronunciation and minimal-pair features.

Character-CTC models (no language model, so a mispronounced word is not
silently "fixed"):  mms = MMS-1B-all (hin/tam adapters), vak = Vakyansh
wav2vec2-Indic (hi/ta). Whisper-large-v3 with the language set.

Per clip and model m:
  pr_{m}_cer          greedy transcript vs intended text (PS normalisation)
  pr_{m}_probe_ls1/4  contrastive phonological probing: mean log sigmoid(LLR / tau)
                      with LLR = log p(text|audio) - log p(foil|audio) over every
                      single-contrast foil (aspiration, retroflex/dental, length, ...)
  pr_{m}_explain      the word + contrast the audio most prefers over the intended form
  mp_{m}_d            minimal pair margin log p(sentence w/ target) - log p(sentence w/ contrast)
  mp_{m}_aT, mp_{m}_aC  the same margin on the TTS anchor renders (calibration)
Whisper: pr_whisper_cer, pr_whisper_hyp, mp_whisper_dx (audio margin),
mp_whisper_d0 (silence margin = word-frequency prior), mp_whisper_aT/aC.
"""
from __future__ import annotations

import json

import jiwer
import numpy as np

from ..anchors import anchor_pairs
from ..anchors import free as free_tts
from ..ctc import NEG, CTCScorer
from ..models import MMS_ADAPTER, MMS_ASR, VAKYANSH, rev
from ..text import normalize_text, sentence_foils, substitute_word
from .common import free_gpu, per_clip

CTC_BLANK = {"mms": None, "vak": "<s>"}  # Vakyansh (fairseq export) uses <s> as the CTC blank


def cer(ref, hyp):
    ref, hyp = normalize_text(ref), normalize_text(hyp)
    if not ref:
        return float("nan")  # nothing intended: CER undefined, not perfect
    return float(min(jiwer.cer(ref, hyp if hyp else " "), 2.0))


def _logsig(x):
    return -np.logaddexp(0, -x)


def _probe(prefix, ll0, ll_foils, foils, words):
    ok = (ll_foils > NEG / 2) & (ll0 > NEG / 2)
    if ok.sum() == 0:
        return {}, None
    idx = np.where(ok)[0]
    llr = np.clip(ll0 - ll_foils[ok], -50, 50)
    feats = {f"{prefix}_probe_ls1": float(np.mean(_logsig(llr))),
             f"{prefix}_probe_ls4": float(np.mean(_logsig(llr / 4.0)))}
    j = int(np.argmin(llr))
    foil_text, cat, wi = foils[idx[j]]
    expl = {"word": words[wi] if wi < len(words) else "", "heard_as": foil_text.split()[wi] if wi < len(foil_text.split()) else "",
            "contrast": cat, "llr": round(float(llr[j]), 3)}
    return feats, expl


def _mp_texts(c):
    return substitute_word(c["text"], c["target_word"], c["contrast"])[:2] if c["is_mp"] else None


def stage_ctc(clips, device, errors, name):
    out = {c["clip_id"]: {} for c in clips}
    for lang in ("hi", "ta"):
        sub = [c for c in clips if c["lang"] == lang]
        if not sub:
            continue
        mid = MMS_ASR if name == "mms" else VAKYANSH[lang]
        sc = CTCScorer(mid, lang, device=device, mms_lang=MMS_ADAPTER[lang] if name == "mms" else None,
                       blank_token=CTC_BLANK[name], revision=rev(mid))
        anchors = {}
        p = f"pr_{name}"

        def one(c):
            lp = sc.logprobs(c["wav16"])
            y = normalize_text(c["text"])
            row = {f"{p}_cer": cer(y, sc.greedy(lp))}
            foils = sentence_foils(c["text"], lang, salt=c["clip_id"]) if y else []
            mp = _mp_texts(c)
            texts = ([y] if y else []) + [f[0] for f in foils] + (list(mp) if mp else [])
            ll = sc.loglik(lp, texts) if texts else np.array([])
            if y and foils:
                pf, expl = _probe(p, ll[0], ll[1:1 + len(foils)], foils, y.split())
                row.update(pf)
                row[f"{p}_explain"] = json.dumps(expl, ensure_ascii=False) if expl else ""
            if mp:
                lt, lc = ll[-2], ll[-1]
                if lt > NEG / 2 and lc > NEG / 2:
                    row[f"mp_{name}_d"] = float(lt - lc)
                if mp not in anchors:
                    aT, aC = [], []
                    for lab, aw in anchor_pairs(lang, mp[0], mp[1], device=device):
                        la = sc.loglik(sc.logprobs(aw), list(mp))
                        if la[0] > NEG / 2 and la[1] > NEG / 2:
                            (aT if lab > 0 else aC).append(float(la[0] - la[1]))
                    anchors[mp] = (float(np.mean(aT)) if aT else float("nan"), float(np.mean(aC)) if aC else float("nan"))
                row[f"mp_{name}_aT"], row[f"mp_{name}_aC"] = anchors[mp]
            return row

        out.update(per_clip(sub, one, errors, f"ctc_{name}"))
        del sc
        free_tts()
        free_gpu()
    return out


def stage_whisper(clips, device, errors):
    from ..whisper import WhisperScorer

    ws = WhisperScorer(device=device, revision=rev("openai/whisper-large-v3"))
    null = ws.null_encoding()
    anchors = {}

    def one(c):
        lang, y = c["lang"], normalize_text(c["text"])
        hyp = ws.transcribe(c["wav16"], lang)
        row = {"pr_whisper_cer": cer(y, hyp), "pr_whisper_hyp": hyp}
        mp = _mp_texts(c)
        if mp:
            lx = ws.text_logprob(ws.encode(c["wav16"]), list(mp), lang)
            l0 = ws.text_logprob(null, list(mp), lang)
            row["mp_whisper_dx"], row["mp_whisper_d0"] = float(lx[0] - lx[1]), float(l0[0] - l0[1])
            key = (lang,) + tuple(mp)
            if key not in anchors:
                aT, aC = [], []
                for lab, aw in anchor_pairs(lang, mp[0], mp[1], device=device):
                    la = ws.text_logprob(ws.encode(aw), list(mp), lang)
                    (aT if lab > 0 else aC).append(float(la[0] - la[1]))
                anchors[key] = (float(np.mean(aT)), float(np.mean(aC)))
            row["mp_whisper_aT"], row["mp_whisper_aC"] = anchors[key]
        return row

    out = per_clip(clips, one, errors, "whisper")
    del ws
    free_tts()
    free_gpu()
    return out


def stage_anchors(clips, device, errors):
    """Render all TTS anchors once (disk cache) so the scoring stages only read them."""
    def one(c):
        mp = _mp_texts(c)
        if mp:
            anchor_pairs(c["lang"], mp[0], mp[1], device=device)
        return {}
    out = per_clip(clips, one, errors, "anchors")
    free_tts()
    return out
