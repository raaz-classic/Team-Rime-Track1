"""Turn features into the three criterion scores and predicted_word.

score(criterion) = 3 + sum_k w_k * sign_k * clip((f_k - mu_k) / sd_k, -6, 6) / sum_k w_k
with mu/sd frozen per language in the config, so a clip's score never depends on
the other clips in the batch. Only Spearman and pairwise order are scored by the
PS, so the scale is free; 3 is the reference-set average.

A feature missing for a clip (e.g. no reference audio) is left out and the
remaining weights are renormalised; if no feature is left the clip gets the
neutral 3.0 and the run report says so. A clip with no audible speech at all
(missing, unreadable, empty or silent file) gets the floor score on every
criterion and "unclear" as predicted_word, as a listener would rate it.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

CRITERIA = ("naturalness", "pronunciation", "speaker_similarity")


def load_config(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def fuse(df: pd.DataFrame, comps, norm):
    num = pd.Series(0.0, index=df.index)
    den = pd.Series(0.0, index=df.index)
    for c in comps:
        f = c["feature"]
        if f not in df:
            continue
        v = pd.to_numeric(df[f], errors="coerce")
        mu = df["lang"].map(lambda L: norm.get(L, {}).get(f, [0.0, 1.0])[0])
        sd = df["lang"].map(lambda L: norm.get(L, {}).get(f, [0.0, 1.0])[1]).clip(lower=1e-6)
        z = ((v - mu) / sd).clip(-6, 6)
        ok = z.notna()
        num[ok] += c.get("weight", 1.0) * c.get("sign", 1.0) * z[ok]
        den[ok] += c.get("weight", 1.0)
    return num / den.replace(0, np.nan), den > 0


def mp_margin(df: pd.DataFrame, cfg):
    """Weighted mean of the (optionally prior-corrected and anchor-calibrated) margins."""
    mp = cfg["minimal_pair"]
    num = pd.Series(0.0, index=df.index)
    den = pd.Series(0.0, index=df.index)
    for c in mp["components"]:
        f = c["feature"]
        if f not in df:
            continue
        v = pd.to_numeric(df[f], errors="coerce")
        if c.get("minus") and c["minus"] in df:  # word-frequency prior correction
            v = v - c.get("lambda", 1.0) * pd.to_numeric(df[c["minus"]], errors="coerce").fillna(0.0)
        if c.get("anchor") and all(a in df for a in c["anchor"]):  # TTS-anchored threshold
            aT = pd.to_numeric(df[c["anchor"][0]], errors="coerce")
            aC = pd.to_numeric(df[c["anchor"][1]], errors="coerce")
            mid, ok = (aT + aC) / 2, (aT > aC) & aT.notna() & aC.notna()
            v = v.where(~ok, v - mid)
        scale = df["lang"].map(lambda L: c.get("scale", {}).get(L, 1.0)).clip(lower=1e-6)
        z = (v / scale).clip(-6, 6)
        ok = z.notna()
        num[ok] += c.get("weight", 1.0) * z[ok]
        den[ok] += c.get("weight", 1.0)
    return num / den.replace(0, np.nan)


def predict_words(df: pd.DataFrame, cfg):
    mp = cfg["minimal_pair"]
    pred = pd.Series("", index=df.index, dtype=object)
    is_mp = df["is_mp"].astype(bool)
    if not is_mp.any():
        return pred, pd.Series(np.nan, index=df.index)
    margin = mp_margin(df, cfg)
    # listeners hear the sentence, so weak acoustic evidence resolves toward the intended word
    margin = margin.fillna(0.0) + mp.get("context_prior", 0.0)
    garbled = pd.Series(False, index=df.index)
    rule = mp.get("unclear_if_garbled")
    if rule:
        cols = [f for f in rule["features"] if f in df]
        if cols:
            garbled = df[cols].apply(pd.to_numeric, errors="coerce").mean(axis=1) > rule["gt"]
    for cid in df.index[is_mp]:
        m = margin[cid]
        if garbled[cid] or m == 0 or not np.isfinite(m):
            pred[cid] = "unclear"
        else:
            pred[cid] = df.at[cid, "target_word"] if m > 0 else df.at[cid, "contrast"]
    return pred, margin


def _tiebreak(ids):
    # tiny, deterministic, distinct per clip: the PS counts a predicted tie as wrong
    # (scores are written with 12 decimals so this survives rounding)
    return pd.Series([int.from_bytes(__import__("hashlib").sha256(str(i).encode()).digest()[:4], "big") / 2**32
                      for i in ids], index=ids) * 1e-6


FLOOR = 3.0 - 6.0  # lowest reachable fused score (every z clipped at -6)


TRANSFORMS = {None: lambda v: v, "one_minus": lambda v: 1.0 - v,
              "accuracy": lambda v: (1.0 - v).clip(lower=0.0)}  # character accuracy = max(0, 1 - CER)


def raw_scores(df: pd.DataFrame, cfg):
    """Scored-baseline mode: each criterion is one public evaluator's own output, untouched
    (e.g. UTMOS MOS, 1 - Whisper CER, WavLM cosine). No normalisation, fusion or tie-breaking.
    A clip the evaluator could not score (e.g. no reference audio) gets the criterion's
    "missing" value and is listed in the report; a clip with no audible speech gets the
    criterion's "floor" (the evaluator's lowest value), as a listener would rate it."""
    out, no_evidence = {}, {}
    for k in CRITERIA:
        spec = cfg["criteria"][k]
        f = spec["feature"]
        v = pd.to_numeric(df[f], errors="coerce") if f in df else pd.Series(np.nan, index=df.index)
        v = TRANSFORMS[spec.get("transform")](v)
        for cid in df.index[v.isna()]:
            no_evidence.setdefault(cid, []).append(k)
        out[k] = v.fillna(spec["missing"])
    return out, no_evidence


def score(df: pd.DataFrame, cfg, no_speech=()):
    preds, margin = predict_words(df, cfg)
    if cfg.get("scoring") == "raw":
        crit, no_evidence = raw_scores(df, cfg)
        for cid in no_speech:  # nothing audible: the evaluator's lowest value, and the word is unclear
            if cid in df.index:
                for k in CRITERIA:
                    crit[k][cid] = cfg["criteria"][k]["floor"]
                if df.at[cid, "is_mp"]:
                    preds[cid] = "unclear"
        rows = [{"clip_id": cid, "criterion": k, "score": round(float(crit[k][cid]), 6), "predicted_word": preds[cid]}
                for cid in df.index for k in CRITERIA]
        return pd.DataFrame(rows, columns=["clip_id", "criterion", "score", "predicted_word"]), no_evidence, margin
    no_speech = [c for c in no_speech if c in df.index]
    tb = _tiebreak(df.index)
    rows, no_evidence = [], {}
    crit = {}
    for k in CRITERIA:
        s = pd.Series(0.0, index=df.index)
        has = pd.Series(False, index=df.index)
        for L, comps in cfg["criteria"][k].items():
            idx = df.index[df["lang"] == L]
            if len(idx):
                v, h = fuse(df.loc[idx], comps, cfg["normalization"])
                s[idx], has[idx] = v.fillna(0.0), h
        for cid in df.index[~has]:
            no_evidence.setdefault(cid, []).append(k)
        crit[k] = 3.0 + s + tb
        crit[k][no_speech] = FLOOR + tb[no_speech]  # nothing audible: last on every criterion
    for cid in no_speech:
        if df.at[cid, "is_mp"]:
            preds[cid] = "unclear"
    for cid in df.index:
        for k in CRITERIA:
            rows.append({"clip_id": cid, "criterion": k, "score": round(float(crit[k][cid]), 12),
                         "predicted_word": preds[cid]})
    return pd.DataFrame(rows, columns=["clip_id", "criterion", "score", "predicted_word"]), no_evidence, margin
