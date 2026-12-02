"""Read and validate the Part 4 input manifest.

Columns (PS input contract): clip_id, audio_path, language, text,
reference_audio_path, target_word, contrast. "Columns a criterion doesn't need
may be empty." Relative paths are resolved against the manifest's folder
(the inputs/ folder), then against the current directory.

Hard errors (the run stops before any model is loaded): no clip_id or
audio_path column, empty or duplicate clip_id. Everything else is recorded as
a per-clip issue and the clip is still scored.
"""
from __future__ import annotations

import os
import re

import pandas as pd

from .audio import MAX_SECONDS_REFERENCE, load_audio
from .text import normalize_text, substitute_word

COLUMNS = ["clip_id", "audio_path", "language", "text", "reference_audio_path", "target_word", "contrast"]
LANG_ALIASES = {"hindi": "hi", "hi": "hi", "hin": "hi", "hi-in": "hi", "हिन्दी": "hi", "हिंदी": "hi",
                "tamil": "ta", "ta": "ta", "tam": "ta", "ta-in": "ta", "தமிழ்": "ta"}
_DEVANAGARI = re.compile(r"[ऀ-ॿ]")
_TAMIL = re.compile(r"[஀-௿]")


class ManifestError(ValueError):
    pass


def _script_language(text: str):
    d, t = len(_DEVANAGARI.findall(text or "")), len(_TAMIL.findall(text or ""))
    if d == t == 0:
        return None
    return "hi" if d >= t else "ta"


def _resolve(p: str, base: str) -> str:
    p = (p or "").strip()
    if not p:
        return ""
    if os.path.isabs(p):
        return p
    for root in (base, os.getcwd()):
        q = os.path.normpath(os.path.join(root, p))
        if os.path.exists(q):
            return q
    return os.path.normpath(os.path.join(base, p))


def read_table(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    df.columns = [c.strip().lower() for c in df.columns]
    for c in ("clip_id", "audio_path"):
        if c not in df.columns:
            raise ManifestError(f"manifest has no '{c}' column (found: {list(df.columns)})")
    for c in COLUMNS:
        if c not in df.columns:
            df[c] = ""
        df[c] = df[c].map(lambda v: str(v).strip())  # kept verbatim: outputs must echo the manifest exactly
    if (df["clip_id"] == "").any():
        raise ManifestError(f"{int((df['clip_id'] == '').sum())} row(s) have an empty clip_id")
    dup = df["clip_id"][df["clip_id"].duplicated()].unique().tolist()
    if dup:
        raise ManifestError(f"duplicate clip_id values: {dup[:10]}")
    return df


def load_clips(path: str, with_audio: bool = True, only=None):
    """Returns (table, clips). Each clip is a dict with the audio already at 16 kHz.
    only: optional set of clip_ids to load (a chunk of a long run); other rows are skipped."""
    base = os.path.dirname(os.path.abspath(path))
    df = read_table(path)
    clips, cache = [], {}

    def audio(p, max_s=None):
        if p not in cache:
            cache[p] = load_audio(p, max_s) if with_audio else (None, "not_loaded")
        return cache[p]

    for r in df.to_dict("records"):
        if only is not None and r["clip_id"] not in only:
            continue
        issues = []
        lang = LANG_ALIASES.get(r["language"].lower())
        if lang is None:
            lang = _script_language(r["text"]) or "hi"
            issues.append(f"language '{r['language']}' not recognised; using '{lang}' from the text script")
        if not normalize_text(r["text"]):
            issues.append("empty text: pronunciation uses only reference-free cues")
        ap = _resolve(r["audio_path"], base)
        wav, st = audio(ap)
        if st not in ("ok", "not_loaded"):
            issues.append(f"audio {st}: {r['audio_path']}")
        rp = _resolve(r["reference_audio_path"], base)
        ref, rst = (None, "absent")
        if rp:
            ref, rst = audio(rp, MAX_SECONDS_REFERENCE)
            if rst in ("missing", "unreadable", "empty"):
                issues.append(f"reference audio {rst}: {r['reference_audio_path']}")
                ref = None
            elif rst != "ok" and rst != "not_loaded":
                issues.append(f"reference audio {rst}")
        else:
            issues.append("no reference_audio_path: speaker similarity cannot be measured for this clip")
        tw, cw = r["target_word"], r["contrast"]
        is_mp = bool(tw) and bool(cw)
        if bool(tw) != bool(cw):
            issues.append("only one of target_word / contrast given: not treated as a minimal-pair item")
        elif is_mp and normalize_text(tw) == normalize_text(cw):
            issues.append("target_word equals contrast: predicted_word will be the target")
        elif is_mp and not substitute_word(r["text"], tw, cw)[2]:
            issues.append("target_word not found in text: the two words are compared in isolation")
        clips.append({
            "clip_id": r["clip_id"], "lang": lang, "text": r["text"],
            "target_word": tw if is_mp else "", "contrast": cw if is_mp else "", "is_mp": is_mp,
            "audio_path": ap, "audio_status": st, "wav16": wav,
            "ref_path": rp if ref is not None or not with_audio else "", "ref16": ref,
            "issues": issues,
        })
    return df, clips
