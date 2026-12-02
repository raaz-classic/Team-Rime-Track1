"""Indic text utilities and phonological contrast generation.

The contrast generator is the core of the *contrastive phonological probing*
pronunciation score: for every word of the intended text we create
single-edit minimal-pair "foils" that differ by exactly one meaning-changing
contrast (aspiration, voicing, retroflex/dental place, vowel length,
nasalisation, gemination, Tamil lateral/rhotic/nasal series).  An acoustic
model then tells us, LM-free, whether the audio prefers the intended form
over each foil.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata

LANG_CODE = {"hindi": "hi", "hi": "hi", "tamil": "ta", "ta": "ta"}

_PUNCT_RE = re.compile(r"[।॥\.,!?;:\"'\(\)\[\]\{\}\-–—…“”‘’/\\|`~@#$%^&*_+=<>]")
_WS_RE = re.compile(r"\s+")


def lang_code(language: str) -> str:
    return LANG_CODE[language.strip().lower()]


def normalize_text(text: str) -> str:
    """NFC, lowercase, strip punctuation, collapse whitespace (PS CER rule)."""
    t = unicodedata.normalize("NFC", text or "")
    t = t.lower()
    t = _PUNCT_RE.sub(" ", t)
    t = "".join(ch for ch in t if unicodedata.category(ch)[0] != "P" or ch == " ")
    return _WS_RE.sub(" ", t).strip()


# ----------------------------------------------------------------------------
# Devanagari (Hindi)
# ----------------------------------------------------------------------------
HI_VIRAMA = "्"
HI_NUKTA = "़"
HI_ANUSVARA = "ं"
HI_CANDRABINDU = "ँ"
HI_CONS = set(chr(c) for c in range(0x0915, 0x093A))
HI_MATRAS = set("ािीुूृेैोौ")

# stop series: (voiceless, voiceless-aspirated, voiced, voiced-aspirated)
HI_STOP_SERIES = [
    ("क", "ख", "ग", "घ"),
    ("च", "छ", "ज", "झ"),
    ("ट", "ठ", "ड", "ढ"),
    ("त", "थ", "द", "ध"),
    ("प", "फ", "ब", "भ"),
]
# retroflex <-> dental place contrast
HI_PLACE = [("ट", "त"), ("ठ", "थ"), ("ड", "द"), ("ढ", "ध"), ("ण", "न"), ("ष", "स"), ("श", "स")]
HI_VOWEL_SIGN_PAIRS = [("ि", "ी"), ("ु", "ू"), ("े", "ै"), ("ो", "ौ")]
HI_VOWEL_INDEP_PAIRS = [("इ", "ई"), ("उ", "ऊ"), ("ए", "ऐ"), ("ओ", "औ"), ("अ", "आ")]


def _hi_char_subs() -> dict[str, list[tuple[str, str]]]:
    subs: dict[str, list[tuple[str, str]]] = {}

    def add(a, b, cat):
        subs.setdefault(a, []).append((b, cat))
        subs.setdefault(b, []).append((a, cat))

    for vl, vla, vd, vda in HI_STOP_SERIES:
        add(vl, vla, "aspiration")
        add(vd, vda, "aspiration")
        add(vl, vd, "voicing")
        add(vla, vda, "voicing")
        add(vla, vd, "aspiration+voicing")
        add(vl, vda, "aspiration+voicing")
    for a, b in HI_PLACE:
        add(a, b, "retroflex_dental")
    for a, b in HI_VOWEL_SIGN_PAIRS + HI_VOWEL_INDEP_PAIRS:
        add(a, b, "vowel_length")
    return subs


# ----------------------------------------------------------------------------
# Tamil
# ----------------------------------------------------------------------------
TA_VIRAMA = "்"  # pulli
TA_CONS = set(chr(c) for c in range(0x0B95, 0x0BBA)) & set("கஙசஞடணதநபமயரலவழளறனஜஷஸஹ")
TA_VOWEL_SIGN_PAIRS = [("ி", "ீ"), ("ு", "ூ"), ("ெ", "ே"), ("ொ", "ோ")]
TA_VOWEL_INDEP_PAIRS = [("அ", "ஆ"), ("இ", "ஈ"), ("உ", "ஊ"), ("எ", "ஏ"), ("ஒ", "ஓ")]
TA_GROUPS = [
    (("ல", "ள", "ழ"), "lateral"),
    (("ர", "ற"), "rhotic"),
    (("ண", "ன", "ந"), "nasal_place"),
    (("ட", "த"), "retroflex_dental"),
    (("ட", "ற"), "retroflex_alveolar"),
]
# nasal+stop clusters vs geminates (பந்து/பத்து, தண்டு/தட்டு)
TA_NASAL_STOP = [("ந்த", "த்த"), ("ண்ட", "ட்ட"), ("ம்ப", "ப்ப"), ("ங்க", "க்க"), ("ன்ற", "ற்ற"), ("ஞ்ச", "ச்ச")]


def _ta_char_subs() -> dict[str, list[tuple[str, str]]]:
    subs: dict[str, list[tuple[str, str]]] = {}

    def add(a, b, cat):
        subs.setdefault(a, []).append((b, cat))
        subs.setdefault(b, []).append((a, cat))

    for grp, cat in TA_GROUPS:
        for i in range(len(grp)):
            for j in range(i + 1, len(grp)):
                add(grp[i], grp[j], cat)
    for a, b in TA_VOWEL_SIGN_PAIRS + TA_VOWEL_INDEP_PAIRS:
        add(a, b, "vowel_length")
    return subs


_SUBS = {"hi": _hi_char_subs(), "ta": _ta_char_subs()}


def _word_foils(word: str, lang: str) -> list[tuple[str, str]]:
    """All single-contrast foils of one word, as (foil, category)."""
    out: list[tuple[str, str]] = []
    subs = _SUBS[lang]
    chars = list(word)
    n = len(chars)
    cons = HI_CONS if lang == "hi" else TA_CONS
    virama = HI_VIRAMA if lang == "hi" else TA_VIRAMA
    long_a = "ा" if lang == "hi" else "ா"
    vowel_signs = HI_MATRAS if lang == "hi" else set("ாிீுூெேைொோௌ")

    # 1. character substitutions
    for i, ch in enumerate(chars):
        for rep, cat in subs.get(ch, []):
            out.append(("".join(chars[:i] + [rep] + chars[i + 1:]), cat))

    # 2. inherent-a <-> long aa  (कल/काल, கல்/கால்)
    for i, ch in enumerate(chars):
        nxt = chars[i + 1] if i + 1 < n else ""
        if ch in cons and nxt not in vowel_signs and nxt != virama and nxt != HI_NUKTA:
            out.append(("".join(chars[: i + 1] + [long_a] + chars[i + 1:]), "vowel_length"))
        if ch == long_a and i > 0:
            out.append(("".join(chars[:i] + chars[i + 1:]), "vowel_length"))

    # 3. gemination / degemination  (पक्का/पका, முத்து/முது)
    for i in range(n - 2):
        if chars[i] in cons and chars[i + 1] == virama and chars[i + 2] == chars[i]:
            out.append(("".join(chars[:i] + chars[i + 2:]), "gemination"))
    for i in range(1, n - 1):
        ch = chars[i]
        if ch in cons and chars[i - 1] != virama and (i + 1 < n and chars[i + 1] != virama):
            if i - 1 >= 0 and (chars[i - 1] in vowel_signs or chars[i - 1] in cons):
                out.append(("".join(chars[:i] + [ch, virama] + chars[i:]), "gemination"))

    # 4. nasalisation (Hindi)  सांस/सास
    if lang == "hi":
        for i, ch in enumerate(chars):
            if ch in (HI_ANUSVARA, HI_CANDRABINDU):
                out.append(("".join(chars[:i] + chars[i + 1:]), "nasalisation"))
        if n and (chars[-1] in vowel_signs):
            out.append((word + HI_CANDRABINDU, "nasalisation"))
    # 5. Tamil nasal-stop vs geminate clusters
    if lang == "ta":
        for a, b in TA_NASAL_STOP:
            for x, y in ((a, b), (b, a)):
                k = word.find(x)
                while k >= 0:
                    out.append((word[:k] + y + word[k + len(x):], "nasal_cluster_gemination"))
                    k = word.find(x, k + 1)
        # cross pairs like ற்ற <-> ட்ட, த்த <-> ட்ட
        for x, y in (("ற்ற", "ட்ட"), ("த்த", "ட்ட")):
            for a, b in ((x, y), (y, x)):
                k = word.find(a)
                if k >= 0:
                    out.append((word[:k] + b + word[k + len(a):], "geminate_place"))

    seen, uniq = {word}, []
    for f, c in out:
        f = unicodedata.normalize("NFC", f)
        if f and f not in seen:
            seen.add(f)
            uniq.append((f, c))
    return uniq


def sentence_foils(text: str, lang: str, max_foils: int = 64, salt: str = "") -> list[tuple[str, str, int]]:
    """Single-contrast foils of the whole sentence: (foil_text, category, word_index).

    Deterministic sub-sampling (SHA-256 ranking) keeps the count bounded.
    """
    words = normalize_text(text).split()
    cands = []
    for wi, w in enumerate(words):
        for f, cat in _word_foils(w, lang):
            foil = " ".join(words[:wi] + [f] + words[wi + 1:])
            cands.append((foil, cat, wi))
    if len(cands) > max_foils:
        cands.sort(key=lambda x: hashlib.sha256(f"{salt}|{x[0]}".encode()).hexdigest())
        cands = cands[:max_foils]
    return cands


def substitute_word(text: str, target: str, contrast: str) -> tuple[str, str, bool]:
    """Return (text_with_target, text_with_contrast, found).

    Handles inflected forms (வாலை for வால்) by matching the stem with the
    final virama / vowel sign removed.
    """
    t = normalize_text(text)
    tw, cw = normalize_text(target), normalize_text(contrast)
    words = t.split()
    for i, w in enumerate(words):
        if w == tw:
            return t, " ".join(words[:i] + [cw] + words[i + 1:]), True
    for i, w in enumerate(words):
        if tw and tw in w:
            return t, " ".join(words[:i] + [w.replace(tw, cw, 1)] + words[i + 1:]), True
    strip = "्்"
    ts, cs = tw.rstrip(strip), cw.rstrip(strip)
    for i, w in enumerate(words):
        if ts and w.startswith(ts):
            return t, " ".join(words[:i] + [cs + w[len(ts):]] + words[i + 1:]), True
    # not found: fall back to isolated words appended to the sentence context
    return tw, cw, False
