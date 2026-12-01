"""
hinglish_text_utils
===================

Importable toolkit for Hinglish / Indic text processing.

Sections
--------
1. Text normalization for TTS   -> normalize_text
2. Word-level language ID       -> identify_words, normalize_label
3. Hindi transliteration        -> HindiTransliterator
4. LLM ambiguity resolution     -> resolve_hinglish_ambiguity
5. IPA -> English/Hindi/Tamil   -> ipa_to_english, ipa_to_hindi, ipa_to_tamil
6. Grapheme-to-phoneme (G2P)    -> get_phonemes, is_english, contains_hindi

Importing this module is cheap and has no side effects: no model is downloaded
or loaded until the first call that needs it (LID, Qwen, G2P, transliteration).
Sections 1 and 5 are pure Python and need no ML dependencies at all.

Example
-------
    from hinglish_text_utils import normalize_text, identify_words

    normalize_text("Pay ₹1,499 at 14:30")
    identify_words("Yeh model bahut badhiya hai for LID")
"""

import argparse
import re
import unicodedata
from dataclasses import dataclass, replace
from datetime import date

__all__ = [
    # normalization
    "normalize_text", "number_to_words", "spoken_number", "ordinal_words", "year_words",
    # LID
    "identify_words", "normalize_label", "get_lid_pipeline",
    # transliteration
    "HindiTransliterator",
    # LLM resolver
    "resolve_hinglish_ambiguity", "load_qwen",
    # IPA converters
    "parse_word", "ipa_to_english", "ipa_to_hindi", "ipa_to_tamil",
    # G2P
    "get_phonemes", "is_english", "contains_hindi", "load_g2p",
]

# ============================================================
# MODEL CONFIGURATION
# ============================================================

LID_MODEL_NAME = "PhysicsWallahAI/muril-hinglish-lid"
QWEN_MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
G2P_TOKENIZER_NAME = "google/byt5-small"
G2P_MODEL_NAME = "charsiu/g2p_multilingual_byT5_tiny_16_layers_100"

# Frozen Hugging Face commits (looked up 29 Nov 2026). Every from_pretrained call
# below passes these, so the frozen system cannot silently pick up a new upload.
# A local directory (e.g. the fine-tuned tagger) needs no revision.
REVISIONS = {
    LID_MODEL_NAME: "78c7329b9e6b713a6399d05e9cf13d7cff9c7a82",
    QWEN_MODEL_ID: "a09a35458c702b33eeacc393d103063234e8bc28",
    G2P_TOKENIZER_NAME: "68377bdc18a2ffec8a0533fef03b1c513a4dd49d",
    G2P_MODEL_NAME: "0586e9cb4632aa3909ec9e00539064af70c1a6b2",
}


def _rev(name):
    return REVISIONS.get(str(name))


# ############################################################
# 1. TEXT NORMALIZATION FOR TTS
# ############################################################

# ------------------------------------------------------------
# 1.1 NUMBER -> WORDS (Indian numbering: thousand, lakh, crore)
# ------------------------------------------------------------

ONES = [
    "zero", "one", "two", "three", "four", "five", "six", "seven",
    "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen",
    "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
]
TENS = ["", "", "twenty", "thirty", "forty",
        "fifty", "sixty", "seventy", "eighty", "ninety"]


def _under_100(n):
    if n < 20:
        return ONES[n]
    return TENS[n // 10] + (" " + ONES[n % 10] if n % 10 else "")


def _under_1000(n):
    h, r = divmod(n, 100)
    if h == 0:
        return _under_100(r)
    s = ONES[h] + " hundred"
    if r:
        s += " and " + _under_100(r)
    return s


def number_to_words(n):
    """414 -> 'four hundred and fourteen', 150000 -> 'one lakh fifty thousand'."""
    n = int(n)
    if n < 0:
        return "minus " + number_to_words(-n)
    if n < 1000:
        return _under_1000(n)
    parts = []
    for value, name in ((10_000_000, "crore"), (100_000, "lakh"), (1000, "thousand")):
        q, n = divmod(n, value)
        if q:
            parts.append(number_to_words(q) + " " + name)
    if n:
        parts.append(("and " + _under_100(n)) if (parts and n < 100) else _under_1000(n))
    return " ".join(parts)


def digits_to_words(s):
    """'1405' -> 'one four zero five' (ASCII digits only)."""
    return " ".join(ONES[int(d)] for d in s if d in "0123456789")


def spoken_number(s):
    """Handles commas, decimals ('2.5' -> 'two point five'), leading zeros, minus."""
    s = s.replace(",", "")
    neg = s.startswith("-")
    if neg:
        s = s[1:]
    if "." in s:
        ip, fp = s.split(".", 1)
        out = number_to_words(int(ip or 0)) + " point " + digits_to_words(fp)
    elif len(s) > 1 and s[0] == "0":
        out = digits_to_words(s)
    else:
        out = number_to_words(int(s))
    return ("minus " + out) if neg else out


_IRREGULAR_ORD = {"one": "first", "two": "second", "three": "third",
                  "five": "fifth", "eight": "eighth", "nine": "ninth",
                  "twelve": "twelfth"}


def ordinal_words(n):
    """Convert an integer to an ordinal phrase (e.g. 21 -> 'twenty first')."""
    words = number_to_words(n).split()
    last = words[-1]
    if last in _IRREGULAR_ORD:
        words[-1] = _IRREGULAR_ORD[last]
    elif last.endswith("y"):
        words[-1] = last[:-1] + "ieth"
    else:
        words[-1] = last + "th"
    return " ".join(words)


def _ordinal_suffix(n):
    """Return the grammatically correct English ordinal suffix for n."""
    last_two = n % 100
    if 11 <= last_two <= 13:
        return "th"
    return {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")


def year_words(y):
    """2026 -> 'two thousand twenty six', 1947 -> 'nineteen forty seven'."""
    if 2000 <= y <= 2099:
        r = y - 2000
        return "two thousand" + (" " + _under_100(r) if r else "")
    if 1000 <= y <= 1999:
        hi, lo = divmod(y, 100)
        if lo == 0:
            return _under_100(hi) + " hundred"
        if lo < 10:
            return _under_100(hi) + " oh " + ONES[lo]
        return _under_100(hi) + " " + _under_100(lo)
    return number_to_words(y)


# ------------------------------------------------------------
# 1.2 LOOKUP TABLES
# ------------------------------------------------------------

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
MONTH_BY_PREFIX = {m[:3].lower(): m for m in MONTHS}

CURRENCIES = {
    "$": ("dollars", "cents"),
    "usd": ("dollars", "cents"),
    "₹": ("rupees", "paise"),
    "rs": ("rupees", "paise"),
    "inr": ("rupees", "paise"),
    "ரூ": ("rupees", "paise"),          # Tamil abbreviation for rupees
    "€": ("euros", "cents"),
    "eur": ("euros", "cents"),
    "£": ("pounds", "pence"),
    "gbp": ("pounds", "pence"),
}

MULT_WORDS = {
    "lakh": "lakh", "lakhs": "lakh", "lac": "lakh", "lacs": "lakh",
    "crore": "crore", "crores": "crore", "cr": "crore",
    "thousand": "thousand", "k": "thousand",
    "million": "million", "mn": "million", "m": "million",
    "billion": "billion", "bn": "billion",
}

UNITS = {
    "kmph": "kilometers per hour", "kmh": "kilometers per hour",
    "km": "kilometers", "kg": "kilograms", "gm": "grams", "mg": "milligrams",
    "cm": "centimeters", "mm": "millimeters", "ml": "milliliters",
    "ms": "milliseconds", "kb": "kilobytes", "mb": "megabytes",
    "gb": "gigabytes", "tb": "terabytes", "hz": "hertz",
    "khz": "kilohertz", "mhz": "megahertz", "ghz": "gigahertz",
}

ABBREVIATIONS = {
    "mr": "Mister", "mrs": "Missus", "ms": "Miss", "dr": "Doctor",
    "prof": "Professor", "sr": "Senior", "jr": "Junior",
    "dept": "Department", "approx": "Approximately", "vs": "versus",
    "etc": "etcetera", "govt": "Government", "pvt": "Private",
    "ltd": "Limited", "e.g": "for example", "i.e": "that is",
}

ACRONYMS = {k: " ".join(k) for k in
            ["CEO", "CTO", "CFO", "COO", "CMO", "HR", "OTP", "ATM", "UPI",
             "KYC", "EMI", "SMS", "GST", "PAN", "IFSC", "FAQ", "ID"]}
ACRONYMS.update({"VP": "Vice President", "HOD": "Head of Department"})

SYMBOLS = {
    "+": " plus ", "=": " equals ", "×": " multiplied by ",
    "÷": " divided by ", "≠": " not equal to ",
    "≤": " less than or equal to ", "≥": " greater than or equal to ",
    "&": " and ", "@": " at ",
}


# ------------------------------------------------------------
# 1.3 REGEX BUILDING BLOCKS  (ASCII digits only -> Indic digits untouched)
# ------------------------------------------------------------

L = r"(?<![A-Za-z0-9_])"          # left boundary (ASCII only, so Hindi/Tamil can touch)
LD = r"(?<![A-Za-z0-9_.])"        # left boundary that also blocks mid-decimal starts
R = r"(?![A-Za-z0-9_])"           # right boundary

NUM = (r"(?:[0-9]{1,3}(?:,[0-9]{3})+"            # 1,234,567
       r"|[0-9]{1,2}(?:,[0-9]{2})+,[0-9]{3}"     # 1,50,000
       r"|[0-9]+)(?:\.[0-9]+)?")

MULT = (r"(?:lakhs?|lacs?|crores?|cr|thousand|million|billion|bn|mn|k|m)"
        r"(?![A-Za-z0-9_])")

MONTH_ALT = ("january|february|march|april|may|june|july|august|september|"
             "october|november|december|jan|feb|mar|apr|jun|jul|aug|sept|sep|"
             "oct|nov|dec")

AMPM = r"(?:[ap]\.m\.|[ap]m)"


# ------------------------------------------------------------
# 1.4 HANDLERS  (each receives the exact matched text)
# ------------------------------------------------------------

def h_keep(t):
    return t


def h_date_iso(t):
    y, mo, d = map(int, t.split("-"))
    return _fmt_date(d, mo, y, t)


def h_date_dmy(t):
    d, mo, y = map(int, re.split(r"[/.\-]", t))
    return _fmt_date(d, mo, y, t)


def _fmt_date(d, mo, y, original):
    try:
        date(y, mo, d)
    except ValueError:
        return original
    return f"{ordinal_words(d)} {MONTHS[mo - 1]} {year_words(y)}"


def h_monthyear(t):
    m = re.match(r"([A-Za-z]+)\.?\s+([0-9]{4})$", t)
    return MONTH_BY_PREFIX[m.group(1)[:3].lower()] + " " + year_words(int(m.group(2)))


def h_time(t):
    m = re.match(r"([0-9]{1,2})(?::([0-5][0-9]))?\s*(" + AMPM + r")?$", t, re.I)
    if not m:
        return t

    h, mi, per = int(m.group(1)), m.group(2), m.group(3)

    # AM/PM is valid only with a 12-hour clock (1 through 12).
    # Leave invalid combinations unchanged rather than speaking them as valid times.
    if per and not 1 <= h <= 12:
        return t

    # 24-hour clock: speakers on a call say "four thirty P M", not "sixteen thirty",
    # and "twelve fifteen A M", not "zero fifteen".
    if not per and mi is not None and (h == 0 or h > 12):
        per = "pm" if h > 12 else "am"
        h = h - 12 if h > 12 else 12

    out = _under_100(h)
    if mi is not None:
        v = int(mi)
        if v == 0:
            if not per:
                out += " o'clock"
        elif v < 10:
            out += " oh " + ONES[v]
        else:
            out += " " + _under_100(v)
    if per:
        out += " " + " ".join(re.sub(r"[^A-Za-z]", "", per).upper())
    return out


def _money(sym, amt, mult, prefix):
    major, minor = CURRENCIES[sym]
    amt = amt.replace(",", "")
    extra = ""
    if mult:
        main = spoken_number(amt) + " " + MULT_WORDS[mult.lower()]
    elif "." in amt:
        ip, fp = amt.split(".", 1)
        if len(fp) == 2:                       # 10.50 -> ten rupees and fifty paise
            if int(ip or 0) == 0 and int(fp) > 0:  # 0.50 -> fifty paise
                return number_to_words(int(fp)) + " " + minor
            main = number_to_words(int(ip or 0))
            if int(fp) > 0:
                extra = "and " + number_to_words(int(fp)) + " " + minor
        else:                                  # 2.5 -> two point five
            main = spoken_number(amt)
    else:
        main = spoken_number(amt)
    # Spoken order is "<amount> rupees" whether the text wrote ₹500 or 500 Rs:
    # "eighteen thousand five hundred rupees", "ten rupees and fifty paise".
    # (Appendix B accepts both orders; this is the natural one on a call.)
    # Set CURRENCY_WORD_FIRST = True to get the old "rupees <amount>" order back.
    parts = [major, main, extra] if (prefix and CURRENCY_WORD_FIRST) else [main, major, extra]
    return " ".join(p for p in parts if p)


CURRENCY_WORD_FIRST = False


_CUR_PRE = re.compile(r"([$₹€£]|ரூ\.?|rs\.?|inr|usd|eur|gbp)\s*(" + NUM + r")(?:\s*(" + MULT + r"))?(?![A-Za-z0-9_])", re.I)
_CUR_SUF = re.compile(r"(" + NUM + r")\s*(rs|inr|usd|eur|gbp)", re.I)


def h_cur_prefix(t):
    m = _CUR_PRE.match(t)
    sym = m.group(1).lower().rstrip(".")
    return _money(sym, m.group(2), m.group(3), prefix=True)


def h_cur_suffix(t):
    m = _CUR_SUF.match(t)
    return _money(m.group(2).lower(), m.group(1), None, prefix=False)


def h_percent(t):
    return spoken_number(re.match(r"-?" + NUM, t).group(0)) + " percent"


def h_degrees(t):
    m = re.match(r"(-?" + NUM + r")\s*°\s*([CcFf])?", t)
    scale = {"c": " Celsius", "f": " Fahrenheit"}.get((m.group(2) or "").lower(), "")
    return spoken_number(m.group(1)) + " degrees" + scale


def h_phone_plus(t):
    out = []
    for ch in t:
        if ch == "+":
            out.append("plus")
        elif ch.isdigit():
            out.append(ONES[int(ch)])
    return " ".join(out)


def h_digits(t):
    return digits_to_words(re.sub(r"[^0-9]", "", t))


def _expand_acronyms(s):
    def one(m):
        w = m.group(0)
        if w in ACRONYMS:
            return ACRONYMS[w]
        if w.isupper() and 2 <= len(w) <= 5:      # PNR, UAN, AWB ...
            return h_caps(w)
        return w
    s = s.replace("#", " number ")
    s = re.sub(r"(?i)\bno\.?(?=\s|$)", "number", s)
    s = re.sub(r"(?i)\ba/c\b", "account", s)
    return re.sub(r"[A-Za-z]+", one, s)


def h_context_digits(t):
    """'PNR: 452-136-7890', 'Aadhaar 1234 5678 9012' -> keyword + every digit."""
    g = re.search(r"[0-9]", t)
    groups = re.findall(r"[0-9]+", t[g.start():])
    prefix = re.sub(r"[:=\-]", " ", t[:g.start()])
    return _expand_acronyms(prefix) + " ".join(digits_to_words(x) for x in groups)


def h_unit(t):
    m = re.match(r"(" + NUM + r")\s*([A-Za-z]+)$", t)
    return spoken_number(m.group(1)) + " " + UNITS[m.group(2).lower()]


def h_ordinal(t):
    m = re.match(r"([0-9]+)(st|nd|rd|th)$", t, re.I)
    if not m:
        return t

    # A wrong suffix ("21th") is a typo for the ordinal; reading it as an ordinal is
    # far better than passing raw digits to the voice model.
    return ordinal_words(int(m.group(1)))


def h_abbr(t):
    key = t.lower().rstrip(".")
    out = ABBREVIATIONS[key]
    if key == "etc" and t.endswith("."):
        out += "."
    return out


def h_numabbr(t):
    m = re.match(r"(nos?)\.\s*(.+)$", t, re.I)
    word = "Numbers" if m.group(1).lower() == "nos" else "Number"
    return word + " " + spoken_number(m.group(2))


def h_acronym(t):
    return ACRONYMS[t]


def h_alnum(t):
    out = []
    for p in re.findall(r"[A-Za-z]+|[0-9]+", t):
        if p.isdigit():
            out.append(digits_to_words(p))
        elif p.upper() in WORDLIKE_CAPS:
            out.append(p)
        elif p.isupper() or len(p) <= 3:
            # Fully-uppercase segments in alphanumeric codes are read letter by letter.
            out.append(" ".join(p.upper()))
        else:
            # Mixed/title-case product words remain words (e.g. Block3 -> Block three).
            out.append(p)
    return " ".join(out)


def h_range(t):
    a, b = re.split(r"[-–]", t)

    def digitwise(x):
        d = x.replace(",", "")
        return d.isdigit() and (len(d) >= 6 or (len(d) > 1 and d[0] == "0"))

    if digitwise(a) or digitwise(b):                # phone-like, e.g. 044-23456789
        return " ".join(digits_to_words(x.replace(",", "")) if x.replace(",", "").isdigit()
                        else spoken_number(x) for x in (a, b))
    return spoken_number(a) + " to " + spoken_number(b)


def h_number(t):
    return spoken_number(t)


def h_symbol(t):
    return SYMBOLS[t]


# --- handlers added in the Part 3 audit fixes ---------------------------------

# Common UPI handles: read the way people say them (Appendix B: a part that is a
# word may be said as that word; every other letter is read as a letter name).
UPI_HANDLES = {
    "okaxis": "ok axis", "oksbi": "ok S B I", "okhdfcbank": "ok H D F C bank",
    "okicici": "ok I C I C I", "ybl": "Y B L", "ibl": "I B L", "axl": "A X L",
    "upi": "U P I", "apl": "A P L", "paytm": "paytm", "sbi": "S B I",
    "hdfc": "H D F C", "icici": "I C I C I", "gmail": "gmail", "yahoo": "yahoo",
    "outlook": "outlook", "hotmail": "hotmail", "com": "com", "in": "in",
    "org": "org", "net": "net", "co": "co", "gov": "gov", "www": "W W W",
}
_VOWELS_RE = re.compile(r"[aeiouAEIOU]")


def _address_part(tok):
    """Read one alphabetic part of an e-mail / UPI ID / URL."""
    low = tok.lower()
    if low in UPI_HANDLES:
        return UPI_HANDLES[low]
    if len(tok) <= 2 or not _VOWELS_RE.search(tok):
        return " ".join(tok.upper())        # 'ybl', 'k' -> letter names
    return tok                              # 'rahul', 'sharma' -> said as a word


def h_email(t):
    sym = {"@": "at", ".": "dot", "_": "underscore", "-": "dash",
           "+": "plus", "%": "percent", "/": "slash", ":": ""}
    out = []
    for tok in re.findall(r"[A-Za-z]+|[0-9]|[^A-Za-z0-9]", t):
        if tok.isdigit():
            out.append(ONES[int(tok)])
        elif tok.isalpha():
            out.append(_address_part(tok))
        else:
            out.append(sym.get(tok, ""))
    return " ".join(w for w in out if w)


def h_url(t):
    t = re.sub(r"^https?://", "", t).rstrip("/.,")
    return h_email(t)


def h_id_groups(t):
    """'452-136-7890', '1234 5678 9012' -> every digit, group by group."""
    return " ".join(digits_to_words(g) for g in re.findall(r"[0-9]+", t))


def h_plate(t):
    """'KA 05 MN 2024' -> letters as letter names, digits one at a time."""
    out = []
    for p in re.findall(r"[A-Za-z]+|[0-9]+", t):
        out.append(digits_to_words(p) if p.isdigit() else " ".join(p.upper()))
    return " ".join(out)


def h_hash_number(t):
    return "number " + digits_to_words(re.sub(r"[^0-9]", "", t))


def h_mult_bare(t):
    """'2.5 cr' -> 'two point five crore' (no currency symbol needed)."""
    m = re.match(r"(" + NUM + r")\s*([A-Za-z]+)$", t)
    return spoken_number(m.group(1)) + " " + MULT_WORDS[m.group(2).lower()]


def h_time_dot(t):
    """'4.30 pm' -> 'four thirty P M' (a dot used as the clock separator)."""
    return h_time(t.replace(".", ":", 1))


_SIMPLE_FRACTIONS = {(1, 2): "half", (1, 3): "one third", (2, 3): "two thirds",
                     (1, 4): "one quarter", (3, 4): "three quarters"}
_VULGAR = {"½": (1, 2), "⅓": (1, 3), "⅔": (2, 3), "¼": (1, 4), "¾": (3, 4)}


def h_vulgar(t):
    m = re.match(r"([0-9]+)?\s*([½⅓⅔¼¾])$", t)
    frac = _VULGAR[m.group(2)]
    if m.group(1):
        whole = number_to_words(int(m.group(1)))
        tail = "a half" if frac == (1, 2) else _SIMPLE_FRACTIONS[frac]
        return f"{whole} and {tail}"
    return _SIMPLE_FRACTIONS[frac]


def h_slash_pair(t):
    """'1/2' -> 'half', '24/7' -> 'twenty four by seven', '12/05' -> 'twelfth May'."""
    a, b = (int(x) for x in t.split("/"))
    if (a, b) == (24, 7):                       # the idiom, not 24 July
        return "twenty four by seven"
    if (a, b) in _SIMPLE_FRACTIONS:
        return _SIMPLE_FRACTIONS[(a, b)]
    if 1 <= a <= 31 and 1 <= b <= 12:
        return f"{ordinal_words(a)} {MONTHS[b - 1]}"
    return f"{number_to_words(a)} by {number_to_words(b)}"


_UNIT_ALT = "kmph|kmh|km|kg|gm|mg|cm|mm|ml|ms|khz|mhz|ghz|hz|kb|mb|gb|tb"


def h_fraction_unit(t):
    """'3/4 kg' -> 'three quarters of a kilogram', '1/2 km' -> 'half a kilometer'."""
    m = re.match(r"([0-9]{1,2})/([0-9]{1,2})\s*([A-Za-z]+)$", t)
    a, b, unit = int(m.group(1)), int(m.group(2)), UNITS[m.group(3).lower()]
    singular = re.sub(r"s\b", "", unit, count=1)          # kilograms -> kilogram
    if (a, b) == (1, 2):
        return f"half a {singular}"
    if (a, b) in _SIMPLE_FRACTIONS:
        return f"{_SIMPLE_FRACTIONS[(a, b)]} of a {singular}"
    return f"{number_to_words(a)} by {number_to_words(b)} {unit}"


def _month_full(tok):
    return MONTH_BY_PREFIX[tok.rstrip(".")[:3].lower()]


def h_date_day_month(t):
    """'21 Nov 2026', '3rd Jan', '21st of November' -> ordinal day + month (+ year)."""
    m = re.match(r"([0-9]{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?([A-Za-z]+\.?)(?:,?\s+([0-9]{4}))?$",
                 t, re.I)
    d, mon, y = int(m.group(1)), _month_full(m.group(2)), m.group(3)
    if not 1 <= d <= 31:
        return t
    return f"{ordinal_words(d)} {mon}" + (f" {year_words(int(y))}" if y else "")


def h_date_month_day(t):
    """'Nov 21, 2026', 'January 5th' -> month + ordinal day (+ year)."""
    m = re.match(r"([A-Za-z]+\.?)\s+([0-9]{1,2})(?:st|nd|rd|th)?(?:,?\s+([0-9]{4}))?$", t, re.I)
    mon, d, y = _month_full(m.group(1)), int(m.group(2)), m.group(3)
    if not 1 <= d <= 31:
        return t
    return f"{mon} {ordinal_words(d)}" + (f" {year_words(int(y))}" if y else "")


# All-caps tokens that people say as a word, not letter by letter.
WORDLIKE_CAPS = {"OK", "PIN", "NEFT", "COVID", "AIIMS", "ISRO", "SEBI", "NASA",
                 "UNESCO", "WIFI", "LASER", "RADAR", "SIM"}
_COMMON_CAPS_WORDS = {"A", "I", "AN", "THE", "AND", "OR", "FOR", "NOT", "YOU", "ARE",
                      "ALL", "NEW", "NOW", "CALL", "FREE", "SALE", "NOTE", "ONLY",
                      "YES", "NO", "HI", "BYE", "PAY", "DUE", "OFF", "ON", "IN",
                      "OF", "TO", "IS", "IT", "AT", "BY", "MY", "WE", "US", "BE",
                      "DO", "GO", "SO", "UP", "HAI", "KAL", "AAJ"}


def h_caps(t):
    """Unknown all-caps acronyms (PNR, SBI, IRCTC) -> letter names."""
    if t in WORDLIKE_CAPS or t in _COMMON_CAPS_WORDS:
        return t
    return " ".join(t)


# ------------------------------------------------------------
# 1.5 MASTER PATTERN  (order = priority; ONE pass, outputs never re-scanned)
# ------------------------------------------------------------

# Month names. "may", "mar" and "march" are also ordinary words ("you may", Hindi
# "mar"), so only their capitalised forms count as months.
_MONTH_SAFE = ("(?:(?-i:May|MAY|Mar|MAR|March|MARCH)|january|february|april|june|july|"
               "august|september|october|november|december|jan|feb|apr|jun|jul|aug|"
               "sept|sep|oct|nov|dec)")
_ORD = r"(?:st|nd|rd|th)?"
_CTX_WORDS = (r"otp|pin\s*code|pincode|pin|phone|mobile|contact|account|a/c|"
              r"aadhaar|aadhar|reference|ref|id|pnr|uan|train|flight|ticket|booking|"
              r"order|policy|customer|consumer|case|complaint|tracking|awb|"
              r"registration|roll|employee|invoice|transaction|txn|card|folio|"
              r"application|request|token|member|claim")

RULES = [
    ("url",        r"(?:https?://|www\.)[^\s]+", h_url),
    # Domain dot is optional so UPI IDs (rahul.sharma@okaxis) match too.
    ("email",      r"(?<![A-Za-z0-9._%+\-])[A-Za-z0-9][A-Za-z0-9._%+\-]*@"
                   r"[A-Za-z][A-Za-z0-9\-]*(?:\.[A-Za-z0-9\-]+)*", h_email),
    ("date_iso",   L + r"[0-9]{4}-[0-9]{2}-[0-9]{2}" + R, h_date_iso),
    ("date_dmy",   L + r"[0-9]{1,2}[/.\-][0-9]{1,2}[/.\-][0-9]{4}" + R, h_date_dmy),
    ("date_dm",    L + r"[0-9]{1,2}" + _ORD + r"\s+(?:of\s+)?" + _MONTH_SAFE
                   + r"\.?(?:,?\s+[0-9]{4})?" + R, h_date_day_month),
    ("date_md",    L + _MONTH_SAFE + r"\.?\s+[0-9]{1,2}" + _ORD
                   + r"(?:,?\s+[0-9]{4})?" + R, h_date_month_day),
    ("monthyear",  L + "(?:" + MONTH_ALT + r")\.?\s+(?:19|20)[0-9]{2}" + R, h_monthyear),
    ("time_c",     r"(?<![A-Za-z0-9_:.])(?:[01]?[0-9]|2[0-3]):[0-5][0-9]"
                   r"(?:\s*" + AMPM + r")?(?![A-Za-z0-9_]|:[0-9])", h_time),
    ("time_p",     r"(?<![A-Za-z0-9_:.])(?:1[0-2]|0?[1-9])\s*" + AMPM + R, h_time),
    ("time_dot",   r"(?<![A-Za-z0-9_:.])(?:1[0-2]|0?[1-9])\.[0-5][0-9]\s*" + AMPM + R, h_time_dot),
    # Preserve malformed currency-like alphanumeric tokens instead of partially
    # normalizing their numeric prefix (e.g. ₹123abc).
    ("malformed_currency", r"([$₹€£]|ரூ\.?|rs\.?|inr|usd|eur|gbp)\s*" + NUM
                           + r"(?!\s*(?:" + MULT + r"))[A-Za-z_][A-Za-z0-9_]*", h_keep),
    ("cur_pre",    r"(?:[$₹€£]|ரூ\.?)\s*" + NUM + r"(?:\s*" + MULT + r")?(?:\s*/-)?(?![A-Za-z0-9_])",
                   h_cur_prefix),
    ("cur_word",   L + r"(?:rs|inr|usd|eur|gbp)\.?\s*" + NUM + r"(?:\s*" + MULT + r")?(?:\s*/-)?(?![A-Za-z0-9_])",
                   h_cur_prefix),
    ("cur_suf",    LD + NUM + r"\s*(?:rs|inr|usd|eur|gbp)" + R, h_cur_suffix),
    ("mult_bare",  LD + NUM + r"\s*(?:lakhs?|lacs?|crores?|cr)" + R, h_mult_bare),
    ("pct",        r"(?<![A-Za-z0-9_.])-?" + NUM + r"\s*%", h_percent),
    ("deg",        r"(?<![A-Za-z0-9_.])-?" + NUM + r"\s*°\s*[CcFf]?" + R, h_degrees),
    ("phone_plus", L + r"\+[0-9]{1,3}[\s-]?[0-9]{4,5}[\s-]?[0-9]{4,6}" + R, h_phone_plus),
    ("ctx_digits", L + r"(?:" + _CTX_WORDS + r")\b"
                   r"(?:\s+is\b)?(?:\s*(?:no\.?|number|num|#))?(?:\s+is\b)?"
                   r"\s*[:=#\-]?\s*[0-9]{3,}(?:[\s\-][0-9]{2,})*" + R + r"(?![,.][0-9])",
                   h_context_digits),
    ("mobile",     r"(?<![A-Za-z0-9_.,])[6-9][0-9]{4}[\s-]?[0-9]{5}(?![A-Za-z0-9_]|[.,][0-9])", h_digits),
    # Digit groups with at least 8 digits in total: phone, PNR, Aadhaar, toll-free.
    ("id_groups",  r"(?<![A-Za-z0-9_.,\-])(?=(?:[0-9][\s\-]?){8})[0-9]{2,5}(?:[\s\-][0-9]{2,5}){1,3}"
                   r"(?![A-Za-z0-9_]|[.,][0-9])", h_id_groups),
    # Long bare digit runs are IDs, not quantities (amounts have ₹, Rs or commas).
    ("long_digits", r"(?<![A-Za-z0-9_.,\-])[0-9]{6,}(?![A-Za-z0-9_]|[.,][0-9])"
                    r"(?!\s*(?:rupees?|rupaye|rupaiye|rs|inr|dollars?|ரூபாய்))", h_digits),
    # Indian vehicle registration: KA 05 MN 2024, MH-12-AB-1234.
    ("plate",      L + r"(?-i:[A-Z]{2})[\s\-]?[0-9]{1,2}[\s\-]?(?-i:[A-Z]{1,3})[\s\-]?[0-9]{1,4}" + R,
                   h_plate),
    ("hash_num",   r"#\s*[0-9]+" + R, h_hash_number),
    ("frac_unit",  r"(?<![A-Za-z0-9_./])[0-9]{1,2}/[0-9]{1,2}\s*(?:" + _UNIT_ALT + r")" + R, h_fraction_unit),
    ("unit",       LD + NUM + r"\s*(?:kmph|kmh|km|kg|gm|mg|cm|mm|ml|ms|khz|mhz|ghz|hz|kb|mb|gb|tb)" + R, h_unit),
    ("ordinal",    LD + r"[0-9]{1,3}(?:st|nd|rd|th)" + R, h_ordinal),
    ("abbr",       L + r"(?:(?:mrs|mr|dr|prof|dept|approx|vs|etc)\.?|(?-i:Ms)\.?|"
                   r"(?:sr|jr|govt|pvt|ltd)\.|e\.g\.|i\.e\.)" + R, h_abbr),
    ("numabbr",    L + r"nos?\.\s*" + NUM + R, h_numabbr),
    ("acronym",    L + "(?-i:" + "|".join(ACRONYMS) + ")" + R, h_acronym),
    ("caps",       L + r"(?-i:[A-Z]{2,5})" + R + r"(?!-[A-Za-z0-9])", h_caps),
    ("alnum",      L + r"(?=[A-Za-z0-9\-]*[A-Za-z])(?=[A-Za-z0-9\-]*[0-9])"
                   r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*" + R, h_alnum),
    ("vulgar",     r"(?<![A-Za-z0-9_.])(?:[0-9]+\s*)?[½⅓⅔¼¾]", h_vulgar),
    ("slash_pair", r"(?<![A-Za-z0-9_./])[0-9]{1,2}/[0-9]{1,2}(?![A-Za-z0-9_/]|\.[0-9])", h_slash_pair),
    ("range",      r"(?<![A-Za-z0-9_.\-])" + NUM + r"[-–]" + NUM + r"(?![A-Za-z0-9_\-]|\.[0-9])", h_range),
    ("number",     r"(?<![A-Za-z0-9_.\-])-?" + NUM + r"(?![A-Za-z0-9_]|\.[0-9])", h_number),
    ("symbol",     r"[+=×÷≠≤≥&@]", h_symbol),
]

_HANDLERS = {name: fn for name, _, fn in RULES}
_MASTER = re.compile("|".join(f"(?P<{n}>{p})" for n, p, _ in RULES), re.IGNORECASE)

# Rule outputs are wrapped in these private-use markers when mark=True, so the
# frontend knows which words the rules produced (number words, letter names ...)
# and reads them from the fixed lexicon instead of re-guessing their language.
MARK_OPEN, MARK_CLOSE = "", ""
_KEEP_RULES = {"malformed_currency"}       # copied unchanged, not rule output

# Devanagari and Tamil digits -> ASCII, so the same number rules apply to them.
_INDIC_DIGITS = str.maketrans("०१२३४५६७८९௦௧௨௩௪௫௬௭௮௯", "01234567890123456789")


def _dispatch(m):
    return _HANDLERS[m.lastgroup](m.group(0))


def _dispatch_marked(m):
    out = _HANDLERS[m.lastgroup](m.group(0))
    if m.lastgroup in _KEEP_RULES or out == m.group(0):
        return out
    return f"{MARK_OPEN}{out}{MARK_CLOSE}"


def _digit_guard(m):
    """Last resort: no ASCII digit may reach the voice model."""
    return " " + digits_to_words(m.group(0)) + " "


# ------------------------------------------------------------
# 1.6 PUBLIC FUNCTION
# ------------------------------------------------------------

def normalize_text(text, mark=False):
    """Expand numbers, money, dates, times, codes, abbreviations for TTS.
    Hindi / Tamil / any other script is left exactly as it is.

    mark=True wraps every rule output in MARK_OPEN ... MARK_CLOSE (see
    split_marked); the default output is plain text, as before."""
    if not isinstance(text, str):
        raise TypeError("Input must be a string")
    text = re.sub(r"\s+", " ", text.translate(_INDIC_DIGITS)).strip()
    if not text:
        return text
    out = _MASTER.sub(_dispatch_marked if mark else _dispatch, text)
    if mark:
        out = re.sub(r"[0-9]+", lambda m: f" {MARK_OPEN}{digits_to_words(m.group(0))}{MARK_CLOSE} ", out)
    else:
        out = re.sub(r"[0-9]+", _digit_guard, out)
    out = re.sub(r"\s+", " ", out).strip()
    return re.sub(r"\s+(?=[,.!?;:।])", "", out)


def strip_marks(marked):
    return marked.replace(MARK_OPEN, "").replace(MARK_CLOSE, "")


def split_marked(marked):
    """Split normalize_text(..., mark=True) output into [word, from_rules] pairs.

    Splitting follows the plain text exactly (same words as strip_marks(...).split()).
    A rule word glued to an unmarked suffix ("thirtyக்கு") keeps from_rules=True."""
    words, glue = [], False
    for seg, flag in ((m.group(1), True) if m.group(1) is not None else (m.group(2), False)
                      for m in re.finditer(MARK_OPEN + r"(.*?)" + MARK_CLOSE
                                           + r"|([^" + MARK_OPEN + r"]+)", marked)):
        for piece in re.split(r"(\s+)", seg):
            if not piece:
                continue
            if piece.isspace():
                glue = False
                continue
            if glue and words:
                words[-1][0] += piece
                words[-1][1] = words[-1][1] or flag
            else:
                words.append([piece, flag])
            glue = True
    return [tuple(w) for w in words]


# ############################################################
# 2. WORD-LEVEL LANGUAGE IDENTIFICATION (muril-hinglish-lid)
# ############################################################

_lid_pipelines = {}


def get_lid_pipeline(model_name=LID_MODEL_NAME):
    """Load a token-classification pipeline once per model and cache it.

    model_name is the pretrained LID (default) or the directory of the team's
    fine-tuned word tagger (part3/tagger/), which has the same architecture."""
    model_name = str(model_name)
    if model_name not in _lid_pipelines:
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline

        rev = _rev(model_name)
        lid_tokenizer = AutoTokenizer.from_pretrained(model_name, revision=rev)
        lid_model = AutoModelForTokenClassification.from_pretrained(model_name, revision=rev)
        lid_model.eval()

        lid_device = 0 if torch.cuda.is_available() else -1
        _lid_pipelines[model_name] = pipeline(
            "token-classification",
            model=lid_model,
            tokenizer=lid_tokenizer,
            aggregation_strategy="simple",
            device=lid_device,
        )
    return _lid_pipelines[model_name]


def normalize_label(label):
    label = str(label).upper()
    if "HINDI" in label or label in {"HI", "HIN"}:
        return "HINDI"
    if "ENGLISH" in label or label in {"EN", "ENG"}:
        return "ENGLISH"
    if "NAME" in label or label in {"NE", "PER", "NAM"}:
        return "NAME"
    return label


def identify_words(sentence, model_name=LID_MODEL_NAME):
    """Return a list of (word, label) in sentence order. Duplicate words are kept.
    Words are whitespace tokens, so the list lines up with sentence.split()."""
    if not isinstance(sentence, str) or not sentence.strip():
        return []
    lid = get_lid_pipeline(model_name)
    predictions = lid(sentence)
    words = [
        (m.group(), m.start(), m.end())
        for m in re.finditer(r"\S+", sentence)
    ]
    result = []
    for word, start, end in words:
        scores = {}
        for pred in predictions:
            overlap = max(0, min(end, pred["end"]) - max(start, pred["start"]))
            if overlap:
                label = normalize_label(pred["entity_group"])
                scores[label] = scores.get(label, 0) + overlap * pred["score"]
        result.append((word, max(scores, key=scores.get) if scores else "UNKNOWN"))
    return result


_taggers = {}


def load_tagger(model_dir):
    """Load the team's fine-tuned word tagger (part3/tagger/train_tagger.py output)."""
    model_dir = str(model_dir)
    if model_dir not in _taggers:
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForTokenClassification.from_pretrained(model_dir).eval()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _taggers[model_dir] = (tok, model.to(device), device)
    return _taggers[model_dir]


def tag_words(sentence_or_words, model_dir, max_length=128):
    """Word tagger: one label per whitespace word, read from the word's FIRST
    sub-token (exactly how train_tagger.py trains it). Returns [(word, label)],
    label in {'ENGLISH', 'HINDI', 'NAME'}."""
    import torch

    words = (sentence_or_words.split() if isinstance(sentence_or_words, str)
             else list(sentence_or_words))
    if not words:
        return []
    tok, model, device = load_tagger(model_dir)
    enc = tok(words, is_split_into_words=True, truncation=True, max_length=max_length,
              return_tensors="pt")
    word_ids = enc.word_ids(0)
    with torch.no_grad():
        logits = model(**{k: v.to(device) for k, v in enc.items()}).logits[0]
    pred = logits.argmax(-1).tolist()
    labels, seen = ["ENGLISH"] * len(words), set()
    for pos, wid in enumerate(word_ids):
        if wid is not None and wid not in seen:
            seen.add(wid)
            labels[wid] = normalize_label(model.config.id2label[pred[pos]])
    return list(zip(words, labels))


# ############################################################
# 3. HINDI TRANSLITERATION (ai4bharat XlitEngine)
# ############################################################

class HindiTransliterator:
    """Roman -> native script with ai4bharat IndicXlit. lang='hi' (default) or 'ta'.
    Results are cached per word: the same word is never decoded twice."""

    def __init__(self, beam_width=10, lang="hi"):
        import torch
        from ai4bharat.transliteration import XlitEngine

        add_safe_globals = getattr(torch.serialization, "add_safe_globals", None)
        if add_safe_globals is not None:
            add_safe_globals([argparse.Namespace])
        self.lang = lang
        self.engine = XlitEngine(lang, beam_width=beam_width, rescore=True)
        self._cache = {}

    def transliterate(self, word):
        if word not in self._cache:
            result = self.engine.translit_word(word, topk=1)
            candidates = result.get(self.lang, []) if isinstance(result, dict) else result
            self._cache[word] = candidates[0] if candidates else word
        return self._cache[word]


# ############################################################
# 4. LLM AMBIGUITY RESOLUTION (Qwen2.5-7B-Instruct, 8-bit)
# ############################################################

_qwen = None
_TAG_RE = re.compile(r"<([^<>/]+)/([^<>]+)>")


def load_qwen():
    """Load Qwen2.5-7B-Instruct in 8-bit once and cache it. Returns (tokenizer, model, device)."""
    global _qwen
    if _qwen is None:
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        tok = AutoTokenizer.from_pretrained(QWEN_MODEL_ID, revision=_rev(QWEN_MODEL_ID))
        model = AutoModelForCausalLM.from_pretrained(
            QWEN_MODEL_ID,
            revision=_rev(QWEN_MODEL_ID),
            quantization_config=BitsAndBytesConfig(load_in_8bit=True),
            device_map="auto",
        )
        model.eval()
        _qwen = (tok, model, model.device)
    return _qwen


def _pick_language(tokenizer, model, device, slot_sentence, english, hindi):
    """Ask the SLM which spelling fits the [[ ? ]] slot.
    Reads the logits for the digit tokens '1' and '2' directly, so the
    model can only answer with one of the two options."""
    import torch

    messages = [
        {"role": "system", "content": (
            "You pick the correct spelling for one missing word in a Hinglish sentence. "
            "Reply with 1 or 2 only.")},
        {"role": "user", "content": (
            f"Sentence: {slot_sentence}\n"
            f"1 = {english}\n"
            f"2 = {hindi}\n"
            "Which option fits the [[ ? ]] slot?")},
    ]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer([text], return_tensors="pt").to(device)

    with torch.no_grad():
        logits = model(**inputs).logits[0, -1]

    id1 = tokenizer.encode("1", add_special_tokens=False)[0]
    id2 = tokenizer.encode("2", add_special_tokens=False)[0]
    return english if logits[id1] >= logits[id2] else hindi


def resolve_hinglish_ambiguity(input_sentence):
    """Resolve every <english/hindi> tag to a single spelling.
    The model only chooses between the two options; it never rewrites the sentence."""
    if not _TAG_RE.search(input_sentence):
        return input_sentence          # nothing ambiguous: skip loading the 7B model
    tokenizer, model, device = load_qwen()

    sentence = input_sentence
    while True:
        m = _TAG_RE.search(sentence)
        if not m:
            break
        english, hindi = m.group(1), m.group(2)
        slot = sentence[:m.start()] + "[[ ? ]]" + sentence[m.end():]
        chosen = _pick_language(tokenizer, model, device, slot, english, hindi)
        sentence = sentence[:m.start()] + chosen + sentence[m.end():]
    return sentence


# ############################################################
# 5. IPA -> ENGLISH / HINDI / TAMIL
# ############################################################

# ------------------------------------------------------------
# 5.1 shared IPA tokenizer
# ------------------------------------------------------------

@dataclass
class Seg:
    kind: str            # 'V' vowel, 'C' consonant, 'X' other
    base: str
    long: bool = False
    nasal: bool = False
    asp: bool = False
    dental: bool = False


VOWELS = set("aɑɒæəɐɛeɪiɔoʊuʌɜɨʉɯøœyɤɵɘɞɶ")
DIPH = {"eɪ", "aɪ", "aʊ", "ɔɪ", "oʊ", "əʊ"}
AFF_AUTO = {"tʃ", "dʒ", "tɕ", "dʑ"}
TIES = "\u0361\u035c"
_KEEP = {"\u0303", "\u032a", "\u033a", "\u0324", "\u0361", "\u035c"}
_IGNORE = set("ˈˌ.‿|‖ʲʷˑˠˤ")


def _clean(s):
    out = []
    for ch in unicodedata.normalize("NFD", s):
        if ch in _IGNORE:
            continue
        if unicodedata.combining(ch) and ch not in _KEEP:
            continue
        out.append(ch)
    return out


def parse_word(word):
    cs, segs, i, n = _clean(word), [], 0, 0
    n = len(cs)
    while i < n:
        ch = cs[i]; i += 1
        if unicodedata.combining(ch) or ch in "ːʰʱ":
            continue
        base = ch
        if i + 1 < n and cs[i] in TIES:                       # t͡ʃ, d͡ʒ ...
            base = ch + cs[i + 1]; i += 2
        elif i < n and (ch + cs[i]) in AFF_AUTO | DIPH:       # tʃ, dʒ, aɪ ...
            base = ch + cs[i]; i += 1
        base = base.replace("ɡ", "g")
        s = Seg("C", base)
        while i < n and (cs[i] in "ːʰʱ\u0303\u032a\u033a\u0324"):
            m = cs[i]; i += 1
            if m == "ː": s.long = True
            elif m == "\u0303": s.nasal = True
            elif m in "ʰʱ\u0324": s.asp = True
            else: s.dental = True
        if base in ("ɝ", "ɚ"):                                # rhotic vowels -> V + r
            segs.append(Seg("V", "ɜ" if base == "ɝ" else "ə", s.long, s.nasal))
            segs.append(Seg("C", "ɹ"))
            continue
        if base in DIPH or base in VOWELS:
            s.kind = "V"
        elif not (base.isalpha()):
            s.kind = "X"
        segs.append(s)
    return segs


def _pick(table, s, default):
    if s.long and s.base + "ː" in table:
        return table[s.base + "ː"]
    return table.get(s.base, default)


def _expand_nasal(segs):
    """Nasalised vowel -> vowel + explicit n/m (for English and Tamil)."""
    res = []
    for k, s in enumerate(segs):
        if s.kind == "V" and s.nasal:
            nxt = segs[k + 1].base if k + 1 < len(segs) else ""
            res += [replace(s, nasal=False), Seg("C", "m" if nxt in ("p", "b", "m") else "n")]
        else:
            res.append(s)
    return res


# ------------------------------------------------------------
# 5.2 English
# ------------------------------------------------------------

E_C = {"p":"p","b":"b","t":"t","d":"d","ʈ":"t","ɖ":"d","k":"k","g":"g","q":"k","ʔ":"",
 "tʃ":"ch","dʒ":"j","tɕ":"ch","dʑ":"j","ts":"ts","dz":"dz","f":"f","v":"v","θ":"th","ð":"dh",
 "s":"s","z":"z","ʃ":"sh","ʒ":"zh","ʂ":"sh","ʐ":"zh","ɕ":"sh","ʑ":"zh","x":"kh","ɣ":"gh","χ":"kh",
 "h":"h","ɦ":"h","m":"m","n":"n","ɳ":"n","ɲ":"ny","ŋ":"ng","ɴ":"n","l":"l","ɫ":"l","ɭ":"l",
 "ɹ":"r","r":"r","ɾ":"r","ɽ":"r","ɻ":"r","ʋ":"v","w":"w","j":"y","ʍ":"w","ɬ":"l","ʎ":"ly","ʁ":"r"}
E_V = {"ə":"a","ʌ":"u","ɐ":"a","a":"a","aː":"aa","ɑ":"a","ɑː":"aa","ɒ":"o","æ":"a","ɛ":"e","ɛː":"ai",
 "e":"e","eː":"e","ɪ":"i","i":"i","iː":"ee","ʊ":"u","u":"u","uː":"oo","o":"o","oː":"o","ɔ":"o",
 "ɔː":"au","ɜ":"u","ɨ":"i","aɪ":"ai","aʊ":"ow","ɔɪ":"oy","eɪ":"ay","oʊ":"o","əʊ":"o"}


def _en_word(segs):
    segs = _expand_nasal(segs); out = []
    for k, s in enumerate(segs):
        if s.kind == "X":
            out.append(s.base)
        elif s.kind == "C":
            o = E_C.get(s.base, s.base)
            if s.asp and o and not o.endswith("h"):
                o += "h"
            out.append(o)
        else:
            o = _pick(E_V, s, s.base)
            if s.base in ("i", "u") and not s.long and k == len(segs) - 1:
                o = {"i": "ee", "u": "oo"}[s.base]
            out.append(o)
    return "".join(out)


def ipa_to_english(text):
    return " ".join(_en_word(parse_word(w)) for w in text.split())


# ------------------------------------------------------------
# 5.3 Hindi
# ------------------------------------------------------------

VIR, NUK = "\u094d", "\u093c"
H_C = {"p":"प","b":"ब","ʈ":"ट","ɖ":"ड","k":"क","g":"ग","q":"क"+NUK,"tʃ":"च","dʒ":"ज","tɕ":"च","dʑ":"ज",
 "ts":"त"+VIR+"स","dz":"ज"+NUK,"f":"फ"+NUK,"v":"व","w":"व","ʋ":"व","θ":"थ","ð":"द","s":"स","z":"ज"+NUK,
 "ʃ":"श","ʒ":"ज"+NUK,"ʂ":"ष","ɕ":"श","ʑ":"ज"+NUK,"x":"ख"+NUK,"ɣ":"ग"+NUK,"h":"ह","ɦ":"ह","m":"म","n":"न",
 "ɳ":"ण","ɲ":"ञ","j":"य","r":"र","ɹ":"र","ɾ":"र","ɽ":"ड"+NUK,"l":"ल","ɫ":"ल","ɭ":"ळ","ɻ":"र","ʔ":""}
H_ASP = {"प":"फ","ब":"भ","क":"ख","ग":"घ","च":"छ","ज":"झ","ट":"ठ","ड":"ढ","त":"थ","द":"ध","ड"+NUK:"ढ"+NUK}
H_V = {"ə":("","अ"),"ʌ":("","अ"),"ɐ":("","अ"),"a":("","अ"),"aː":("ा","आ"),"ɑ":("ा","आ"),"ɑː":("ा","आ"),
 "ɒ":("ॉ","ऑ"),"æ":("ै","ऐ"),"ɛ":("ै","ऐ"),"ɛː":("ै","ऐ"),"e":("े","ए"),"eː":("े","ए"),
 "ɪ":("ि","इ"),"i":("ि","इ"),"iː":("ी","ई"),"ʊ":("ु","उ"),"u":("ु","उ"),"uː":("ू","ऊ"),
 "o":("ो","ओ"),"oː":("ो","ओ"),"ɔ":("ो","ओ"),"ɔː":("ौ","औ"),"ɜ":("","अ"),"ɨ":("ि","इ"),
 "aɪ":("ाइ","आइ"),"aʊ":("ाउ","आउ"),"ɔɪ":("ॉय","ऑय"),"eɪ":("े","ए"),"oʊ":("ो","ओ"),"əʊ":("ो","ओ")}
H_LONG_FINAL = {"i": ("ी", "ई"), "u": ("ू", "ऊ")}
H_NO_TOP = {"ा", "ू", "ु", "ॉ", "आ", "ऊ", "उ", "ऑ"}      # take ँ; everything else takes ं


def _hi_cons(s, plain_t_dental):
    b = s.base
    if b in ("t", "d"):
        dental = s.dental or plain_t_dental
        letter = {"t": ("ट", "त"), "d": ("ड", "द")}[b][dental]
    else:
        letter = H_C.get(b, b)
    if s.asp:
        letter = H_ASP.get(letter, letter)
    return letter


def _hi_word(segs, plain_t_dental=False):
    out, open_c, n = [], False, len(segs)
    for k, s in enumerate(segs):
        nxt = segs[k + 1] if k + 1 < n else None
        if s.kind == "X":
            out.append(s.base); open_c = False
        elif s.kind == "C":
            if s.base == "ŋ":
                if not out:
                    out.append("ङ"); open_c = True
                elif nxt and nxt.kind == "C" and nxt.base in ("k", "g", "q", "x"):
                    out.append("ं"); open_c = False
                else:
                    out += ["ं", "ग"]; open_c = True
                continue
            letter = _hi_cons(s, plain_t_dental)
            if not letter:
                continue
            if open_c:
                out.append(VIR)
            out.append(letter); open_c = True
        else:
            matra, indep = _pick(H_V, s, (s.base, s.base))
            if s.base in H_LONG_FINAL and not s.long and k == n - 1:
                matra, indep = H_LONG_FINAL[s.base]
            used = matra if open_c else indep
            out.append(used); open_c = False
            if s.nasal:
                out.append("ँ" if used in H_NO_TOP else "ं")
    return "".join(out)


def ipa_to_hindi(text, plain_t_dental=False):
    """plain_t_dental=True: treat bare t/d (no dental mark) as त/द instead of ट/ड."""
    return " ".join(_hi_word(parse_word(w), plain_t_dental) for w in text.split())


# ------------------------------------------------------------
# 5.4 Tamil
# ------------------------------------------------------------

PULLI = "\u0bcd"
T_C = {"p":"ப","b":"ப","ʈ":"ட","ɖ":"ட","k":"க","g":"க","q":"க","x":"க","ɣ":"க","tʃ":"ச","dʒ":"ஜ","tɕ":"ச",
 "dʑ":"ஜ","ts":"ச","dz":"ஜ","s":"ஸ","z":"ஜ","ʃ":"ஷ","ʒ":"ஷ","ʂ":"ஷ","ʐ":"ஷ","ɕ":"ஷ","ʑ":"ஷ","h":"ஹ","ɦ":"ஹ",
 "f":"ஃப","v":"வ","ʋ":"வ","w":"வ","θ":"த","ð":"த","m":"ம","ɳ":"ண","ɲ":"ஞ","ŋ":"ங","j":"ய","r":"ர",
 "ɹ":"ர","ɾ":"ர","ɽ":"ர","ɻ":"ழ","l":"ல","ɫ":"ல","ɭ":"ள","ɬ":"ல","ʔ":""}
T_V = {"ə":("","அ"),"ʌ":("","அ"),"ɐ":("","அ"),"a":("","அ"),"aː":("ா","ஆ"),"ɑ":("ா","ஆ"),"ɑː":("ா","ஆ"),
 "ɒ":("ா","ஆ"),"æ":("ே","ஏ"),"ɛ":("ெ","எ"),"ɛː":("ை","ஐ"),"e":("ெ","எ"),"eː":("ே","ஏ"),
 "ɪ":("ி","இ"),"i":("ி","இ"),"iː":("ீ","ஈ"),"ʊ":("ு","உ"),"u":("ு","உ"),"uː":("ூ","ஊ"),
 "o":("ோ","ஓ"),"oː":("ோ","ஓ"),"ɔ":("ோ","ஓ"),"ɔː":("ோ","ஓ"),"ɜ":("","அ"),"ɨ":("ி","இ"),
 "aɪ":("ை","ஐ"),"aʊ":("ௌ","ஔ"),"eɪ":("ே","ஏ"),"oʊ":("ோ","ஓ"),"əʊ":("ோ","ஓ"),
 "ɔɪ":("ொய்","ஒய்")}


def _ta_cons(s, initial):
    b = s.base
    if b in ("t", "d"):
        return "த" if s.dental else "ட"
    if b == "n":
        return "ந" if (s.dental or initial) else "ன"
    return T_C.get(b, b)


def _ta_word(segs):
    segs = _expand_nasal(segs)
    out, open_c = [], False
    for k, s in enumerate(segs):
        if s.kind == "X":
            out.append(s.base); open_c = False
        elif s.kind == "C":
            letter = _ta_cons(s, k == 0)
            if not letter:
                continue
            if open_c:
                out.append(PULLI)
            out.append(letter); open_c = True
        else:
            sign, indep = _pick(T_V, s, (s.base, s.base))
            out.append(sign if open_c else indep); open_c = False
    if open_c:
        out.append(PULLI)
    return "".join(out)


def ipa_to_tamil(text):
    return " ".join(_ta_word(parse_word(w)) for w in text.split())


# ############################################################
# 6. GRAPHEME-TO-PHONEME (charsiu byT5 G2P)
# ############################################################

_g2p = None  # (tokenizer, model, device)


def load_g2p():
    """Load the byT5 G2P model once and cache it. Returns (tokenizer, model, device)."""
    global _g2p
    if _g2p is None:
        import torch
        from transformers import AutoTokenizer, T5ForConditionalGeneration

        g2p_device = "cuda" if torch.cuda.is_available() else "cpu"
        g2p_tokenizer = AutoTokenizer.from_pretrained(
            G2P_TOKENIZER_NAME, revision=_rev(G2P_TOKENIZER_NAME))
        g2p_model = T5ForConditionalGeneration.from_pretrained(
            G2P_MODEL_NAME, revision=_rev(G2P_MODEL_NAME)).to(g2p_device)
        g2p_model.eval()
        _g2p = (g2p_tokenizer, g2p_model, g2p_device)
    return _g2p


_phoneme_cache = {}


def _g2p_tag(word):
    return "<hin>" if any('\u0900' <= c <= '\u097F' for c in word) else "<eng-us>"


def get_phonemes_batch(words):
    """G2P for many words in one padded batch; each distinct word is decoded once."""
    import torch

    todo = sorted({w for w in words if w not in _phoneme_cache})
    if todo:
        tokenizer, model, device = load_g2p()
        inputs = tokenizer([f"{_g2p_tag(w)}: {w}" for w in todo], return_tensors="pt",
                           padding=True, add_special_tokens=False).to(device)
        with torch.no_grad():
            outputs = model.generate(**inputs, max_length=64, num_beams=1, do_sample=False)
        for w, out in zip(todo, tokenizer.batch_decode(outputs, skip_special_tokens=True)):
            _phoneme_cache[w] = out
    return [_phoneme_cache[w] for w in words]


def get_phonemes(word: str) -> str:
    return get_phonemes_batch([word])[0]


def us_ipa_for_indian_script(ipa, spelling=""):
    """Adapt charsiu <eng-us> IPA before ipa_to_hindi / ipa_to_tamil.

    US IPA leaves vowel length unmarked and has American sounds that an Indian
    English speaker does not use. Without this, 'meeting' -> \u092E\u093F\u091F\u093F\u0902\u0917, 'rupees' -> \u0930\u0941\u092A\u093F\u091C\u093C,
    'thirty' -> \u0925\u0930\u094D\u0921\u0940, 'dot' -> \u0921\u093E\u091F. With it: \u092E\u0940\u091F\u093F\u0902\u0917, \u0930\u0942\u092A\u0940\u091C\u093C, \u0925\u0930\u094D\u091F\u0940, \u0921\u0949\u091F."""
    sp = spelling.lower()
    s = re.sub(r"i(?![\u02D0\u0259])", "i\u02D0", ipa)              # FLEECE is long; KIT is \u026A
    if re.search(r"oo|ue|ew|ui|ou|o", sp):            # 'room', 'due', 'new', 'you'
        s = re.sub(r"(?<![ao\u0259\u0254])u(?!\u02D0)", "u\u02D0", s)     # GOOSE is long; 'Kumar' stays short
    s = re.sub(r"(?<=[^aeiou\u0251\u0252\u00E6\u0259\u0250\u025B\u026A\u028A\u028C\u0254 \u02C8\u02CC])\u0259$", "\u0251", s)  # final schwa: 'Sharma', 'data' -> \u093E
    s = s.replace("\u027E", "t" if "t" in sp else "d")      # no American flap
    s = re.sub(r"\u0254(?![\u0279r\u02D0])", "\u0252", s)                  # 'call' -> \u0915\u0949\u0932
    if "o" in sp and "a" not in sp:
        s = s.replace("\u0251", "\u0252")                        # 'dot', 'shop' -> \u0949, not \u093E
    s = s.replace("\u025B", "e")                            # Indian 'credit' -> \u0915\u094D\u0930\u0947\u0921\u093F\u091F
    return s


def is_english(word: str) -> bool:
    return all('A' <= c <= 'Z' or 'a' <= c <= 'z' for c in word)


def contains_hindi(text: str) -> bool:
    return any('\u0900' <= char <= '\u097F' for char in text)
