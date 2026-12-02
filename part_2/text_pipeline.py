"""Branch 2: script-aware LID, deterministic entity normalisation (hi/ta/en/mai), Tamil-script transliteration.

Rule-based only, no LLM. Assumptions (stated, also in README):
  * Dates are DD/MM/YYYY.
  * Bare digit runs of >= `digit_by_digit_min_len` digits with no grouping commas (OTP, PIN, IDs, phone numbers,
    flight numbers) are read digit by digit. Shorter numbers and comma-grouped numbers are read as cardinals.
  * Comma-grouped amounts may use Indian (2,50,000) or Western (250,000) grouping; commas are stripped.
  * Text is never romanised and re-scripted, so retroflex/dental/aspirated distinctions in the native script are
    carried through untouched. Only Latin-script English words inside Tamil turns are transliterated.
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field, asdict
from pathlib import Path

import yaml

CFG = yaml.safe_load((Path(__file__).parent / "config.yaml").read_text())

# ----------------------------------------------------------------------------------------------------------------
# Script-aware LID
# ----------------------------------------------------------------------------------------------------------------
SCRIPTS = {"devanagari": (0x0900, 0x097F), "tamil": (0x0B80, 0x0BFF), "latin": (0x0041, 0x024F)}


def char_script(ch: str) -> str | None:
    o = ord(ch)
    if ch.isascii() and not ch.isalpha():
        return None
    for name, (lo, hi) in SCRIPTS.items():
        if lo <= o <= hi:
            return name
    return None


def word_script(w: str) -> str | None:
    counts: dict[str, int] = {}
    for ch in w:
        s = char_script(ch)
        if s:
            counts[s] = counts.get(s, 0) + 1
    return max(counts, key=counts.get) if counts else None


def lid(text: str, declared_lang: str) -> dict:
    """Label spans by Unicode block and classify the turn.

    Hindi and Maithili share Devanagari, so the language comes from the declared tag, never from script alone.
    """
    spans = []
    for w in text.split():
        s = word_script(re.sub(r"[^\wऀ-ॿ஀-௿]", "", w))
        if s is None:
            continue
        if spans and spans[-1]["script"] == s:
            spans[-1]["text"] += " " + w
        else:
            spans.append({"script": s, "text": w})
    latin_words = [w for w in text.split() if word_script(w) == "latin"]
    # acronyms/currency abbreviations that the normaliser converts are not counted as code-mixing
    latin_words_content = [w for w in latin_words if re.sub(r"[^A-Za-z]", "", w) not in ("Rs", "AM", "PM", "OTP", "PIN")]
    scripts = {sp["script"] for sp in spans}
    native = {"hi": "devanagari", "mai": "devanagari", "ta": "tamil", "en": "latin"}[declared_lang]
    if declared_lang == "en" or scripts <= {native}:
        kind = "monolingual"
    elif native == "tamil" and len(latin_words_content) >= CFG["text"]["dense_ta_en_min_latin_words"]:
        kind = "dense_tamil_english"
    elif latin_words_content:
        kind = "code_mixed"
    else:
        kind = "monolingual"
    return {"language": declared_lang, "spans": spans, "turn_type": kind, "latin_words": latin_words_content}


# ----------------------------------------------------------------------------------------------------------------
# Number words
# ----------------------------------------------------------------------------------------------------------------
HI_1_99 = ("शून्य एक दो तीन चार पाँच छह सात आठ नौ दस ग्यारह बारह तेरह चौदह पंद्रह सोलह सत्रह अठारह उन्नीस बीस "
           "इक्कीस बाईस तेईस चौबीस पच्चीस छब्बीस सत्ताईस अट्ठाईस उनतीस तीस इकतीस बत्तीस तैंतीस चौंतीस पैंतीस छत्तीस सैंतीस "
           "अड़तीस उनतालीस चालीस इकतालीस बयालीस तैंतालीस चवालीस पैंतालीस छियालीस सैंतालीस अड़तालीस उनचास पचास इक्यावन बावन "
           "तिरपन चौवन पचपन छप्पन सत्तावन अट्ठावन उनसठ साठ इकसठ बासठ तिरसठ चौंसठ पैंसठ छियासठ सड़सठ अड़सठ उनहत्तर सत्तर "
           "इकहत्तर बहत्तर तिहत्तर चौहत्तर पचहत्तर छिहत्तर सतहत्तर अठहत्तर उनासी अस्सी इक्यासी बयासी तिरासी चौरासी पचासी "
           "छियासी सत्तासी अट्ठासी नवासी नब्बे इक्यानवे बानवे तिरानवे चौरानवे पचानवे छियानवे सत्तानवे अट्ठानवे निन्यानवे").split()
assert len(HI_1_99) == 100, len(HI_1_99)

# Maithili: shares most Hindi forms; differs in small numbers and in words for hundred/thousand.
# (model-written; native-speaker verification required)
MAI_1_99 = list(HI_1_99)
for i, w in {2: "दू", 4: "चारि", 11: "एगारह", 15: "पन्द्रह", 19: "उन्नैस"}.items():
    MAI_1_99[i] = w

TA_UNITS = "பூஜ்ஜியம் ஒன்று இரண்டு மூன்று நான்கு ஐந்து ஆறு ஏழு எட்டு ஒன்பது".split()
TA_TEENS = "பத்து பதினொன்று பன்னிரண்டு பதின்மூன்று பதினான்கு பதினைந்து பதினாறு பதினேழு பதினெட்டு பத்தொன்பது".split()
TA_TENS = {2: ("இருபது", "இருபத்து"), 3: ("முப்பது", "முப்பத்து"), 4: ("நாற்பது", "நாற்பத்து"), 5: ("ஐம்பது", "ஐம்பத்து"),
           6: ("அறுபது", "அறுபத்து"), 7: ("எழுபது", "எழுபத்து"), 8: ("எண்பது", "எண்பத்து"), 9: ("தொண்ணூறு", "தொண்ணூற்று")}
TA_HUNDREDS = {1: ("நூறு", "நூற்று"), 2: ("இருநூறு", "இருநூற்று"), 3: ("முந்நூறு", "முந்நூற்று"), 4: ("நானூறு", "நானூற்று"),
               5: ("ஐநூறு", "ஐநூற்று"), 6: ("அறுநூறு", "அறுநூற்று"), 7: ("எழுநூறு", "எழுநூற்று"),
               8: ("எண்ணூறு", "எண்ணூற்று"), 9: ("தொள்ளாயிரம்", "தொள்ளாயிரத்து")}
TA_THOUSAND_JOINED = {1: ("ஆயிரம்", "ஆயிரத்து"), 2: ("இரண்டாயிரம்", "இரண்டாயிரத்து"), 3: ("மூன்றாயிரம்", "மூன்றாயிரத்து"),
                      4: ("நான்காயிரம்", "நான்காயிரத்து"), 5: ("ஐந்தாயிரம்", "ஐந்தாயிரத்து"), 6: ("ஆறாயிரம்", "ஆறாயிரத்து"),
                      7: ("ஏழாயிரம்", "ஏழாயிரத்து"), 8: ("எட்டாயிரம்", "எட்டாயிரத்து"), 9: ("ஒன்பதாயிரம்", "ஒன்பதாயிரத்து"),
                      10: ("பத்தாயிரம்", "பத்தாயிரத்து")}

EN_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
           "seventeen eighteen nineteen").split()
EN_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
EN_ORD = {1: "first", 2: "second", 3: "third", 5: "fifth", 8: "eighth", 9: "ninth", 12: "twelfth"}

DIGIT_WORDS = {
    "hi": HI_1_99[:10],
    "mai": ["शून्य", "एक", "दू", "तीन", "चारि", "पाँच", "छह", "सात", "आठ", "नौ"],
    "ta": TA_UNITS,
    "en": EN_ONES[:10],
}
MONTHS = {
    "en": "January February March April May June July August September October November December".split(),
    "hi": "जनवरी फ़रवरी मार्च अप्रैल मई जून जुलाई अगस्त सितंबर अक्टूबर नवंबर दिसंबर".split(),
    "mai": "जनवरी फरवरी मार्च अप्रैल मई जून जुलाई अगस्त सितम्बर अक्टूबर नवम्बर दिसम्बर".split(),
    "ta": "ஜனவரி பிப்ரவரி மார்ச் ஏப்ரல் மே ஜூன் ஜூலை ஆகஸ்ட் செப்டம்பர் அக்டோபர் நவம்பர் டிசம்பர்".split(),
}
CURRENCY = {"hi": "रुपये", "mai": "टाका", "ta": "ரூபாய்", "en": "rupees"}
PERCENT = {"hi": "प्रतिशत", "mai": "प्रतिशत", "ta": "சதவீதம்", "en": "percent"}
POINT = {"hi": "दशमलव", "mai": "दशमलव", "ta": "புள்ளி", "en": "point"}
ACRONYMS = {
    "OTP": {"hi": "ओ टी पी", "mai": "ओ टी पी", "ta": "ஓடிபி", "en": "O T P"},
    "PIN": {"hi": "पिन", "mai": "पिन", "ta": "பின்", "en": "PIN"},
}


def _en_lt100(n: int) -> str:
    if n < 20:
        return EN_ONES[n]
    t, u = divmod(n, 10)
    return EN_TENS[t] + ("-" + EN_ONES[u] if u else "")


def _en_lt1000(n: int) -> str:
    h, r = divmod(n, 100)
    parts = []
    if h:
        parts.append(EN_ONES[h] + " hundred")
    if r:
        parts.append(("and " if h else "") + _en_lt100(r))
    return " ".join(parts) if parts else "zero"


def num_en(n: int) -> str:
    """Indian-English cardinal (lakh/crore grouping)."""
    if n == 0:
        return "zero"
    parts = []
    for div, name in ((10 ** 7, "crore"), (10 ** 5, "lakh"), (1000, "thousand")):
        q, n = divmod(n, div)
        if q:
            parts.append(f"{num_en(q) if q >= 100 else _en_lt100(q)} {name}")
    if n:
        parts.append(_en_lt1000(n))
    return " ".join(parts)


def _indo_aryan(n: int, table: list[str], hundred: str, thousand: str, lakh: str = "लाख", crore: str = "करोड़") -> str:
    if n < 100:
        return table[n]
    parts = []
    for div, name in ((10 ** 7, crore), (10 ** 5, lakh), (1000, thousand), (100, hundred)):
        q, n = divmod(n, div)
        if q:
            parts.append(f"{_indo_aryan(q, table, hundred, thousand, lakh, crore)} {name}")
    if n:
        parts.append(table[n])
    return " ".join(parts)


def num_hi(n: int) -> str:
    return _indo_aryan(n, HI_1_99, "सौ", "हज़ार")


def num_mai(n: int) -> str:
    return _indo_aryan(n, MAI_1_99, "सय", "हजार", "लाख", "करोड़")


def _ta_lt100(n: int, joined: bool = False) -> str:
    if n < 10:
        return TA_UNITS[n]
    if n < 20:
        return TA_TEENS[n - 10]
    t, u = divmod(n, 10)
    return TA_TENS[t][0] if u == 0 else f"{TA_TENS[t][1]} {TA_UNITS[u]}"


def num_ta(n: int) -> str:
    if n < 100:
        return _ta_lt100(n)
    parts = []
    lakh, n = divmod(n, 10 ** 5)
    th, n = divmod(n, 1000)
    hu, rest = divmod(n, 100)
    if lakh:
        word = "ஒரு" if lakh == 1 else num_ta(lakh)
        parts.append(f"{word} {'லட்சத்து' if (th or hu or rest) else 'லட்சம்'}")
    if th:
        more = bool(hu or rest)
        if th in TA_THOUSAND_JOINED:
            parts.append(TA_THOUSAND_JOINED[th][1 if more else 0])
        else:
            parts.append(f"{num_ta(th)} {'ஆயிரத்து' if more else 'ஆயிரம்'}")
    if hu:
        parts.append(TA_HUNDREDS[hu][1 if rest else 0])
    if rest:
        parts.append(_ta_lt100(rest))
    return " ".join(parts)


NUM = {"hi": num_hi, "mai": num_mai, "ta": num_ta, "en": num_en}


def year_words(y: int, lang: str) -> str:
    if lang == "en":
        if 2000 <= y <= 2009:
            return num_en(y)
        hi_, lo = divmod(y, 100)
        return f"{_en_lt100(hi_)} {_en_lt100(lo) if lo >= 10 else ('oh ' + EN_ONES[lo] if lo else 'hundred')}"
    return NUM[lang](y)


def digit_groups(s: str) -> list[str]:
    """Spoken grouping of a long digit run: 10 -> 5+5 (Indian mobile style), 6 -> 3+3, else chunks of 4 (last >= 2)."""
    if len(s) == 10:
        return [s[:5], s[5:]]
    if len(s) == 6:
        return [s[:3], s[3:]]
    if len(s) <= 5:
        return [s]
    g = [s[i:i + 4] for i in range(0, len(s), 4)]
    if len(g[-1]) == 1:
        g[-2:] = [g[-2][:3], g[-2][3:] + g[-1]]
    return g


def digits_words(s: str, lang: str, grouped: bool = False) -> str:
    say = lambda part: " ".join(DIGIT_WORDS[lang][int(c)] for c in part)
    return ", ".join(say(g) for g in digit_groups(s)) if grouped else say(s)


def decimal_words(s: str, lang: str) -> str:
    i, f = s.split(".")
    return f"{NUM[lang](int(i))} {POINT[lang]} {digits_words(f, lang)}"


def date_words(d: int, m: int, y: int, lang: str) -> str:
    if lang == "en":
        day = EN_ORD.get(d % 10 if d > 20 and d % 10 in (1, 2, 3) else d)
        if day is None:
            day = num_en(d) + "th"
        elif d > 20 and d % 10 in (1, 2, 3):
            day = EN_TENS[d // 10] + "-" + day
        day = day.replace("twentyth", "twentieth").replace("thirtyth", "thirtieth")
        return f"the {day} of {MONTHS['en'][m - 1]}, {year_words(y, 'en')}"
    return f"{NUM[lang](d)} {MONTHS[lang][m - 1]} {year_words(y, lang)}"


def time_words(h: int, mi: int, lang: str, next_word: str | None) -> tuple[str, bool]:
    """Return (spoken, consumed_next_word)."""
    if lang == "en":
        return (f"{num_en(h)} {'o clock' if mi == 0 else (_en_lt100(mi) if mi >= 10 else 'oh ' + EN_ONES[mi])}", False)
    if lang in ("hi", "mai"):
        if next_word and next_word.startswith("बजे"):
            if mi == 0:
                return f"{NUM[lang](h)} बजे", True
            link = "बजकर" if lang == "hi" else "बजि कऽ"
            return f"{NUM[lang](h)} {link} {NUM[lang](mi)} मिनट पर", True
        return f"{NUM[lang](h)} {NUM[lang](mi)}", False
    if lang == "ta":
        return f"{num_ta(h)} {num_ta(mi)}" if mi else num_ta(h), False
    raise ValueError(lang)


# ----------------------------------------------------------------------------------------------------------------
# Tamil-script transliteration for English words in dense Tamil-English turns
# ----------------------------------------------------------------------------------------------------------------
TA_LEXICON = {
    "account": "அக்கவுண்ட்", "credit": "கிரெடிட்", "otp": "ஓடிபி", "loan": "லோன்", "approve": "அப்ரூவ்",
    "working": "வொர்க்கிங்", "days": "டேஸ்", "transfer": "டிரான்ஸ்ஃபர்", "pin": "பின்", "order": "ஆர்டர்",
    "app": "ஆப்", "bank": "பேங்க்", "card": "கார்டு", "payment": "பேமென்ட்", "delivery": "டெலிவரி",
}
PULLI = "்"
TA_VOWEL_SIGN = {"அ": "", "ஆ": "ா", "இ": "ி", "ஈ": "ீ", "உ": "ு", "ஊ": "ூ", "எ": "ெ", "ஏ": "ே", "ஐ": "ை", "ஒ": "ொ",
                 "ஓ": "ோ", "ஔ": "ௌ"}


def _ta_fallback_translit(word: str) -> str:
    """Rough phonetic fallback for unknown English words: ITRANS-like lowercase -> Tamil via indic-transliteration."""
    from indic_transliteration import sanscript
    return sanscript.transliterate(word.lower(), sanscript.ITRANS, sanscript.TAMIL)


def join_ta_suffix(stem: str, suffix: str) -> str:
    """Merge a transliterated stem with a Tamil case suffix written after a hyphen (account-இல் -> அக்கவுண்டில்)."""
    if not suffix:
        return stem
    if stem.endswith(PULLI) and suffix[0] in TA_VOWEL_SIGN:
        return stem[:-1] + TA_VOWEL_SIGN[suffix[0]] + suffix[1:]
    if stem.endswith(PULLI) and char_script(suffix[0]) == "tamil":
        return stem[:-1] + "ு" + suffix          # epenthetic u: அக்கவுண்ட் + க்கு -> அக்கவுண்டுக்கு
    return stem + suffix


def transliterate_ta(text: str, log: list) -> str:
    def repl(m):
        word, suffix = m.group(1), m.group(2) or ""
        key = word.lower()
        if key in TA_LEXICON:
            ta = TA_LEXICON[key]
        else:
            ta = _ta_fallback_translit(word)
            log.append(f"fallback-translit:{word}->{ta}")
        return join_ta_suffix(ta, suffix)
    return re.sub(r"\b([A-Za-z]+)(?:-([஀-௿]+))?", repl, text)


# ----------------------------------------------------------------------------------------------------------------
# Normaliser
# ----------------------------------------------------------------------------------------------------------------
@dataclass
class Entity:
    type: str
    raw: str
    spoken: str
    digits: str = ""  # canonical digit string for evaluation


@dataclass
class NormResult:
    id: str
    language: str
    raw: str
    normalized: str
    turn_type: str
    engine: str
    entities: list = field(default_factory=list)
    notes: list = field(default_factory=list)


TOKEN_RE = re.compile(
    r"(?P<cur>(?:Rs\.?|₹)\s?(?P<amt>\d+(?:,\d{2,3})*(?:\.\d+)?))"
    r"|(?P<date>\b(?P<d>\d{1,2})/(?P<m>\d{1,2})/(?P<y>\d{4})\b)"
    r"|(?P<time>\b(?P<h>\d{1,2}):(?P<mi>\d{2})\b)(?:\s?(?P<ampm>AM|PM|am|pm)\b)?"
    r"|(?P<pct>(?P<pnum>\d+(?:\.\d+)?)\s?%)"
    r"|(?P<num>\d+(?:,\d{2,3})*(?:\.\d+)?)"
    r"|(?P<acr>\b(?:OTP|PIN)\b)"
)


def normalize(text: str, lang: str, sid: str = "") -> NormResult:
    li = lid(text, lang)
    ents: list[Entity] = []
    notes: list[str] = []
    min_dd = CFG["text"]["digit_by_digit_min_len"]
    out, pos = [], 0
    consumed_next = False
    matches = list(TOKEN_RE.finditer(text))
    for k, m in enumerate(matches):
        out.append(text[pos:m.start()])
        pos = m.end()
        g = m.groupdict()
        if g["cur"]:
            amt = g["amt"].replace(",", "")
            spoken_n = decimal_words(amt, lang) if "." in amt else NUM[lang](int(amt))
            if lang == "en" and amt == "1":
                spoken = "one rupee"
            else:
                spoken = f"{spoken_n} {CURRENCY[lang]}"
            ents.append(Entity("currency", m.group(0), spoken, amt))
        elif g["date"]:
            d, mo, y = int(g["d"]), int(g["m"]), int(g["y"])
            if not (1 <= mo <= 12 and 1 <= d <= 31):
                raise ValueError(f"invalid DD/MM/YYYY date {m.group(0)}")
            spoken = date_words(d, mo, y, lang)
            ents.append(Entity("date", m.group(0), spoken, f"{d:02d}{mo:02d}{y}"))
        elif g["time"]:
            rest = text[pos:].lstrip()
            nxt = rest.split()[0] if rest else None
            spoken, eat = time_words(int(g["h"]), int(g["mi"]), lang, nxt)
            if g["ampm"]:
                spoken += " " + {"en": " ".join(g["ampm"].upper())}.get(lang, g["ampm"])
            if eat:
                # drop the following "बजे" because the spoken form already contains it
                skip = len(text[pos:]) - len(rest) + len(nxt)
                pos += skip
            ents.append(Entity("time", m.group(0), spoken, g["h"] + g["mi"]))
        elif g["pct"]:
            p = g["pnum"]
            spoken = f"{decimal_words(p, lang) if '.' in p else NUM[lang](int(p))} {PERCENT[lang]}"
            ents.append(Entity("percentage", m.group(0), spoken, p.replace(".", "")))
        elif g["num"]:
            raw = g["num"]
            if "," not in raw and "." not in raw and len(raw) >= min_dd:
                spoken = digits_words(raw, lang, grouped=lang in CFG["text"].get("digit_group_langs", []))
                etype = "phone" if len(raw) == 10 else ("otp_pin_id" if len(raw) <= 6 else "id")
            elif "." in raw:
                spoken, etype = decimal_words(raw.replace(",", ""), lang), "number"
            else:
                spoken, etype = NUM[lang](int(raw.replace(",", ""))), "number"
            ents.append(Entity(etype, raw, spoken, raw.replace(",", "").replace(".", "")))
        elif g["acr"]:
            spoken = ACRONYMS[g["acr"]][lang]
            ents.append(Entity("acronym", g["acr"], spoken, ""))
        out.append(spoken)
    out.append(text[pos:])
    norm = "".join(out)
    norm = re.sub(r"\s+", " ", norm).strip()
    turn = li["turn_type"]
    if lang == "ta" and turn in ("dense_tamil_english", "code_mixed"):
        norm = transliterate_ta(norm, notes)
        notes.append("tamil_script_transliteration")
    engine = route(lang, turn)
    return NormResult(sid, lang, text, norm, turn, engine, [asdict(e) for e in ents], notes)


def route(lang: str, turn_type: str) -> str:
    """Router: en / mai / general code-mixed -> Svara; hi / ta (IndicF5 languages) -> IndicF5.

    Dense Tamil-English turns are transliterated to Tamil script and go to IndicF5 as a whole turn.
    Tamil turns with a single Latin word are treated the same way (IndicF5 has no English, and Svara is weak on
    Tamil per the spec), which is documented as a deviation from the literal 'general code-mixed -> Svara' rule.
    """
    r = CFG["engines"]["router"]
    if lang == "ta":
        return "indicf5"
    if turn_type == "code_mixed":
        return "svara"
    if lang in r["svara"]:
        return "svara"
    if lang in r["indicf5"]:
        return "indicf5"
    return "svara"


def entity_check(result: NormResult | dict) -> tuple[bool, list[str]]:
    """Every digit/currency/date token must be present in spoken form and no raw digits/currency may remain."""
    r = result if isinstance(result, dict) else asdict(result)
    problems = []
    norm = r["normalized"]
    for e in r["entities"]:
        if e["spoken"] not in norm and not (r["language"] == "ta" and e["type"] == "acronym"):
            problems.append(f"missing spoken form for {e['raw']!r}: {e['spoken']!r}")
    if re.search(r"[0-9०-९௦-௯]", norm):
        problems.append("raw digits remain")
    if re.search(r"\bRs\.?\b|₹|%", norm):
        problems.append("raw currency/percent symbol remains")
    return (not problems), problems


def run(out_path: Path | None = None, rows: list[dict] | None = None) -> list[dict]:
    """rows: [{'id', 'language', 'text'}]; default = the 36 built-in test sentences (sentences.py)."""
    if rows is None:
        from sentences import build
        rows = build()
    res = []
    for r in rows:
        n = normalize(r["text"], r["language"], r["id"])
        ok, probs = entity_check(n)
        d = asdict(n)
        d.update(entity_check_pass=ok, entity_check_problems=probs)
        res.append(d)
    if out_path:
        out_path.write_text(json.dumps(res, ensure_ascii=False, indent=2))
    return res


if __name__ == "__main__":
    out = Path(__file__).parent / CFG["paths"]["reports"] / "normalized_text.json"
    for d in run(out):
        print(f"[{d['id']}] {d['turn_type']:20s} -> {d['engine']:8s} entity_check={'PASS' if d['entity_check_pass'] else 'FAIL ' + str(d['entity_check_problems'])}")
        print("   ", d["normalized"])
    print("saved ->", out)
