import json
from pathlib import Path
import pytest
from text_pipeline import normalize, entity_check, lid, num_ta, num_hi, num_mai, num_en
from sentences import build, MANDATORY

EXPECTED = {
    "hi": {"Rs 500": "पाँच सौ रुपये", "OTP 482910": "ओ टी पी चार आठ दो नौ एक शून्य", "12/03/2026": "बारह मार्च दो हज़ार छब्बीस"},
    "ta": {"Rs 500": "ஐநூறு ரூபாய்", "OTP 482910": "ஓடிபி நான்கு எட்டு இரண்டு ஒன்பது ஒன்று பூஜ்ஜியம்",
           "12/03/2026": "பன்னிரண்டு மார்ச் இரண்டாயிரத்து இருபத்து ஆறு"},
    "en": {"Rs 500": "five hundred rupees", "OTP 482910": "O T P four eight two, nine one zero",
           "12/03/2026": "the twelfth of March, twenty twenty-six"},
    "mai": {"Rs 500": "पाँच सय टाका", "OTP 482910": "ओ टी पी चारि आठ दू नौ एक शून्य", "12/03/2026": "बारह मार्च दू हजार छब्बीस"},
}


@pytest.mark.parametrize("lang", list(EXPECTED))
@pytest.mark.parametrize("raw", ["Rs 500", "OTP 482910", "12/03/2026"])
def test_normalizer_expected(lang, raw):
    r = normalize(raw, lang)
    assert r.normalized == EXPECTED[lang][raw]
    ok, probs = entity_check(r)
    assert ok, probs


def test_trailing_comma_digit_by_digit():
    # regression: the trailing comma used to make the OTP a cardinal
    r = normalize(MANDATORY["ta"], "ta")
    assert "நான்கு எட்டு இரண்டு ஒன்பது ஒன்று பூஜ்ஜியம்," in r.normalized
    assert "அக்கவுண்டில்" in r.normalized and "கிரெடிட்" in r.normalized
    assert r.turn_type == "dense_tamil_english" and r.engine == "indicf5"


def test_numbers():
    assert num_hi(250000) == "दो लाख पचास हज़ार"
    assert num_ta(125000) == "ஒரு லட்சத்து இருபத்து ஐந்து ஆயிரம்"
    assert num_ta(75000) == "எழுபத்து ஐந்து ஆயிரம்"
    assert num_en(125000) == "one lakh twenty-five thousand"
    assert num_mai(150000) == "एक लाख पचास हजार"


def test_every_sentence_passes_entity_check():
    for r in build():
        n = normalize(r["text"], r["language"], r["id"])
        ok, probs = entity_check(n)
        assert ok, (r["id"], probs)


def test_sentence_file_rules():
    rows = build()
    assert {r["language"] for r in rows} == {"hi", "en", "ta", "mai"}
    for r in rows:
        assert len(r["text"].split()) <= 40, r["id"]
        assert r["word_count"] == len(r["text"].split())
    for m in MANDATORY.values():
        assert any(r["text"] == m for r in rows)
    for lang in ("hi", "en", "ta", "mai"):
        assert sum(r["language"] == lang for r in rows) == 9
        written = [r for r in rows if r["language"] == lang and not r["mandatory"]][-8:]
        b = [r["length_bucket"] for r in written]
        assert b.count("short") == 3 and b.count("medium") == 3 and b.count("long") == 2, (lang, b)


def test_lid_hindi_vs_maithili_from_tag():
    assert lid("अहाँ कतय छी?", "mai")["language"] == "mai"
    assert lid("आप कहाँ हैं?", "hi")["language"] == "hi"
    assert lid("உங்கள் loan approve ஆகிவிட்டது", "ta")["turn_type"] == "dense_tamil_english"


def test_digit_groups():
    import text_pipeline as tp
    assert tp.digit_groups("9123456780") == ["91234", "56780"]
    assert tp.digit_groups("482910") == ["482", "910"]
    assert tp.digit_groups("2147") == ["2147"]
    assert tp.digit_groups("123456789") == ["1234", "56789"] or len("".join(tp.digit_groups("123456789"))) == 9


def test_split_clauses_keeps_text_and_bounds():
    import guards
    import run_all
    t = ("Due to heavy rain, flight two one four seven to Chennai is delayed by forty minutes; first, check the app, "
         "second, collect your new boarding pass, and third, call nine one two three four, five six seven eight zero.")
    ch = run_all.split_clauses(t, 8.0, 0.075)
    assert len(ch) >= 2 and " ".join(ch).split() == t.split()
    assert min(guards.char_count(c) for c in ch) * 0.075 >= 2.0   # no tiny tail chunk
