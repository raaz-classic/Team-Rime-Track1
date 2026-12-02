"""Regression tests for the Part 3 text normalizer (pipeline.normalize_text).

Run from part3/:   python -X utf8 tests/test_normalizer.py
(also works with pytest). Pure Python: no model is loaded.

Expected strings follow Appendix B of the problem statement: IDs are read one
character at a time, amounts use lakh/crore, punctuation is never read aloud.
"""
import csv
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PART3 = os.path.dirname(HERE)
sys.path.insert(0, PART3)

from pipeline import normalize_text, split_marked, strip_marks  # noqa: E402

CASES = [
    # amounts: spoken order is "<amount> rupees"
    ("₹2.5 lakh", "two point five lakh rupees"),
    ("2.5 cr", "two point five crore"),
    ("Rs. 1,50,000", "one lakh fifty thousand rupees"),
    ("₹10.50", "ten rupees and fifty paise"),
    ("Rs. 99.99", "ninety nine rupees and ninety nine paise"),
    ("₹0.50", "fifty paise"),
    ("₹18,500 hai", "eighteen thousand five hundred rupees hai"),
    ("₹1,499/-", "one thousand four hundred and ninety nine rupees"),
    ("500 Rs", "five hundred rupees"),
    ("$1.2 million", "one point two million dollars"),
    ("ரூ.500", "five hundred rupees"),
    ("₹500-க்கு", "five hundred rupees-க்கு"),
    ("1,00,00,000", "one crore"),
    # fractions with units
    ("3/4 kg", "three quarters of a kilogram"),
    ("1/2 km", "half a kilometer"),
    # dates
    ("21/11/2026", "twenty first November two thousand twenty six"),
    ("21 Nov 2026", "twenty first November two thousand twenty six"),
    ("Nov 21, 2026", "November twenty first two thousand twenty six"),
    ("3rd Jan", "third January"),
    ("you may 5 log bulao", "you may five log bulao"),      # 'may' is not a month here
    # times
    ("4:30 PM", "four thirty P M"),
    ("16:30", "four thirty P M"),
    ("00:15", "twelve fifteen A M"),
    ("4.30 pm", "four thirty P M"),
    ("12:00", "twelve o'clock"),
    # IDs: every character, in order
    ("PNR 4521367890", "P N R four five two one three six seven eight nine zero"),
    ("PNR: 452-136-7890", "P N R four five two one three six seven eight nine zero"),
    ("Aadhaar 1234 5678 9012",
     "Aadhaar one two three four five six seven eight nine zero one two"),
    ("1800-123-4567", "one eight zero zero one two three four five six seven"),
    ("KA 05 MN 2024", "K A zero five M N two zero two four"),
    ("MH12AB1234", "M H one two A B one two three four"),
    ("DL-3C-AY-4521", "D L three C A Y four five two one"),
    ("Train 12951", "Train one two nine five one"),
    ("order #45219", "order number four five two one nine"),
    ("ref no. 99881", "ref number nine nine eight eight one"),
    ("rahul.sharma@okaxis", "rahul dot sharma at ok axis"),
    ("rahul99@ybl", "rahul nine nine at Y B L"),
    ("a.k.sharma99@gmail.com", "A dot K dot sharma nine nine at gmail dot com"),
    ("www.irctc.co.in", "W W W dot irctc dot co dot in"),
    ("call 9876543210", "call nine eight seven six five four three two one zero"),
    # misc
    ("21th", "twenty first"),
    ("1/2", "half"),
    ("24/7", "twenty four by seven"),
    ("COVID-19", "COVID one nine"),
    ("10-15 minutes", "ten to fifteen minutes"),
    ("३ दिन", "three दिन"),                                     # Devanagari digit
    ("meeting-ல 3:30க்கு", "meeting-ல three thirtyக்கு"),       # Tamil suffix stays attached
]


def test_cases():
    bad = []
    for raw, want in CASES:
        got = normalize_text(raw)
        if got != want:
            bad.append(f"{raw!r}\n    want: {want}\n    got:  {got}")
    assert not bad, "normalizer mismatches:\n" + "\n".join(bad)


def _replies():
    path = os.path.join(PART3, "answers", "answers", "replies.csv")
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_no_digits_reach_tts():
    left = [(r["reply_id"], normalize_text(r["text"])) for r in _replies()
            if re.search(r"[0-9]", normalize_text(r["text"]))]
    assert not left, f"digits survived normalization: {left}"


def test_marked_matches_plain():
    """mark=True must give exactly the same words as the plain output."""
    texts = [r["text"] for r in _replies()] + [raw for raw, _ in CASES]
    for t in texts:
        marked_text = normalize_text(t, mark=True)
        assert strip_marks(marked_text) == normalize_text(t), (t, marked_text)
        plain = normalize_text(t).split()
        marked = [w for w, _ in split_marked(marked_text)]
        assert plain == marked, (t, plain, marked)


def test_marked_flags():
    words = dict(split_marked(normalize_text("Train 12951 ka PNR 4521367890 hai", mark=True)))
    assert words["ka"] is False and words["hai"] is False
    assert words["one"] is True and words["P"] is True


if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except AssertionError as e:
                failed += 1
                print(f"FAIL {name}\n{e}")
    sys.exit(1 if failed else 0)
