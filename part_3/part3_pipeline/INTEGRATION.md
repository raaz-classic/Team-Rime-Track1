# Part 3 frontend: integrating the trained word tagger

The frontend turns a raw agent reply into the text the Svara voice reads:

```
reply ─► normalize_text (pipeline.py)          numbers, money, dates, times, IDs, emails → words
      ─► word tagger (the trained MuRIL model)  each remaining word → ENGLISH / HINDI / NAME
      ─► render (usage.py + reading_lexicon.py) one script per reply: Devanagari (hi-en) or Tamil (ta-en)
```

## 1. Files

| File | What it does |
|---|---|
| `pipeline.py` | Normalizer, tagger loading (`tag_words`), transliteration, G2P, IPA → script. All HF models pinned to exact commits (`REVISIONS`) |
| `usage.py` | The frontend: `Frontend` class and a command-line tool |
| `reading_lexicon.py` | Fixed readings: letter names, number words, lakh/crore, months, common agent words |
| `homonyms.csv` | The ambiguous words and their Hindi spellings |
| `tests/test_normalizer.py` | Normalizer regression tests (pure Python, no models) |
| `eval/homograph_testset_source.txt` + `tagger/eval_testset.py` | Test set for the tagger (141 replies); see section 5 |

## 2. Install

Follow **README.md** (Linux, Windows via WSL2, or macOS). It gives the exact steps, in order:
Python 3.10, `pip==24.0`, `torch==2.5.1` with `torchaudio==2.5.1` from the same index, then
`requirements_lock.txt`. Then check with:

```bash
python -X utf8 tests/test_normalizer.py                  # expect 4 x PASS
```

fairseq (pulled in by `ai4bharat-transliteration`) does not install on native Windows. Use WSL2 with Ubuntu.

## 3. Put the model in place

Unzip `tagger_model_round002.zip` next to these files, so you have `tagger_model_round002/model.safetensors`.
Check it's the right checkpoint:

```bash
sha256sum tagger_model_round002/model.safetensors
# 02c0ee90f0e944c832659956aec49f5d8685300ed4b8ee42a0c04c485789bb22
```

## 4. Use it

Command line (CSV with columns `reply_id, language_pair, text`):

```bash
python -X utf8 usage.py --mode tagger --tagger tagger_model_round002 \
    --replies answers/answers/replies.csv --out outputs/E3_frontend.json
```

Writes `{reply_id: text}` plus `*.trace.json` (every word's label and route) and `*.manifest.json`
(code and model hashes). It stops if any output is empty or still contains digits.

From Python:

```python
from usage import Frontend
fe = Frontend(mode="tagger", tagger_dir="tagger_model_round002")
text, lang_pair, trace = fe.convert("Aarav ji, aapka ₹2.5 lakh ka loan approve ho gaya hai.", "hi-en")
```

Only the tagger alone:

```python
import pipeline as p
p.tag_words("Please check the status, kal aap branch mein the?".split(), "tagger_model_round002")
# [('Please','ENGLISH'), ..., ('the','ENGLISH'), ..., ('the?','HINDI')]
```

**Important:** read the tagger through `pipeline.tag_words`. It labels each word from its **first
sub-token**, which is how the model was trained. The Hugging Face `pipeline("token-classification",
aggregation_strategy="simple")` combines sub-tokens differently and gives different answers.

Modes for the controlled comparison (everything except the word-language decision is identical):

| `--mode` | Word-language decision |
|---|---|
| `lid` | E1: pretrained `PhysicsWallahAI/muril-hinglish-lid` (the tagger's starting checkpoint) |
| `lid_qwen` | E2: E1 + prompted Qwen2.5-7B-Instruct for `homonyms.csv` words (needs ~9 GB GPU) |
| `tagger` | E3: the trained tagger |

## 5. Check the integration

```bash
python -X utf8 tagger/eval_testset.py --source eval/homograph_testset_source.txt \
    --taggers tagger_model_round002 --out eval/testset_eval.json
```

Expected for this checkpoint: ambiguous words seen in training ≈ 95% (pretrained E1 ≈ 85.5%),
ambiguous words never seen ≈ 62%, names labelled NAME 0% (names are not trained yet).
Matching numbers mean the model and the code are wired correctly.

## 6. What changed in the normalizer in this version

Money is read **number first**, as people say it on a call:
`₹18,500` → "eighteen thousand five hundred rupees", `₹10.50` → "ten rupees and fifty paise",
`₹0.50` → "fifty paise". Appendix B accepts either order; all 40 amounts in our accepted-readings
file accept the new order. Set `pipeline.CURRENCY_WORD_FIRST = True` for the old
"rupees eighteen thousand…" order. Fractions with units are read too: `3/4 kg` →
"three quarters of a kilogram".

## 7. Known limits

* Names are never labelled NAME by this checkpoint. Hindi-English names often get HINDI, which
  routes them to Devanagari transliteration (fine); Tamil-English names go to the English G2P.
* Ambiguous words never seen in training (e.g. *par* in "at par", *jab* in "booster jab") are
  mostly read as Hindi.
* The Tamil spellings in `reading_lexicon.py` have not been checked by a native speaker yet.
