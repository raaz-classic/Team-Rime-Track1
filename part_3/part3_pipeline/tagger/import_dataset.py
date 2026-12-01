"""Convert an existing word-labelled dataset into raw.jsonl for build_splits.py.

Use this instead of gen_tagger_data.py when you already have training data.
Accepted input formats (auto-detected from the extension, or --format):

  jsonl   one object per line with words + labels, under any of these keys:
            {"words": [...], "labels": [...]}            {"tokens": [...], "tags": [...]}
            {"words": [[word, label], ...]}               {"sentence": "...", "labels": [...]}
  conll   one "word<TAB or space>label" per line, blank line between sentences
  csv     columns sentence/text and labels (labels space-separated, one per word)

Labels are mapped case-insensitively:
  HI    hi, hin, hindi, hin_latn, h          EN  en, eng, english, e
  NAME  name, ne, ner, per, person, org, loc, brand, b-per, i-per ...
  O     anything else (punctuation, other, univ, mixed, Tamil script ...) -> ignored by the loss

Each row gets target_index = the first word found in homonyms.csv (so the hard
words get the higher loss weight), and rows whose sentence appears in your own
Part 3 test set (replies.csv) are dropped to avoid leakage.

    python import_dataset.py --input my_data.jsonl --homonyms ../homonyms.csv \
        --exclude ../answers/answers/replies.csv --out data/raw.jsonl
"""
import argparse
import csv
import hashlib
import json
import os
import re
from collections import Counter

HI = {"hi", "hin", "hindi", "hin_latn", "h", "hi-latn"}
EN = {"en", "eng", "english", "e", "en-latn"}
NAME = {"name", "ne", "ner", "per", "person", "org", "loc", "brand", "names", "nam"}
# 'lang1' / 'lang2' (CALCS / LinCE scheme) are set by --lang1 / --lang2. In LinCE
# lid_hineng, lang1 = English and lang2 = Hindi. 'ambiguous', 'mixed', 'fw', 'other',
# 'unk', 'ot' all become O (ignored by the loss).
TAMIL = re.compile(r"[஀-௿]")
DEVA = re.compile(r"[ऀ-ॿ]")


def map_label(lab, word):
    l = str(lab).strip().lower()
    l = re.sub(r"^[bi]-", "", l)
    if not re.search(r"[A-Za-z]", word):
        return "O"                          # non-Latin words are not decided by the tagger
    if l in HI:
        return "HI"
    if l in EN:
        return "EN"
    if l in NAME:
        return "NAME"
    return "O"


def from_jsonl(path):
    for line in open(path, encoding="utf-8-sig"):
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        if "source" in obj and "target" in obj and "words" not in obj:
            # Transliteration pair: romanised source -> target with Hindi words in
            # Devanagari and English words left in Latin. Label = script of the
            # aligned target word. Only used when both sides have the same words.
            src, tgt = obj["source"].split(), obj["target"].split()
            if len(src) != len(tgt):
                yield src, None, obj
                continue
            yield src, ["HI" if DEVA.search(t) else "EN" if re.search(r"[A-Za-z]", t) else "O"
                        for t in tgt], obj
            continue
        words = obj.get("words") or obj.get("tokens")
        labels = obj.get("labels") or obj.get("tags") or obj.get("lid") or obj.get("langs")
        if words and isinstance(words[0], (list, tuple)):
            words, labels = [w for w, _ in words], [l for _, l in words]
        if words is None and "sentence" in obj:
            words = obj["sentence"].split()
        if isinstance(labels, str):
            labels = labels.split()
        yield words, labels, obj


def from_conll(path):
    words, labels = [], []
    for line in open(path, encoding="utf-8-sig"):
        line = line.rstrip("\n")
        if not line.strip():
            if words:
                yield words, labels, {}
            words, labels = [], []
            continue
        if line.startswith("#"):
            continue
        parts = re.split(r"\t| +", line.strip())
        words.append(parts[0])
        labels.append(parts[-1] if len(parts) > 1 else "O")
    if words:
        yield words, labels, {}


def from_csv(path, text_col, label_col):
    """CSV with a text column and space-separated labels. If --text-col is not a
    column but 'tokens' is (the batch_NNN.csv format), 'tokens' is used."""
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            col = text_col if text_col in r else "tokens"
            # A corrected file (batch_NNN_training_ready.csv) keeps its labels in
            # 'corrected_labels'; those always win over the generator's 'labels'.
            lcol = "corrected_labels" if "corrected_labels" in r else label_col
            yield r[col].split(), r[lcol].split(), r


SENSE_WORDS = {"HINDI": "HI", "HI": "HI", "ENGLISH": "EN", "EN": "EN"}


class LidRelabeler:
    """Replaces the generator's labels on NON-target words with the pretrained
    muril-hinglish-lid labels (an open model; the same checkpoint E1 uses).
    Generators label function words badly (hai/ke/kar as EN); the pretrained LID
    does not. Target words keep their sense-controlled label; NAME and O stay."""

    def __init__(self, part3_dir):
        import sys
        sys.path.insert(0, os.path.abspath(part3_dir))
        import pipeline
        self.p = pipeline

    def __call__(self, words, labels, target):
        lid = [{"HINDI": "HI", "ENGLISH": "EN"}.get(l) for _, l in self.p.identify_words(" ".join(words))]
        out, changed = [], 0
        for i, (lab, new) in enumerate(zip(labels, lid)):
            if i != target and lab in ("HI", "EN") and new and new != lab:
                out.append(new)
                changed += 1
            else:
                out.append(lab)
        return out, changed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--format", choices=["jsonl", "conll", "csv"], default=None)
    ap.add_argument("--text-col", default="sentence")
    ap.add_argument("--label-col", default="labels")
    ap.add_argument("--homonyms", default="../homonyms.csv")
    ap.add_argument("--exclude", default="../answers/answers/replies.csv",
                    help="your own test-set replies; overlapping sentences are dropped")
    ap.add_argument("--source-name", default="imported")
    ap.add_argument("--out", default="data/raw.jsonl")
    ap.add_argument("--lang1", choices=["EN", "HI"], default="EN",
                    help="meaning of the CALCS label 'lang1' (LinCE lid_hineng: EN)")
    ap.add_argument("--lang2", choices=["EN", "HI"], default="HI",
                    help="meaning of the CALCS label 'lang2' (LinCE lid_hineng: HI)")
    ap.add_argument("--latin-only", action="store_true",
                    help="drop sentences containing Devanagari (the tagger sees romanised Hindi)")
    ap.add_argument("--relabel-lid", action="store_true",
                    help="relabel non-target words of hi-en rows with the pretrained MuRIL LID "
                         "(use for model-generated batches; not for human-annotated corpora)")
    ap.add_argument("--part3", default="..", help="directory with pipeline.py (for --relabel-lid)")
    args = ap.parse_args()
    relabel = LidRelabeler(args.part3) if args.relabel_lid else None
    if args.lang1 == args.lang2:
        raise SystemExit("--lang1 and --lang2 must differ")
    (EN if args.lang1 == "EN" else HI).add("lang1")
    (EN if args.lang2 == "EN" else HI).add("lang2")

    fmt = args.format or {".jsonl": "jsonl", ".json": "jsonl", ".csv": "csv"}.get(
        os.path.splitext(args.input)[1].lower(), "conll")
    reader = {"jsonl": lambda: from_jsonl(args.input), "conll": lambda: from_conll(args.input),
              "csv": lambda: from_csv(args.input, args.text_col, args.label_col)}[fmt]

    with open(args.homonyms, encoding="utf-8-sig") as f:
        homonyms = {r["token"].strip().lower() for r in csv.DictReader(f)}
    excluded = set()
    if args.exclude and os.path.exists(args.exclude):
        with open(args.exclude, encoding="utf-8-sig") as f:
            excluded = {re.sub(r"\W+", " ", r["text"].lower()).strip() for r in csv.DictReader(f)}

    stats, raw_labels, kept, seen = Counter(), Counter(), [], set()
    for words, labels, obj in reader():
        stats["read"] += 1
        if not words or labels is None or len(words) != len(labels):
            stats["dropped_length_mismatch"] += 1
            continue
        if any(" " in w for w in words):
            words = [w.replace(" ", "_") for w in words]
        if args.latin_only and any(DEVA.search(w) for w in words):
            stats["dropped_devanagari"] += 1
            continue
        key = re.sub(r"\W+", " ", " ".join(words).lower()).strip()
        if key in excluded:
            stats["dropped_in_test_set"] += 1
            continue
        if key in seen:
            stats["dropped_duplicate"] += 1
            continue
        seen.add(key)
        raw_labels.update(map(str, labels))
        mapped = [map_label(l, w) for w, l in zip(words, labels)]
        if not any(m in ("HI", "EN", "NAME") for m in mapped):
            stats["dropped_no_latin_labels"] += 1
            continue
        given = str(obj.get("token") or obj.get("target") or "").strip().lower()
        if given:
            # Generated homograph rows name their target ({"token": "the", "sense": "HI"},
            # or CSV columns target / target_label): it must occur exactly once and carry
            # the requested sense, else the row is dropped.
            hits = [i for i, w in enumerate(words) if re.sub(r"\W", "", w.lower()) == given]
            sense = SENSE_WORDS.get(str(obj.get("sense") or obj.get("target_label") or "").upper(), "")
            if len(hits) != 1 or (sense in ("HI", "EN") and mapped[hits[0]] != sense):
                stats["dropped_target_check"] += 1
                continue
            target = hits[0]
        else:
            target = next((i for i, w in enumerate(words)
                           if re.sub(r"\W", "", w.lower()) in homonyms and mapped[i] in ("HI", "EN")), None)
        lp = obj.get("lang_pair") or ("ta-en" if any(TAMIL.search(w) for w in words) else "hi-en")
        if relabel is not None and lp == "hi-en":
            mapped, n = relabel(words, mapped, target)
            stats["relabelled_words"] += n
        sid = hashlib.sha256(" ".join(words).encode("utf-8")).hexdigest()[:16]
        kept.append({"id": sid, "lang_pair": lp, "source": args.source_name, "words": words,
                     "labels": mapped, "target_index": target,
                     "target_token": re.sub(r"\W", "", words[target].lower()) if target is not None else None,
                     "target_sense": mapped[target] if target is not None else None, "domain": None})
    stats["kept"] = len(kept)
    stats["with_homograph"] = sum(r["target_index"] is not None for r in kept)
    stats["mapped_label_counts"] = dict(Counter(l for r in kept for l in r["labels"]))
    # How often each homonyms.csv word occurs in each sense: the number that matters
    # for ambiguity resolution (a word seen in one sense only is learned as a constant).
    sense = Counter((re.sub(r"\W", "", w.lower()), l) for r in kept
                    for w, l in zip(r["words"], r["labels"]) if l in ("HI", "EN"))
    stats["homograph_senses"] = {t: {"HI": sense[(t, "HI")], "EN": sense[(t, "EN")]}
                                 for t in sorted(homonyms) if sense[(t, "HI")] or sense[(t, "EN")]}
    stats["homographs_with_both_senses_ge5"] = sorted(
        t for t, v in stats["homograph_senses"].items() if min(v.values()) >= 5)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    manifest = {"source_file": os.path.basename(args.input), "format": fmt,
                "source_sha256": hashlib.sha256(open(args.input, "rb").read()).hexdigest(),
                "original_label_counts": dict(raw_labels.most_common(30)), "stats": dict(stats),
                "output_sha256": hashlib.sha256(open(args.out, "rb").read()).hexdigest()}
    with open(os.path.join(os.path.dirname(os.path.abspath(args.out)), "import_manifest.json"), "w",
              encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    if stats["kept"] == 0:
        raise SystemExit("nothing kept: check --format and the label names printed above")


if __name__ == "__main__":
    main()
