"""Split raw.jsonl into train / validation / test files, with a held-out set of
homograph tokens the model never sees in training (tests generalisation).

Deterministic: every decision is a SHA-256 of a fixed string, so the same raw file
always gives the same splits.

    python build_splits.py --raw data/raw.jsonl --out data/
Writes train.jsonl, validation.jsonl, test.jsonl, test_unseen.jsonl, splits.json.
Augmentation (lower-casing, dropped punctuation, spelling variants and inserted
normalizer-style spans) is applied to train only.
"""
import argparse
import hashlib
import json
import os
import random
import re

# Spellings people use interchangeably in romanised Hindi.
VARIANTS = {"hai": ["he", "h"], "nahi": ["nahin", "nai"], "kya": ["kia"], "mein": ["me", "mai"],
            "hain": ["hai"], "kyun": ["kyon", "kyu"], "accha": ["acha", "achha"],
            "bahut": ["bohot", "bahot"], "aap": ["ap"], "karna": ["krna"], "raha": ["rha"],
            "kar": ["kr"], "kal": ["kl"], "hoga": ["hga"], "ho": ["hoo"]}

# What the normalizer inserts at inference (number words, letter names). The tagger
# sees them as context; their own labels are ignored ("O") because the fixed
# lexicon reads them.
RULE_SPANS = ["four thirty P M", "rupees two point five lakh", "twenty first November",
              "P N R four five two one three six", "nine eight seven six five four three",
              "ten A M", "U P I I D", "one lakh fifty thousand", "two to three",
              "M H one two A B one two three four", "rahul dot sharma at ok axis"]


FUNCTION_WORDS = {"a", "in", "is", "to", "the", "me", "main", "us", "use", "do", "so", "or",
                  "are", "hi", "ho", "they", "per", "hum", "ya", "ha", "hey", "ma", "lo",
                  "log", "pi", "tab", "nah"}


def h(text):
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest(), 16)


def augment(row, rng):
    out = []
    words, labels = list(row["words"]), list(row["labels"])
    t = row.get("target_index")

    if rng.random() < 0.5:                                   # all lower-case
        out.append(dict(row, words=[w.lower() for w in words], id=row["id"] + "_lc"))
    if rng.random() < 0.4:                                   # punctuation dropped
        stripped = [re.sub(r"[,.!?;:]+$", "", w) or w for w in words]
        out.append(dict(row, words=stripped, id=row["id"] + "_np"))
    swapped = [rng.choice(VARIANTS[w.lower()]) if w.lower() in VARIANTS and rng.random() < 0.5
               and i != t else w for i, w in enumerate(words)]
    if swapped != words:
        out.append(dict(row, words=swapped, id=row["id"] + "_sp"))
    if rng.random() < 0.4:                                   # normalizer span inserted
        span = rng.choice(RULE_SPANS).split()
        pos = rng.randrange(len(words) + 1)
        new_t = t + len(span) if t is not None and t >= pos else t
        out.append(dict(row, words=words[:pos] + span + words[pos:],
                        labels=labels[:pos] + ["O"] * len(span) + labels[pos:],
                        target_index=new_t, id=row["id"] + "_rs"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw.jsonl")
    ap.add_argument("--out", default="data")
    ap.add_argument("--unseen-share", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--unseen-tokens", default=None,
                    help="comma-separated held-out tokens (fixes test_unseen across training rounds)")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.raw, encoding="utf-8")]
    tokens = sorted({r["target_token"] for r in rows if r["target_token"]})
    if args.unseen_tokens is not None:
        unseen = sorted(t for t in args.unseen_tokens.split(",") if t)
    else:
        # Function words occur in almost every sentence (and 'the' is the PS's own
        # example), so they are always trained on; held-out tokens are content words.
        pool = [t for t in tokens if t not in FUNCTION_WORDS]
        unseen = sorted(t for t in pool if h(f"{args.seed}|unseen|{t}") % 1000 < args.unseen_share * 1000)

    split = {"train": [], "validation": [], "test": [], "test_unseen": []}
    for r in rows:
        words_low = {re.sub(r"\W", "", w.lower()) for w in r["words"]}
        if r["target_token"] in unseen or words_low & set(unseen):
            split["test_unseen"].append(r)          # unseen tokens never reach training
            continue
        b = h(f"{args.seed}|split|{r['id']}") % 100
        split["train" if b < 80 else "validation" if b < 90 else "test"].append(r)

    rng = random.Random(args.seed)
    aug = [a for r in split["train"] for a in augment(r, rng)]
    split["train"] += aug

    os.makedirs(args.out, exist_ok=True)
    for name, rs in split.items():
        with open(os.path.join(args.out, f"{name}.jsonl"), "w", encoding="utf-8") as f:
            for r in rs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    info = {"unseen_tokens": unseen, "sizes": {k: len(v) for k, v in split.items()},
            "augmented_train_rows": len(aug), "seed": args.seed}
    json.dump(info, open(os.path.join(args.out, "splits.json"), "w"), indent=2)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
