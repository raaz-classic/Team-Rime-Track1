"""Intrinsic evaluation of the word-language decision: E1 vs E2 vs E3.

    E1  lid        pretrained PhysicsWallahAI/muril-hinglish-lid, unchanged
    E2  lid_qwen   E1 + prompted Qwen2.5-7B-Instruct for homonyms.csv words (the
                   pre-audit system)
    E3  tagger     the team's fine-tuned tagger (same starting checkpoint as E1)

Same sentences, same words, same scoring for every system. Reports, per split:
  word_acc       accuracy over every Latin-script word with a gold/silver label
  homograph_acc  accuracy on the requested-sense target word (gold labels)
  name_f1        F1 of the NAME label (E1/E2 never predict NAME)
with a 95% bootstrap CI over sentences (1,000 SHA-256 draws, Appendix A style).

    python eval_tagger.py --data data --tagger tagger_model --systems lid,tagger
    python eval_tagger.py ... --systems lid,lid_qwen,tagger      # needs ~9 GB VRAM more
Run from the part3/ directory (or pass --part3), so pipeline.py can be imported.
"""
import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time

SPLITS = ("test", "test_unseen")
TO_SHORT = {"ENGLISH": "EN", "HINDI": "HI", "NAME": "NAME"}


def core(w):
    return re.sub(r"^\W+|\W+$", "", w).lower()


def predict(system, rows, p, tagger_dir, homonyms):
    out = []
    for k, r in enumerate(rows):
        words = r["words"]
        if system == "tagger":
            labs = [TO_SHORT.get(l, "EN") for _, l in p.tag_words(words, tagger_dir)]
        else:
            labs = [TO_SHORT.get(l, "EN") for _, l in p.identify_words(" ".join(words))]
            if system == "lid_qwen":
                tok, model, dev = p.load_qwen()
                for i, w in enumerate(words):
                    c = core(w)
                    if c in homonyms:
                        slot = " ".join(words[:i] + ["[[ ? ]]"] + words[i + 1:])
                        hindi = homonyms[c]
                        choice = p._pick_language(tok, model, dev, slot, re.sub(r"\W", "", w), hindi)
                        labs[i] = "HI" if choice == hindi else "EN"
        out.append(labs)
        if (k + 1) % 200 == 0:
            print(f"    {system}: {k + 1}/{len(rows)}", flush=True)
    return out


def per_sentence_counts(row, pred):
    c = {"w_ok": 0, "w_n": 0, "h_ok": 0, "h_n": 0, "tp": 0, "fp": 0, "fn": 0}
    for i, (g, y) in enumerate(zip(row["labels"], pred)):
        if g not in ("EN", "HI", "NAME"):
            continue
        c["w_n"] += 1
        c["w_ok"] += g == y
        c["tp"] += g == "NAME" and y == "NAME"
        c["fp"] += g != "NAME" and y == "NAME"
        c["fn"] += g == "NAME" and y != "NAME"
    t = row.get("target_index")
    if t is not None:
        c["h_n"], c["h_ok"] = 1, int(pred[t] == row["labels"][t])
    return c


def measures(counts):
    s = {k: sum(c[k] for c in counts) for k in counts[0]} if counts else {}
    f1d = 2 * s.get("tp", 0) + s.get("fp", 0) + s.get("fn", 0)
    return {"word_acc": s["w_ok"] / s["w_n"] if s.get("w_n") else None,
            "homograph_acc": s["h_ok"] / s["h_n"] if s.get("h_n") else None,
            "name_f1": 2 * s["tp"] / f1d if f1d else None,
            "n_sentences": len(counts), "n_words": s.get("w_n"), "n_homographs": s.get("h_n")}


def bootstrap(counts, key, seed, reps=1000):
    n = len(counts)
    if n == 0:
        return None
    vals = []
    for r in range(1, reps + 1):
        sample = [counts[int(hashlib.sha256(f"{seed}|bootstrap|{key}|{r}|{j}".encode()).hexdigest(), 16) % n]
                  for j in range(n)]
        vals.append(measures(sample))
    out = {}
    for m in ("word_acc", "homograph_acc", "name_f1"):
        v = sorted(x[m] for x in vals if x[m] is not None)
        out[m] = [v[24], v[974]] if len(v) == reps else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--tagger", default="tagger_model")
    ap.add_argument("--systems", default="lid,tagger")
    ap.add_argument("--homonyms", default="homonyms.csv")
    ap.add_argument("--part3", default=".", help="directory containing pipeline.py")
    ap.add_argument("--out", default="tagger_eval.json")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    sys.path.insert(0, os.path.abspath(args.part3))
    import pipeline as p

    with open(args.homonyms, encoding="utf-8-sig") as f:
        homonyms = {r["token"].strip().lower(): r["hindi_script"].strip() for r in csv.DictReader(f)}

    report = {"systems": {}, "seed": args.seed}
    for split in SPLITS:
        path = os.path.join(args.data, f"{split}.jsonl")
        if not os.path.exists(path):
            continue
        rows = [json.loads(l) for l in open(path, encoding="utf-8")]
        rows.sort(key=lambda r: r["id"])                    # fixed item order for the bootstrap
        for system in args.systems.split(","):
            t0 = time.time()
            preds = predict(system, rows, p, args.tagger, homonyms)
            counts = [per_sentence_counts(r, y) for r, y in zip(rows, preds)]
            res = measures(counts)
            res["ci95"] = bootstrap(counts, f"tagger/{split}", args.seed)
            res["seconds"] = round(time.time() - t0, 1)
            for lp in ("hi-en", "ta-en"):
                sub = [c for c, r in zip(counts, rows) if r["lang_pair"] == lp]
                if sub:
                    res[lp] = measures(sub)
            errors = [{"words": r["words"], "gold": r["labels"], "pred": y}
                      for r, y in zip(rows, preds) if r["labels"] != y][:50]
            res["example_errors"] = errors
            report["systems"].setdefault(system, {})[split] = res
            print(f"{split:12} {system:9} word_acc={res['word_acc']}  homograph_acc={res['homograph_acc']}"
                  f"  name_f1={res['name_f1']}  ci={res['ci95']}")
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
