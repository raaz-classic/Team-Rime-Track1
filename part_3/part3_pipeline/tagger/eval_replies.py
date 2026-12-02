"""Score word-language decisions on real agent replies (E1 pretrained LID vs E3 tagger).

Each reply goes through the frontend exactly as at inference: normalize_text(mark=True),
then split_marked; words the normalizer produced (numbers, letter names, months)
are not scored, because the fixed lexicon reads them. Every other Latin-script word
is scored against a gold word list (word,gold with gold in HI / EN / NAME).

    python tagger/eval_replies.py --replies answers/answers/replies.csv \
        --gold eval/replies_word_gold_EVAL_ONLY.csv --tagger runs/latest --out eval/replies_eval.json

E1 cannot output NAME, so the report gives (a) accuracy over all words, where E1 is
wrong on every name, and (b) HI/EN accuracy over non-name words, which is E1's fair case.
"""
import argparse
import collections
import csv
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import pipeline as p  # noqa: E402

SHORT = {"HINDI": "HI", "ENGLISH": "EN", "NAME": "NAME"}
WORD = re.compile(r"^[^A-Za-z]*([A-Za-z][A-Za-z']*)")


def bootstrap(per_reply, seed, key, reps=1000):
    """95% CI over replies (Appendix A style SHA-256 draws)."""
    n = len(per_reply)
    vals = []
    for r in range(1, reps + 1):
        ok = tot = 0
        for j in range(n):
            i = int(hashlib.sha256(f"{seed}|bootstrap|{key}|{r}|{j}".encode()).hexdigest(), 16) % n
            ok += per_reply[i][0]
            tot += per_reply[i][1]
        vals.append(ok / tot if tot else 0)
    vals.sort()
    return [round(vals[24], 4), round(vals[974], 4)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replies", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--tagger", required=True)
    ap.add_argument("--out", default="replies_eval.json")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    gold = {r["word"].lower(): r["gold"] for r in csv.DictReader(open(args.gold, encoding="utf-8-sig"))}
    replies = list(csv.DictReader(open(args.replies, encoding="utf-8-sig")))
    report, errors = {}, collections.defaultdict(collections.Counter)
    missing = collections.Counter()
    for lp in ("hi-en", "ta-en"):
        sub = [r for r in replies if r["language_pair"] == lp]
        per = {s: {"all": [], "hien": [], "name": []} for s in ("E1", "E3")}
        conf = {s: collections.Counter() for s in ("E1", "E3")}
        for r in sub:
            pairs = p.split_marked(p.normalize_text(r["text"], mark=True))
            words = [w for w, _ in pairs]
            e1 = [SHORT.get(l, "EN") for _, l in p.identify_words(" ".join(words))]
            e3 = [SHORT.get(l, "EN") for _, l in p.tag_words(words, args.tagger)]
            cnt = {s: {"all": [0, 0], "hien": [0, 0], "name": [0, 0]} for s in ("E1", "E3")}
            for i, (w, from_rules) in enumerate(pairs):
                m = WORD.match(w)
                if from_rules or not m:
                    continue
                c = m.group(1).lower()
                if c not in gold:
                    missing[c] += 1
                    continue
                g = gold[c]
                for s, pred in (("E1", e1[i]), ("E3", e3[i])):
                    ok = int(pred == g)
                    conf[s][(g, pred)] += 1
                    cnt[s]["all"][0] += ok
                    cnt[s]["all"][1] += 1
                    k = "name" if g == "NAME" else "hien"
                    cnt[s][k][0] += ok
                    cnt[s][k][1] += 1
                    if not ok:
                        errors[f"{s} {lp}"][f"{c}: {g}->{pred}"] += 1
            for s in ("E1", "E3"):
                for k in ("all", "hien", "name"):
                    per[s][k].append(tuple(cnt[s][k]))
        res = {"replies": len(sub)}
        for s in ("E1", "E3"):
            out = {}
            for k in ("all", "hien", "name"):
                ok = sum(a for a, _ in per[s][k])
                tot = sum(b for _, b in per[s][k])
                out[k] = {"accuracy": round(ok / tot, 4) if tot else None, "words": tot,
                          "ci95": bootstrap(per[s][k], args.seed, f"replies/{lp}/{s}/{k}") if tot else None}
            out["confusion(gold,pred)"] = {f"{g}->{q}": n for (g, q), n in sorted(conf[s].items())}
            res[s] = out
        report[lp] = res
    report["errors"] = {k: v.most_common(25) for k, v in errors.items()}
    report["words_without_gold"] = missing.most_common()
    report["tagger"] = os.path.realpath(args.tagger)
    json.dump(report, open(args.out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    for lp in ("hi-en", "ta-en"):
        for s in ("E1", "E3"):
            r = report[lp][s]
            print(f"{lp} {s}: all={r['all']['accuracy']} {r['all']['ci95']} (n={r['all']['words']}) | "
                  f"HI/EN={r['hien']['accuracy']} {r['hien']['ci95']} | names={r['name']['accuracy']}")
    print("unscored words:", report["words_without_gold"][:10])


if __name__ == "__main__":
    main()
