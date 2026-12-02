"""Homograph / name test set: build, validate and score E1 vs E3.

Source: eval/homograph_testset_source.txt, one reply per line:
    id | lang_pair | group | text with {word|HI} {word|EN} {Name|NAME} annotations
Only annotated words are scored. Each reply runs through the frontend as at
inference (normalize_text(mark=True) -> split_marked), so numbers, IDs and times
are present exactly as the deployed tagger will see them.

Groups: A_seen (homographs in training), B_heldout (held out of training),
C_new (ambiguous words never in homonyms.csv), D_names (names/places/brands).

    python tagger/eval_testset.py --source eval/homograph_testset_source.txt \
        --taggers runs/round_001/model runs/round_002/model \
        --train-glob "muril_training_data/batch_*_training_ready.csv" --out eval/testset_eval.json

--validate-only checks annotations and leakage without loading any model.
"""
import argparse
import collections
import csv
import glob
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import pipeline as p  # noqa: E402

ANN = re.compile(r"\{([^{}|]+)\|(HI|EN|NAME)\}")
WORD = re.compile(r"^[^A-Za-z]*([A-Za-z][A-Za-z']*)")
SHORT = {"HINDI": "HI", "ENGLISH": "EN", "NAME": "NAME"}


def core(tok):
    m = WORD.match(tok)
    return m.group(1).lower() if m else None


def parse(path):
    items = []
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        iid, lp, group, marked = [x.strip() for x in line.split("|", 3)]
        text = ANN.sub(lambda m: m.group(1), marked)
        # occurrence index of each annotated word among the raw tokens with the same core
        anns, seen = [], collections.Counter()
        for tok in re.split(r"\s+", marked.strip()):
            m = ANN.search(tok)
            plain = ANN.sub(lambda x: x.group(1), tok)
            c = core(plain)
            if c is None:
                continue
            seen[c] += 1
            if m:
                anns.append({"word": m.group(1), "core": c, "k": seen[c], "gold": m.group(2)})
        items.append({"id": iid, "lang_pair": lp, "group": group, "text": text, "annotations": anns})
    return items


def locate(item):
    """Map each annotation to its index in the normalized word list (non-rule words only)."""
    pairs = p.split_marked(p.normalize_text(item["text"], mark=True))
    words = [w for w, _ in pairs]
    positions = collections.defaultdict(list)
    for i, (w, from_rules) in enumerate(pairs):
        c = core(w)
        if c and not from_rules:
            positions[c].append(i)
    out, problems = [], []
    for a in item["annotations"]:
        pos = positions.get(a["core"], [])
        if len(pos) < a["k"]:
            problems.append(f"{item['id']}: '{a['word']}' #{a['k']} not found after normalization")
            continue
        out.append(dict(a, index=pos[a["k"] - 1]))
    return words, out, problems


def leakage(items, train_glob):
    if not train_glob:
        return []
    norm = lambda s: re.sub(r"\W+", " ", s.lower()).strip()
    train = set()
    for f in glob.glob(train_glob):
        for r in csv.DictReader(open(f, encoding="utf-8-sig")):
            s = r.get("sentence") or r.get("tokens") or ""
            train.add(norm(s))
    return [it["id"] for it in items if norm(it["text"]) in train]


def bootstrap(per_item, seed, key, reps=1000):
    n = len(per_item)
    if not n:
        return None
    vals = []
    for r in range(1, reps + 1):
        ok = tot = 0
        for j in range(n):
            i = int(hashlib.sha256(f"{seed}|bootstrap|{key}|{r}|{j}".encode()).hexdigest(), 16) % n
            ok += per_item[i][0]
            tot += per_item[i][1]
        vals.append(ok / tot if tot else 0.0)
    vals.sort()
    return [round(vals[24], 4), round(vals[974], 4)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True)
    ap.add_argument("--taggers", nargs="*", default=[])
    ap.add_argument("--train-glob", default=None)
    ap.add_argument("--out", default="testset_eval.json")
    ap.add_argument("--csv-out", default=None, help="write the built test set (text + annotations) here")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--validate-only", action="store_true")
    args = ap.parse_args()

    items = parse(args.source)
    located, problems = [], []
    for it in items:
        words, anns, prob = locate(it)
        problems += prob
        located.append((it, words, anns))
    n_ann = collections.Counter((it["group"], a["gold"]) for it, _, anns in located for a in anns)
    print(f"{len(items)} replies, {sum(n_ann.values())} scored words:",
          dict(sorted(n_ann.items())))
    leaks = leakage(items, args.train_glob)
    print("annotation problems:", problems or "none")
    print("test replies found in training data:", leaks or "none")
    if args.csv_out:
        with open(args.csv_out, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["id", "lang_pair", "group", "text", "scored_words"])
            for it, _, anns in located:
                w.writerow([it["id"], it["lang_pair"], it["group"], it["text"],
                            "; ".join(f"{a['word']}={a['gold']}" for a in anns)])
    if problems:
        raise SystemExit("fix the annotation problems first")
    if args.validate_only:
        return

    systems = [("E1_pretrained", None)] + [(f"E3_{os.path.basename(os.path.dirname(os.path.abspath(t))) or t}", t)
                                             for t in args.taggers]
    preds = {}
    for name, path in systems:
        preds[name] = []
        for it, words, anns in located:
            labs = (p.identify_words(" ".join(words)) if path is None else p.tag_words(words, path))
            preds[name].append([SHORT.get(l, "EN") for _, l in labs])

    def bucket(it, a):
        if it["group"] == "D_names":
            return f"D_names/{it['lang_pair']}"
        return f"{it['group']}/{a['gold']}"

    report = {"items": len(items), "scored_words": dict(sorted((f"{g}/{s}", n) for (g, s), n in n_ann.items())),
              "systems": {}}
    for name, _ in systems:
        per = collections.defaultdict(list)          # bucket -> [(ok, tot) per item]
        route = collections.defaultdict(list)        # hi-en names: NAME or HI both route to Hindi transliteration
        errors = collections.Counter()
        for (it, words, anns), pr in zip(located, preds[name]):
            cnt = collections.defaultdict(lambda: [0, 0])
            rcnt = [0, 0]
            for a in anns:
                y = pr[a["index"]]
                ok = int(y == a["gold"])
                b = bucket(it, a)
                cnt[b][0] += ok
                cnt[b][1] += 1
                g = it["group"][0] + "_all"
                cnt[g][0] += ok
                cnt[g][1] += 1
                if not ok:
                    errors[f"{it['id']} {a['word']}: {a['gold']}->{y}"] += 1
                if it["group"] == "D_names" and it["lang_pair"] == "hi-en" and a["gold"] == "NAME":
                    rcnt[0] += int(y in ("NAME", "HI"))
                    rcnt[1] += 1
            for b, v in cnt.items():
                per[b].append(tuple(v))
            if rcnt[1]:
                route["D_names/hi-en name->Hindi route"].append(tuple(rcnt))
        res = {}
        for b, lst in sorted(list(per.items()) + list(route.items())):
            ok, tot = sum(x for x, _ in lst), sum(y for _, y in lst)
            res[b] = {"accuracy": round(ok / tot, 4) if tot else None, "n": tot,
                      "ci95": bootstrap(lst, args.seed, f"testset/{name}/{b}")}
        res["errors"] = [e for e, _ in errors.most_common()]
        report["systems"][name] = res

    json.dump(report, open(args.out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    buckets = sorted({b for s in report["systems"].values() for b in s if b != "errors"})
    names = [n for n, _ in systems]
    print("\n" + f"{'bucket':38}" + "".join(f"{n[:22]:>26}" for n in names))
    for b in buckets:
        row = f"{b:38}"
        for n in names:
            r = report["systems"][n].get(b)
            row += f"{'':>26}" if not r else f"{r['accuracy']:>8.1%} [{r['ci95'][0]:.2f}-{r['ci95'][1]:.2f}] n={r['n']:<3}"
        print(row)
    print("\nwrote", args.out)


if __name__ == "__main__":
    main()
