"""Check that every frontend output is in ONE Indian script.

    python -X utf8 check_scripts.py --outputs outputs/E3_frontend.json --replies answers/answers/replies.csv

For each reply the expected script is Devanagari for hi-en and Tamil for ta-en.
A reply FAILS if it contains:
  * Latin letters (English left unconverted),
  * digits,
  * the other Indian script (Tamil in a hi-en reply, or Devanagari in a ta-en reply),
  * no letters at all (empty output).
Exit code 0 = all replies pass, 1 = at least one fails.
"""
import argparse
import csv
import json
import re
import sys

DEVA = re.compile(r"[ऀ-ॿ]")
TAML = re.compile(r"[஀-௿]")
LATIN = re.compile(r"[A-Za-z]")
DIGIT = re.compile(r"[0-9०-९௦-௯]")


def check(text, lang_pair):
    want, other = (DEVA, TAML) if lang_pair == "hi-en" else (TAML, DEVA)
    problems = []
    if not text.strip():
        problems.append("empty")
    if LATIN.search(text):
        problems.append("latin:" + ",".join(sorted(set(LATIN.findall(text)))[:8]))
    if DIGIT.search(text):
        problems.append("digits")
    if other.search(text):
        problems.append("wrong script")
    if not want.search(text) and text.strip():
        problems.append("no " + ("Devanagari" if want is DEVA else "Tamil"))
    return problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", required=True, help="JSON {reply_id: text} written by usage.py")
    ap.add_argument("--replies", required=True, help="CSV with reply_id, language_pair")
    args = ap.parse_args()

    with open(args.outputs, encoding="utf-8") as f:
        outputs = json.load(f)
    with open(args.replies, encoding="utf-8-sig") as f:
        lang = {r["reply_id"]: r.get("language_pair") or "hi-en" for r in csv.DictReader(f)}

    failed = {}
    for rid, text in outputs.items():
        problems = check(text, lang.get(rid, "hi-en"))
        if problems:
            failed[rid] = problems

    total = len(outputs)
    print(f"replies checked: {total}")
    print(f"single-script and clean: {total - len(failed)}")
    print(f"failed: {len(failed)}")
    for rid, probs in list(failed.items())[:50]:
        print(f"  {rid} [{lang.get(rid)}]: {', '.join(probs)}")
        print(f"      {outputs[rid]}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
