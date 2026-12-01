"""Part 3 frontend: raw agent reply -> text for the Svara voice system.

    reply --normalize_text(mark=True)--> words, each flagged "from rules" or not
          --word-language decision (--mode)--> ENGLISH / HINDI / NAME per word
          --render--> one Indian script per reply (Devanagari for hi-en, Tamil for ta-en)

Modes (the controlled comparison; everything except the decision is identical):
    lid        E1  pretrained PhysicsWallahAI/muril-hinglish-lid, no resolver
    lid_qwen   E2  E1 + prompted Qwen2.5-7B-Instruct for homonyms.csv words
    tagger     E3  the team's fine-tuned word tagger (tagger/train_tagger.py)

Rendering, by priority:
    rule word (number words, lakh, months, 'at', 'dot') -> reading_lexicon.RULE_WORDS
    single capital letter                              -> reading_lexicon.LETTERS
    HINDI                                              -> homonyms.csv spelling, else IndicXlit hi
    NAME                                               -> IndicXlit (hi or ta)
    ENGLISH                                            -> reading_lexicon.DOMAIN, else
                                                          charsiu G2P + us_ipa_for_indian_script
                                                          (--english latin keeps Latin letters)

Example:
    python usage.py --replies answers/answers/replies.csv --mode tagger \
        --tagger tagger/tagger_model --out outputs/E3_frontend.json
Input CSV columns: reply_id, language_pair (hi-en / ta-en, optional), text.
"""
import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pipeline as p  # noqa: E402
from reading_lexicon import DOMAIN, LETTERS, RULE_WORDS, lookup  # noqa: E402

INDIC = "ऀ-ॿ஀-௿"
WORD = re.compile(r"^([^A-Za-z]*?)([A-Za-z][A-Za-z']*)(.*)$")
TAMIL = re.compile(r"[஀-௿]")


def file_sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


class Frontend:
    def __init__(self, mode, tagger_dir=None, english="g2p", homonyms_csv=None):
        if mode not in ("lid", "lid_qwen", "tagger"):
            raise ValueError(f"unknown mode {mode}")
        if mode == "tagger" and not (tagger_dir and os.path.isdir(tagger_dir)):
            raise FileNotFoundError(f"--tagger directory not found: {tagger_dir}")
        self.mode, self.tagger_dir, self.english = mode, tagger_dir, english
        path = homonyms_csv or os.path.join(HERE, "homonyms.csv")
        with open(path, encoding="utf-8-sig") as f:
            self.homonyms = {r["token"].strip().lower(): r["hindi_script"].strip()
                             for r in csv.DictReader(f) if r["token"].strip()}
        self._xlit = {}

    # ------------------------------------------------------------ helpers
    def xlit(self, word, lang):
        if lang not in self._xlit:
            self._xlit[lang] = p.HindiTransliterator(lang=lang)
        return self._xlit[lang].transliterate(word)

    def decide(self, words, flags, lang_pair):
        """One label per word: ENGLISH / HINDI / NAME."""
        if self.mode == "tagger":
            return [lab for _, lab in p.tag_words(words, self.tagger_dir)]
        if lang_pair == "ta-en":
            return ["ENGLISH"] * len(words)       # pre-audit behaviour: no LID for ta-en
        labels = [lab for _, lab in p.identify_words(" ".join(words))]
        if self.mode == "lid_qwen":
            tok = model = dev = None
            for i, (w, from_rules) in enumerate(zip(words, flags)):
                m = WORD.match(w)
                c = m.group(2).lower() if m else ""
                if from_rules or c not in self.homonyms:
                    continue
                if tok is None:
                    tok, model, dev = p.load_qwen()
                slot = " ".join(words[:i] + ["[[ ? ]]"] + words[i + 1:])
                hindi = self.homonyms[c]
                pick = p._pick_language(tok, model, dev, slot, m.group(2), hindi)
                labels[i] = "HINDI" if pick == hindi else "ENGLISH"
        return labels

    def route(self, core, from_rules, label, script):
        """Return ('text', value) for a fixed reading, or ('g2p', word) when the
        English G2P has to be run (batched later)."""
        if from_rules:
            fixed = lookup(RULE_WORDS, core, script) or lookup(RULE_WORDS, core.lower(), script)
            if fixed:
                return "text", fixed
        if len(core) == 1 and (core.isupper() or from_rules):
            return "text", lookup(LETTERS, core.upper(), script)
        low = core.lower()
        # Rule words that are not in the lexicon (e.g. 'rahul' from an e-mail ID)
        # are decided like any other word.
        if label == "HINDI" and script == "deva":
            return "text", self.homonyms.get(low) or self.xlit(core, "hi")
        if label == "NAME":
            return "text", self.xlit(core, "hi" if script == "deva" else "ta")
        if self.english == "latin":
            return "text", core
        dom = lookup(DOMAIN, low, script)
        if dom:
            return "text", dom
        return "g2p", low

    # ------------------------------------------------------------ main
    def convert(self, text, lang_pair=None):
        if lang_pair not in ("hi-en", "ta-en"):
            lang_pair = "ta-en" if TAMIL.search(text) else "hi-en"
        script = "deva" if lang_pair == "hi-en" else "taml"
        pairs = p.split_marked(p.normalize_text(text, mark=True))
        words = [w for w, _ in pairs]
        flags = [f for _, f in pairs]
        labels = self.decide(words, flags, lang_pair)

        plan = []       # per word: (pre, [(kind, value)], rest)
        for w, from_rules, label in zip(words, flags, labels):
            m = WORD.match(w)
            if not m:
                plan.append((w, [], ""))
                continue
            pre, core, rest = m.groups()
            pieces = [core]
            if re.search(r"[A-Za-z]", rest):        # 'e-mail', 'check-in': read each part
                pieces = [x for x in re.split(r"[-']", core + rest) if x]
                rest = ""
            rest = re.sub(r"^-(?=[" + INDIC + "])", "", rest)   # meeting-ல -> stem + suffix
            plan.append((pre, [self.route(re.sub(r"[^A-Za-z']", "", x) or x, from_rules, label, script)
                               if re.search(r"[A-Za-z]", x) else ("text", x) for x in pieces], rest))

        g2p_words = sorted({v for _, routes, _ in plan for k, v in routes if k == "g2p"})
        ipa = dict(zip(g2p_words, p.get_phonemes_batch(g2p_words))) if g2p_words else {}
        to_script = p.ipa_to_hindi if script == "deva" else p.ipa_to_tamil

        out, trace = [], []
        for (pre, routes, rest), w, f, lab in zip(plan, words, flags, labels):
            if not routes:
                out.append(pre)
                trace.append({"word": w, "out": pre, "route": "kept"})
                continue
            parts = []
            for kind, v in routes:
                parts.append(to_script(p.us_ipa_for_indian_script(ipa[v], v)) if kind == "g2p" else v)
            o = pre + " ".join(parts) + rest
            out.append(o)
            trace.append({"word": w, "from_rules": f, "label": lab, "out": o,
                          "route": "+".join(k for k, _ in routes)})
        return " ".join(out), lang_pair, trace


def read_replies(path, id_col, lang_col, text_col):
    with open(path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    return [(r[id_col], r.get(lang_col), r[text_col]) for r in rows]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--replies", default=os.path.join(HERE, "answers", "answers", "replies.csv"))
    ap.add_argument("--mode", default="tagger", choices=["lid", "lid_qwen", "tagger"])
    default_tagger = next((d for d in (os.path.join(HERE, "tagger_model_round002"),
                                       os.path.join(HERE, "tagger", "tagger_model")) if os.path.isdir(d)),
                          os.path.join(HERE, "tagger_model_round002"))
    ap.add_argument("--tagger", default=default_tagger,
                    help="trained tagger folder (default: tagger_model_round002 next to this file)")
    ap.add_argument("--english", default="g2p", choices=["g2p", "latin"])
    ap.add_argument("--out", required=True, help="JSON {reply_id: text} for synthesize_part3.py")
    ap.add_argument("--id-col", default="reply_id")
    ap.add_argument("--lang-col", default="language_pair")
    ap.add_argument("--text-col", default="text")
    args = ap.parse_args()

    fe = Frontend(args.mode, args.tagger, args.english)
    replies = read_replies(args.replies, args.id_col, args.lang_col, args.text_col)
    assert len({rid for rid, _, _ in replies}) == len(replies), "duplicate reply IDs"

    t0 = time.time()
    res, traces, timings = {}, {}, {}
    for rid, lp, text in replies:
        s = time.time()
        out, lp, trace = fe.convert(text, lp)
        timings[rid] = round(time.time() - s, 4)
        res[rid], traces[rid] = out, {"input": text, "lang_pair": lp, "output": out, "words": trace}
        print(f"{rid}: {out}")

    # Hard checks: one non-empty output per input, no digits reach the voice.
    assert len(res) == len(replies), "missing outputs"
    empty = [k for k, v in res.items() if not v.strip()]
    digits = [k for k, v in res.items() if re.search(r"[0-9]", v)]
    assert not empty, f"empty outputs: {empty}"
    assert not digits, f"digits left in outputs: {digits}"

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    base = os.path.splitext(args.out)[0]
    with open(base + ".trace.json", "w", encoding="utf-8") as f:
        json.dump(traces, f, indent=1, ensure_ascii=False)
    tagger_sha = None
    wf = os.path.join(args.tagger, "model.safetensors")
    if args.mode == "tagger" and os.path.exists(wf):
        tagger_sha = file_sha(wf)
    manifest = {"mode": args.mode, "english": args.english, "replies_file": args.replies,
                "replies_sha256": file_sha(args.replies), "n": len(res),
                "tagger_dir": args.tagger if args.mode == "tagger" else None,
                "tagger_model_sha256": tagger_sha, "revisions": p.REVISIONS,
                "code_sha256": {n: file_sha(os.path.join(HERE, n))
                                for n in ("pipeline.py", "usage.py", "reading_lexicon.py")},
                "output_sha256": file_sha(args.out),
                "seconds_total": round(time.time() - t0, 2), "seconds_per_reply": timings}
    with open(base + ".manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"\nwrote {args.out} ({len(res)} replies, {manifest['seconds_total']} s)")


if __name__ == "__main__":
    main()
