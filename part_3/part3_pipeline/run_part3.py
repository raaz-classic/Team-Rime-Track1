"""Part 3 system run: the frozen frontend, then the Part 2 voice (synthesize_part3.py).

Usage (for the selected replies):
  # our system (E3): trained tagger
  python run_part3.py --replies selected_replies.csv --out system_out --audio --reference speaker.wav
  # controlled comparison (E1): same pipeline, pretrained starting checkpoint instead of the trained tagger
  python run_part3.py --replies selected_replies.csv --out e1_out --control pretrained_lid --audio --reference speaker.wav
  # simple alternative: every word read as English
  python run_part3.py --replies selected_replies.csv --out allen_out --control all_english

--replies   : CSV with columns reply_id, language_pair (hi-en / ta-en), text
--tagger    : trained tagger folder (default: tagger_model_round002)
--control   : full (default) | pretrained_lid | all_english. Only the word-language decision differs.
--audio     : also synthesize audio with synthesize_part3.py (Part 2 Svara voice, needs HF_TOKEN)
--reference      : enrolment clip of the selected Part 3 speaker (required with --audio)
--seed           : synthesis seed (default 1234; the baseline audio must use the same seed)
--model-revision : pinned Svara checkpoint (default 1291e61afe3e61e9c084aab20f4f65e391210c23)
--snac-revision  : pinned SNAC codec (default d73ad176a12188fcf4f360ba3bf2c2fbbe8f58ec)

Writes <out>/<reply_id>.txt, <out>/frontend.json ({reply_id: text}), <out>/frontend.trace.json
and, with --audio, <out>/audio/<reply_id>.wav plus status.csv and manifest.json.
"""
import argparse
import csv
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import usage  # noqa: E402  the frozen frontend, unchanged


class AllEnglish(usage.Frontend):
    """Simple alternative: every word is read as English (no language decision at all)."""

    def decide(self, words, flags, lang_pair):
        return ["ENGLISH"] * len(words)


def build_frontend(control, tagger):
    if control == "full":
        return usage.Frontend(mode="tagger", tagger_dir=tagger)
    if control == "pretrained_lid":
        return usage.Frontend(mode="lid")
    return AllEnglish(mode="tagger", tagger_dir=tagger)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--replies", required=True)
    ap.add_argument("--tagger", default=os.path.join(HERE, "tagger_model_round002"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--control", default="full", choices=["full", "pretrained_lid", "all_english"])
    ap.add_argument("--audio", action="store_true")
    ap.add_argument("--reference", default=None)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--model-revision", default="1291e61afe3e61e9c084aab20f4f65e391210c23")
    ap.add_argument("--snac-revision", default="d73ad176a12188fcf4f360ba3bf2c2fbbe8f58ec")
    a = ap.parse_args()
    if a.audio and not a.reference:
        ap.error("--audio needs --reference (the selected speaker's enrolment clip)")
    os.makedirs(a.out, exist_ok=True)

    fe = build_frontend(a.control, a.tagger)
    with open(a.replies, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    texts, traces = {}, {}
    for r in rows:
        text, lp, trace = fe.convert(r["text"], r.get("language_pair"))
        texts[r["reply_id"]] = text
        traces[r["reply_id"]] = {"input": r["text"], "lang_pair": lp, "output": text, "words": trace}
        with open(os.path.join(a.out, f"{r['reply_id']}.txt"), "w", encoding="utf-8", newline="\n") as f:
            f.write(text + "\n")
        print(r["reply_id"], "->", text, flush=True)
    assert len(texts) == len(rows) and all(t.strip() for t in texts.values()), "missing or empty frontend output"
    frontend_json = os.path.join(a.out, "frontend.json")
    with open(frontend_json, "w", encoding="utf-8") as f:
        json.dump(texts, f, ensure_ascii=False, indent=2)
    with open(os.path.join(a.out, "frontend.trace.json"), "w", encoding="utf-8") as f:
        json.dump({"control": a.control, "tagger": a.tagger if a.control != "pretrained_lid" else None,
                   "replies": traces}, f, ensure_ascii=False, indent=1)

    if a.audio:
        cmd = [sys.executable, "-X", "utf8", os.path.join(HERE, "synthesize_part3.py"), "--input", frontend_json,
               "--reference", a.reference, "--out", a.out, "--seed", str(a.seed),
               "--model-revision", a.model_revision, "--snac-revision", a.snac_revision,
               "--expect", str(len(texts))]
        print("$", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
    print(f"done: {len(texts)} replies, control={a.control}")


if __name__ == "__main__":
    main()
