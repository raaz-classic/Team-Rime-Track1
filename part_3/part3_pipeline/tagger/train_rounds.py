"""Batch-by-batch training: retrain the tagger whenever new data batches arrive.

Data generation and training run in parallel. Drop new files named
batch_NNN.csv (or batch_NNN.jsonl) into --batches; each "round" then:

  1. imports every batch (cached per file hash, so old batches are not re-imported),
     optionally relabelling non-target words with the pretrained MuRIL LID,
  2. merges them (plus any --extra-raw corpora such as COMI-LINGUA / LinCE),
  3. builds splits with the SAME held-out words every round (fixed test_unseen),
  4. trains from the pinned base checkpoint, NOT from the previous round,
  5. evaluates pretrained LID (E1) vs this round's tagger (E3),
  6. appends one line to <work>/rounds.csv and points <work>/latest at the model.

Why retrain from the base each round instead of continuing training:
results do not depend on the order batches arrived in, every round is
reproducible from the data alone, and the rounds form a learning curve
(quality vs data size) for the report. A round takes minutes on one GPU.

Files named REFERENCE_ONLY* are refused: they are not training data.

    python tagger/train_rounds.py --batches muril_training_data --work runs            # one round
    python tagger/train_rounds.py --batches muril_training_data --work runs --watch    # keep going
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PART3 = os.path.dirname(HERE)
FUNCTION_WORDS = {"a", "in", "is", "to", "the", "me", "main", "us", "use", "do", "so", "or",
                  "are", "hi", "ho", "they", "per", "hum", "ya", "ha", "hey", "ma", "lo",
                  "log", "pi", "tab", "nah"}


def sha_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def run(cmd, log):
    print("  $", " ".join(cmd), flush=True)
    with open(log, "a", encoding="utf-8") as lf:
        lf.write("$ " + " ".join(cmd) + "\n")
        lf.flush()
        p = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=PART3)
    if p.returncode:
        raise SystemExit(f"command failed (exit {p.returncode}); see {log}")


def batch_files(folder, allow_raw=False):
    """One file per batch number. batch_NNN_training_ready.csv (corrected by the team)
    is used when it exists; a raw batch_NNN.csv is used only with --allow-raw."""
    files = sorted(glob.glob(os.path.join(folder, "batch_*.csv")) +
                   glob.glob(os.path.join(folder, "batch_*.jsonl")))
    files = [f for f in files if not os.path.basename(f).upper().startswith("REFERENCE_ONLY")]
    bad = [f for f in os.listdir(folder) if f.upper().startswith("REFERENCE_ONLY")]
    if bad:
        print(f"  note: ignoring {bad} (reference files are never used for training)")
    by_batch = {}
    for f in files:
        name = os.path.basename(f)
        num = name.split("_")[1].split(".")[0]          # batch_001[_training_ready].csv -> 001
        ready = "_training_ready" in name
        if num not in by_batch or ready:
            by_batch[num] = (f, ready)
    chosen = []
    for num, (f, ready) in sorted(by_batch.items()):
        if ready or allow_raw:
            chosen.append(f)
        else:
            print(f"  note: batch {num} has no _training_ready file yet; skipped (use --allow-raw to train on it)")
    return chosen


def unseen_tokens(work, homonyms_csv, share, seed):
    """Chosen once from homonyms.csv and stored, so every round holds out the same words."""
    path = os.path.join(work, "unseen_tokens.txt")
    if not os.path.exists(path):
        with open(homonyms_csv, encoding="utf-8-sig") as f:
            toks = sorted({r["token"].strip().lower() for r in csv.DictReader(f) if r["token"].strip()})
        pool = [t for t in toks if t not in FUNCTION_WORDS]
        chosen = sorted(t for t in pool if int(hashlib.sha256(f"{seed}|unseen|{t}".encode()).hexdigest(), 16)
                        % 1000 < share * 1000)
        open(path, "w").write(",".join(chosen))
    return open(path).read().strip()


def one_round(args, files, k):
    py = sys.executable
    rd = os.path.join(args.work, f"round_{k:03d}")
    os.makedirs(rd, exist_ok=True)
    log = os.path.join(rd, "log.txt")
    cache = os.path.join(args.work, "imported")
    os.makedirs(cache, exist_ok=True)
    t0 = time.time()

    parts = []
    for f in files:
        out = os.path.join(cache, f"{os.path.splitext(os.path.basename(f))[0]}_{sha_file(f)[:12]}.jsonl")
        if not os.path.exists(out):
            cmd = [py, "-X", "utf8", os.path.join(HERE, "import_dataset.py"), "--input", f,
                   "--homonyms", args.homonyms, "--exclude", args.exclude,
                   "--source-name", os.path.basename(f), "--out", out, "--part3", PART3]
            if args.relabel_lid and "_training_ready" not in os.path.basename(f):
                cmd.append("--relabel-lid")
            run(cmd, log)
            shutil.copy(os.path.join(cache, "import_manifest.json"), out + ".manifest.json")
        parts.append(out)
    parts += args.extra_raw

    raw = os.path.join(rd, "raw.jsonl")
    seen_ids, dupes = set(), 0
    with open(raw, "w", encoding="utf-8") as w:
        for p in parts:
            for line in open(p, encoding="utf-8"):
                if not line.strip():
                    continue
                rid = json.loads(line)["id"]           # SHA-256 of the sentence
                if rid in seen_ids:
                    dupes += 1
                    continue
                seen_ids.add(rid)
                w.write(line if line.endswith("\n") else line + "\n")
    if dupes:
        print(f"  {dupes} sentence(s) repeated across batches were kept once", flush=True)
    unseen = unseen_tokens(args.work, args.homonyms, args.unseen_share, args.seed)
    run([py, "-X", "utf8", os.path.join(HERE, "build_splits.py"), "--raw", raw, "--out",
         os.path.join(rd, "data"), "--seed", str(args.seed), "--unseen-tokens", unseen], log)

    model = os.path.join(rd, "model")
    run([py, "-X", "utf8", os.path.join(HERE, "train_tagger.py"), "--data", os.path.join(rd, "data"),
         "--out", model, "--epochs", str(args.epochs), "--lr", str(args.lr),
         "--batch-size", str(args.batch_size), "--seed", str(args.seed)], log)
    run([py, "-X", "utf8", os.path.join(HERE, "eval_tagger.py"), "--data", os.path.join(rd, "data"),
         "--tagger", model, "--systems", args.systems, "--homonyms", args.homonyms,
         "--part3", PART3, "--out", os.path.join(rd, "eval.json"), "--seed", str(args.seed)], log)
    shutil.rmtree(os.path.join(model, "checkpoints"), ignore_errors=True)   # keep only the best model

    ev = json.load(open(os.path.join(rd, "eval.json"), encoding="utf-8"))["systems"]
    meta = json.load(open(os.path.join(model, "training_metadata.json"), encoding="utf-8"))
    splits = json.load(open(os.path.join(rd, "data", "splits.json")))

    def g(system, split, key):
        v = ev.get(system, {}).get(split, {}).get(key)
        return "" if v is None else round(v, 4)

    row = {"round": k, "time": time.strftime("%Y-%m-%d %H:%M"), "batches": len(files),
           "batch_files": " ".join(os.path.basename(f) for f in files),
           "raw_rows": sum(1 for _ in open(raw, encoding="utf-8")),
           "train_rows": splits["sizes"]["train"], "test_rows": splits["sizes"]["test"],
           "val_loss": round(meta["final_validation"].get("eval_loss", float("nan")), 4),
           "E1_word_acc": g("lid", "test", "word_acc"), "E3_word_acc": g("tagger", "test", "word_acc"),
           "E1_homograph_acc": g("lid", "test", "homograph_acc"),
           "E3_homograph_acc": g("tagger", "test", "homograph_acc"),
           "E3_unseen_homograph_acc": g("tagger", "test_unseen", "homograph_acc"),
           "E3_name_f1": g("tagger", "test", "name_f1"),
           "model_sha256": meta.get("model_sha256"), "minutes": round((time.time() - t0) / 60, 1)}
    summary = os.path.join(args.work, "rounds.csv")
    new = not os.path.exists(summary)
    with open(summary, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    latest = os.path.join(args.work, "latest")
    if os.path.islink(latest) or os.path.exists(latest):
        os.remove(latest) if os.path.islink(latest) else shutil.rmtree(latest)
    try:
        os.symlink(os.path.abspath(model), latest)
    except OSError:
        shutil.copytree(model, latest)
    print(f"round {k}: " + ", ".join(f"{a}={row[a]}" for a in
          ("batches", "train_rows", "E1_homograph_acc", "E3_homograph_acc", "E3_unseen_homograph_acc", "minutes")),
          flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batches", required=True, help="folder that receives batch_NNN.csv / .jsonl files")
    ap.add_argument("--work", default="runs")
    ap.add_argument("--extra-raw", nargs="*", default=[],
                    help="already-imported raw.jsonl files added every round (e.g. COMI-LINGUA, LinCE)")
    ap.add_argument("--homonyms", default=os.path.join(PART3, "homonyms.csv"))
    ap.add_argument("--exclude", default=os.path.join(PART3, "answers", "answers", "replies.csv"))
    ap.add_argument("--relabel-lid", action="store_true",
                    help="relabel non-target words with the pretrained MuRIL LID "
                         "(only for raw batches; never for corrected _training_ready files)")
    ap.add_argument("--allow-raw", action="store_true",
                    help="also train on raw batch_NNN files that have no _training_ready version")
    ap.add_argument("--systems", default="lid,tagger")
    ap.add_argument("--epochs", type=float, default=4)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--unseen-share", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--watch", action="store_true", help="keep polling for new batches")
    ap.add_argument("--poll-seconds", type=int, default=120)
    args = ap.parse_args()
    args.work = os.path.abspath(args.work)
    args.batches = os.path.abspath(args.batches)
    args.extra_raw = [os.path.abspath(p) for p in args.extra_raw]
    os.makedirs(args.work, exist_ok=True)

    state_path = os.path.join(args.work, "state.json")
    state = json.load(open(state_path)) if os.path.exists(state_path) else {"round": 0, "trained_on": []}
    while True:
        files = batch_files(args.batches, args.allow_raw)
        signature = [f"{os.path.basename(f)}:{sha_file(f)[:12]}" for f in files]
        if files and signature != state["trained_on"]:
            state["round"] += 1
            print(f"\n=== round {state['round']}: {len(files)} batch file(s) ===", flush=True)
            one_round(args, files, state["round"])
            state["trained_on"] = signature
            json.dump(state, open(state_path, "w"), indent=2)
        elif not args.watch:
            print("no new batches since the last round")
        if not args.watch:
            break
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
