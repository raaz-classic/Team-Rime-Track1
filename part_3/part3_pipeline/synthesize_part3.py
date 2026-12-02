"""Synthesize Part 3 replies with the Svara voice clone: system AND baseline.

Fixes over the earlier Colab cell (json_outputs/status.csv):
  * The input JSON is {reply_id: text}. The old cell iterated the dict's KEYS,
    so it synthesized the string "rep_hi_001" (median clip 2.5 s). This script
    reads the values and refuses any text that looks like a reply ID.
  * max_new_tokens is set from the text length (SNAC uses ~82 tokens per second
    of audio; a fixed 800/1500 truncates long replies, losing the facts at the end).
  * Long replies are generated sentence by sentence with the SAME cloned voice
    prompt and joined with a short pause. Splits happen only at sentence or comma
    boundaries, never at a change of language.
  * Seeds are derived from SHA-256(seed|reply_id|chunk|attempt): reruns give the
    same audio on the same hardware.
  * Every reply gets exactly one wav. A chunk is accepted when its duration fits
    the text and it did not hit the token cap; otherwise it is retried (fixed rule,
    no human choice). If every try fails, the try closest to the expected duration
    is kept and flagged 'degraded', so no output is ever missing.
  * The reference voice is encoded once, not once per reply.

The SAME script and settings synthesize the baseline (Sarvam-M) text, so the
voice is identical in the controlled comparison:

    python synthesize_part3.py --input outputs/E3_frontend.json --reference speaker.wav --out outputs/E3_audio
    python synthesize_part3.py --input "baseline results/baseline_results.csv" --text-col sarvam_output \
        --reference speaker.wav --out outputs/baseline_audio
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

SR = 24000
SVARA_MODEL_REVISION = "1291e61afe3e61e9c084aab20f4f65e391210c23"
SNAC_MODEL_REVISION = "d73ad176a12188fcf4f360ba3bf2c2fbbe8f58ec"
TOKENS_PER_SECOND = 82            # SNAC 24 kHz: 7 codes per ~85 ms frame
ID_LIKE = re.compile(r"^[A-Za-z]+_[A-Za-z]+_\d+$")


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def derived_seed(*parts):
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def load_inputs(path, id_col, text_col):
    if path.lower().endswith(".json"):
        data = json.load(open(path, encoding="utf-8"))
        if isinstance(data, dict):
            items = list(data.items())
        else:   # list of {"id"/"reply_id", "text"}
            items = [(str(x.get("reply_id", x.get("id"))), x["text"]) for x in data]
    else:
        with open(path, encoding="utf-8-sig") as f:
            items = [(r[id_col], r[text_col]) for r in csv.DictReader(f)]
    bad = [k for k, v in items if not isinstance(v, str) or not v.strip()]
    ids_as_text = [k for k, v in items if isinstance(v, str) and (v.strip() == k or ID_LIKE.match(v.strip()))]
    if bad:
        raise ValueError(f"empty or non-text inputs: {bad[:5]}")
    if ids_as_text:
        raise ValueError(f"these inputs are reply IDs, not reply text: {ids_as_text[:5]}")
    if len({k for k, _ in items}) != len(items):
        raise ValueError("duplicate reply IDs")
    return items


def split_chunks(text, max_words):
    """Sentence chunks; long sentences split at commas, then at max_words."""
    sentences = [s for s in re.split(r"(?<=[.!?।])\s+", text.strip()) if s]
    chunks = []
    for s in sentences:
        if len(s.split()) <= max_words:
            chunks.append(s)
            continue
        cur = []
        for part in re.split(r"(?<=,)\s+", s):
            if cur and len(" ".join(cur + [part]).split()) > max_words:
                chunks.append(" ".join(cur))
                cur = []
            cur.append(part)
        if cur:
            chunks.append(" ".join(cur))
    out = []
    for c in chunks:          # hard split as a last resort
        w = c.split()
        out += [" ".join(w[i:i + max_words]) for i in range(0, len(w), max_words)]
    # merge a tiny trailing chunk into the previous one
    if len(out) > 1 and len(out[-1].split()) < 3:
        last = out.pop()
        out[-1] = out[-1] + " " + last
    assert " ".join(out).split() == text.split(), "chunking changed the words"
    return out


def expected_seconds(chunk):
    return max(0.42 * len(chunk.split()), len(chunk) / 13.0) + 0.4


class Synth:
    def __init__(self, args):
        import torch
        from inference import SvaraTTSInference

        self.torch, self.args = torch, args
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.svara = SvaraTTSInference(
            model_name=args.model,
            device=device,
            model_revision=args.model_revision,
            snac_revision=args.snac_revision,
        )
        self.ref_tokens = self.svara._encode_reference_audio(args.reference)
        self.transcript = args.reference_transcript
        if self.transcript and os.path.isfile(self.transcript):
            self.transcript = open(self.transcript, encoding="utf-8").read().strip()

    def generate(self, text, seed, budget):
        torch, a = self.torch, self.args
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        ids = self.svara._build_clone_prompt(text, self.ref_tokens, self.transcript).to(self.svara.device)
        with torch.no_grad():
            out = self.svara.model.generate(
                input_ids=ids, max_new_tokens=budget, do_sample=True, temperature=a.temperature,
                top_p=a.top_p, repetition_penalty=a.repetition_penalty, num_return_sequences=1,
                eos_token_id=128258)
        new_tokens = out.shape[1] - ids.shape[1]
        hit_cap = new_tokens >= budget and int(out[0, -1]) != 128258
        try:
            wav = self.svara._decode_snac_tokens(self.svara._extract_snac_tokens(out))
            wav = wav.detach().squeeze().float().cpu().numpy()
        except ValueError:
            wav = None
        return wav, new_tokens, hit_cap

    def chunk(self, rid, ci, text):
        import numpy as np
        a = self.args
        est = expected_seconds(text)
        budget = int(est * TOKENS_PER_SECOND * 1.6) + 150
        tries = []
        for attempt in range(1, a.tries + 1):
            seed = derived_seed(a.seed, rid, ci, attempt)
            wav, n_tok, hit_cap = self.generate(text, seed, min(budget, a.max_budget))
            dur = 0.0 if wav is None else len(wav) / SR
            rms = 0.0 if wav is None or not len(wav) else float(np.sqrt(np.mean(wav ** 2)))
            ok = (wav is not None and not hit_cap and rms > 1e-3
                  and a.min_ratio * est <= dur <= a.max_ratio * est)
            tries.append({"attempt": attempt, "seed": seed, "budget": budget, "tokens": n_tok,
                          "hit_cap": hit_cap, "seconds": round(dur, 2), "rms": round(rms, 4), "ok": ok,
                          "wav": wav})
            if ok:
                break
            if hit_cap:
                budget = int(budget * 1.5)
        good = [t for t in tries if t["ok"]]
        pick = good[0] if good else min(
            (t for t in tries if t["wav"] is not None and len(t["wav"])),
            key=lambda t: abs(t["seconds"] - est), default=None)
        if pick is None:          # nothing decodable at all: keep a silent placeholder, flagged
            pick = {"wav": np.zeros(int(0.5 * SR), dtype=np.float32), "attempt": None}
        status = "ok" if good else "degraded"
        log = [{k: v for k, v in t.items() if k != "wav"} for t in tries]
        return pick["wav"], status, est, log


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="frontend JSON {reply_id: text} or a CSV")
    ap.add_argument("--id-col", default="reply_id")
    ap.add_argument("--text-col", default="text")
    ap.add_argument("--reference", required=True, help="enrolment wav of the selected Part 2 speaker")
    ap.add_argument("--reference-transcript", default=None, help="text or a .txt file (optional)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="InterIIT-RIME/svara_4ksamples_finetuned")
    ap.add_argument("--model-revision", default=SVARA_MODEL_REVISION)
    ap.add_argument("--snac-revision", default=SNAC_MODEL_REVISION)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--repetition-penalty", type=float, default=1.2)
    ap.add_argument("--max-chunk-words", type=int, default=22)
    ap.add_argument("--pause-ms", type=int, default=150)
    ap.add_argument("--tries", type=int, default=3)
    ap.add_argument("--min-ratio", type=float, default=0.35)
    ap.add_argument("--max-ratio", type=float, default=2.8)
    ap.add_argument("--max-budget", type=int, default=4000)
    ap.add_argument("--expect", type=int, default=None, help="fail unless exactly this many inputs")
    args = ap.parse_args()

    import numpy as np
    from inference import save_wave_file

    items = load_inputs(args.input, args.id_col, args.text_col)
    if args.expect is not None and len(items) != args.expect:
        raise SystemExit(f"expected {args.expect} inputs, found {len(items)}")
    os.makedirs(os.path.join(args.out, "audio"), exist_ok=True)

    t_load = time.time()
    synth = Synth(args)
    load_seconds = round(time.time() - t_load, 1)
    pause = np.zeros(int(args.pause_ms / 1000 * SR), dtype=np.float32)

    rows, logs = [], {}
    for k, (rid, text) in enumerate(items, 1):
        t0 = time.time()
        chunks = split_chunks(text, args.max_chunk_words)
        pieces, statuses, ests, clog, first_chunk_s = [], [], [], [], None
        for ci, c in enumerate(chunks):
            wav, st, est, log = synth.chunk(rid, ci, c)
            if first_chunk_s is None:
                first_chunk_s = round(time.time() - t0, 2)     # time to first audio
            pieces += ([pause] if pieces else []) + [np.asarray(wav, dtype=np.float32)]
            statuses.append(st)
            ests.append(est)
            clog.append({"chunk": c, "status": st, "expected_s": round(est, 2), "tries": log})
        audio = np.concatenate(pieces)
        path = os.path.join(args.out, "audio", f"{rid}.wav")
        save_wave_file(audio, path)
        status = "ok" if all(s == "ok" for s in statuses) else "degraded"
        rows.append({"reply_id": rid, "status": status, "chunks": len(chunks),
                     "duration_s": round(len(audio) / SR, 2), "expected_s": round(sum(ests), 2),
                     "time_to_first_audio_s": first_chunk_s,
                     "synth_seconds": round(time.time() - t0, 2), "text": text})
        logs[rid] = clog
        print(f"[{k}/{len(items)}] {rid} {status} {rows[-1]['duration_s']}s (expected {rows[-1]['expected_s']}s)",
              flush=True)

    wavs = sorted(os.listdir(os.path.join(args.out, "audio")))
    missing = [rid for rid, _ in items if f"{rid}.wav" not in wavs]
    assert not missing, f"missing outputs: {missing}"

    with open(os.path.join(args.out, "status.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    json.dump(logs, open(os.path.join(args.out, "generation_log.json"), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    manifest = {
        "input": args.input, "input_sha256": sha_file(args.input), "n": len(items),
        "settings": {k: v for k, v in vars(args).items() if k not in ("input", "out")},
        "voice_model": {"id": args.model, "revision": args.model_revision},
        "snac_model": {"id": "hubertsiuzdak/snac_24khz", "revision": args.snac_revision},
        "reference_sha256": sha_file(args.reference),
        "inference_py_sha256": sha_file(os.path.join(HERE, "inference.py")),
        "model_load_seconds": load_seconds,
        "degraded": [r["reply_id"] for r in rows if r["status"] != "ok"],
        "wav_sha256": {n: sha_file(os.path.join(args.out, "audio", n)) for n in wavs},
    }
    json.dump(manifest, open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)
    print(f"\n{len(wavs)} wavs written, {len(manifest['degraded'])} degraded: {manifest['degraded']}")


if __name__ == "__main__":
    main()
