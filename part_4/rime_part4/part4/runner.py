"""Runs the stages a config needs, each in its own process, with an on-disk cache.

Cache key = manifest bytes + size/mtime of every audio and reference file +
code version, so a changed input never reuses stale features. A stage that
crashes is retried once; if it still fails, the run continues and the report
names the stage (its features are then missing for every clip).
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time

import pandas as pd

from . import __version__
from .manifest import load_clips
from .settings import CHUNK_CLIPS, CUBLAS_WORKSPACE_CONFIG

NO_SPEECH = ("missing", "unreadable", "empty", "silent")
# Long runs are split into chunks, each cached on its own, so a crash or restart loses at most one
# chunk of one model; re-running the same command resumes. Every feature is computed per clip, so
# chunking does not change any number.
CHUNK = int(os.environ.get("PART4_CHUNK", str(CHUNK_CLIPS)))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def input_key(manifest_path, clips):
    h = hashlib.sha256(open(manifest_path, "rb").read())
    for c in clips:
        for p in (c["audio_path"], c["ref_path"]):
            if p and os.path.isfile(p):
                st = os.stat(p)
                h.update(f"{p}|{st.st_size}|{int(st.st_mtime)}".encode())
    h.update(__version__.encode())
    return h.hexdigest()[:16]


def extract(manifest_path, stages, cache_dir, device, log=print):
    table, clips = load_clips(manifest_path, with_audio=True)  # also checks every audio file
    key = input_key(manifest_path, clips)
    os.makedirs(cache_dir, exist_ok=True)
    feats = {c["clip_id"]: {} for c in clips}
    errors, failed = {}, {}
    env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONUTF8="1",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", CUBLAS_WORKSPACE_CONFIG=CUBLAS_WORKSPACE_CONFIG)
    ids = [c["clip_id"] for c in clips]
    chunks = [ids[i:i + CHUNK] for i in range(0, len(ids), CHUNK)] or [[]]
    t_run = time.time()
    for si, st in enumerate(stages, 1):
        tag = st if device == "cuda" else f"{st}_{device}"  # CPU numbers differ slightly: keep them apart
        for ci, chunk in enumerate(chunks, 1):
            name = f"{tag}_{key}.json" if len(chunks) == 1 else f"{tag}_{key}_part{ci:03d}of{len(chunks):03d}.json"
            cp = os.path.join(cache_dir, name)
            what = f"{st} [{si}/{len(stages)}]" + (f" chunk {ci}/{len(chunks)} ({len(chunk)} clips)" if len(chunks) > 1 else "")
            if not os.path.exists(cp):
                t0, rc, tail = time.time(), None, ""
                idf = cp + ".ids.json"
                with open(idf, "w", encoding="utf-8") as f:
                    json.dump(chunk, f, ensure_ascii=False)
                for attempt in (1, 2):
                    log(f"[stage] {what} (attempt {attempt}) ...")
                    p = subprocess.run([sys.executable, "-m", "part4.worker", "--stage", st, "--manifest",
                                        os.path.abspath(manifest_path), "--out", os.path.abspath(cp), "--device", device,
                                        "--ids", os.path.abspath(idf)],
                                       cwd=ROOT, env=env, stderr=subprocess.PIPE, text=True)
                    rc = p.returncode
                    tail = "\n".join((p.stderr or "").strip().splitlines()[-6:])
                    if rc == 0 and os.path.exists(cp):
                        break
                os.remove(idf)
                if not os.path.exists(cp):
                    failed[f"{st}" + (f" chunk {ci}/{len(chunks)}" if len(chunks) > 1 else "")] = f"exit code {rc}: {tail}"
                    log(f"[stage] {what} FAILED: {tail}")
                    continue
                log(f"[stage] {what} done in {time.time() - t0:.1f}s (run time so far {(time.time() - t_run) / 3600:.2f} h)")
            res = json.load(open(cp, encoding="utf-8"))
            for cid, row in res["features"].items():
                feats.setdefault(cid, {}).update({k: v for k, v in row.items() if v is not None})
            for cid, msgs in res.get("errors", {}).items():
                errors.setdefault(cid, []).extend(msgs)
    df = pd.DataFrame.from_dict(feats, orient="index")
    df.index.name = "clip_id"
    meta = pd.DataFrame([{"clip_id": c["clip_id"], "lang": c["lang"], "target_word": c["target_word"],
                          "contrast": c["contrast"], "is_mp": c["is_mp"]} for c in clips]).set_index("clip_id")
    df = meta.join(df).loc[[c["clip_id"] for c in clips]]
    issues = {c["clip_id"]: c["issues"] for c in clips if c["issues"]}
    # no usable speech at all (missing / unreadable / empty / silent file): ranked last on every criterion
    no_speech = [c["clip_id"] for c in clips if c["audio_status"] in NO_SPEECH]
    return df, {"input_issues": issues, "clip_errors": errors, "failed_stages": failed, "no_speech_clips": no_speech,
                "cache_key": key}
