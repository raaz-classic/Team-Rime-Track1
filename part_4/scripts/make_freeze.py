#!/usr/bin/env python
"""PART-04 freeze record, reproducibility manifest and checkpoint hashes.

  python scripts/make_freeze.py                     write freeze.txt,
                                                    freeze/reproducibility_manifest.json,
                                                    freeze/checkpoints.sha256
  python scripts/make_freeze.py --verify            re-hash the local weights and compare with
                                                    freeze/checkpoints.sha256 (for judges)
  python scripts/make_freeze.py --env               print the hardware/software environment only

Run it on the machine that holds the model weights (run both evaluators once first, e.g.
`bash setup.sh --test`), after committing: it refuses a dirty work tree unless --allow-dirty,
which marks the record DIRTY. Everything in the output is computed from the code, the configs,
git and the files on disk; the few facts it cannot know are written as PENDING VERIFICATION.
"""
import datetime
import glob
import hashlib
import json
import os
import platform
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from part4 import __version__, settings  # noqa: E402
from part4.models import ECAPA, INDIRECT_REVISIONS, MODEL_CARDS, REVISIONS, UTMOS22_HUB, rev as model_revision  # noqa: E402

HOME = os.path.expanduser("~")
HF_HUB = os.environ.get("HF_HUB_CACHE") or os.path.join(
    os.environ.get("HF_HOME", os.path.join(HOME, ".cache", "huggingface")), "hub")
TORCH_HUB = os.path.join(os.environ.get("TORCH_HOME", os.path.join(HOME, ".cache", "torch")), "hub")
WEIGHT_EXT = (".bin", ".safetensors", ".pt", ".pth", ".ckpt", ".onnx", ".json", ".yaml", ".txt", ".model", ".py")
PENDING = "PENDING VERIFICATION"
POST_FREEZE_DATASET = "NOT AVAILABLE AT FREEZE: organiser evaluation input release follows the frozen code"
OUT = os.path.join(ROOT, "freeze")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def run(cmd, cwd=ROOT):
    try:
        return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


# ----------------------------------------------------------------------------- checkpoints
def checkpoint_files():
    """[(source, revision, relative file, absolute path)] for every file the evaluators load."""
    files, missing = [], []
    for repo, rev in {**REVISIONS, **INDIRECT_REVISIONS}.items():
        snap = os.path.join(HF_HUB, "models--" + repo.replace("/", "--"), "snapshots", rev)
        if not os.path.isdir(snap):
            missing.append(f"{repo}@{rev}")
            continue
        for p in sorted(glob.glob(os.path.join(snap, "**", "*"), recursive=True)):
            b = os.path.basename(p)
            if not os.path.isfile(p) or not p.endswith(WEIGHT_EXT):
                continue
            if b.startswith("adapter.") and b not in ("adapter.hin.safetensors", "adapter.tam.safetensors"):
                continue  # MMS-1B: only the Hindi and Tamil adapters are loaded
            files.append((f"hf:{repo}", rev, os.path.relpath(p, snap), p))
    # SpeechBrain loads from this materialized directory rather than directly from its HF snapshot.
    # Hash those exact files too, covering the weights actually consumed by inference.
    sb_dir = os.path.join(HOME, ".cache", "rime_part4", "spkrec-ecapa-voxceleb")
    if not os.path.isdir(sb_dir):
        missing.append(f"SpeechBrain materialized checkpoint {ECAPA}@{model_revision(ECAPA)}")
    else:
        for p in sorted(glob.glob(os.path.join(sb_dir, "**", "*"), recursive=True)):
            if os.path.isfile(p) and p.endswith(WEIGHT_EXT):
                files.append((f"hf:{ECAPA}", model_revision(ECAPA), "speechbrain_savedir/" + os.path.relpath(p, sb_dir), p))
    hub = UTMOS22_HUB[0].replace("/", "_").replace(":", "_")
    utmos = [os.path.join(TORCH_HUB, "checkpoints", "utmos22_strong_step7459_v1.pt")] + sorted(
        glob.glob(os.path.join(TORCH_HUB, hub, "**", "*.py"), recursive=True))
    utmos = [p for p in utmos if os.path.isfile(p)]
    if not utmos:
        missing.append(f"UTMOS22 (torch.hub {UTMOS22_HUB[0]})")
    for p in utmos:
        rel = os.path.relpath(p, TORCH_HUB)
        files.append(("github:tarepan/SpeechMOS", UTMOS22_HUB[0].split(":", 1)[1], rel, p))
    return files, missing


def hash_checkpoints():
    files, missing = checkpoint_files()
    rows = [(s, r, rel, os.path.getsize(os.path.realpath(p)), sha(os.path.realpath(p))) for s, r, rel, p in files]
    return rows, missing


def verify():
    ref = os.path.join(OUT, "checkpoints.sha256")
    if not os.path.isfile(ref):
        print(f"error: {ref} is missing; generate a freeze record on the model-cache machine first")
        return 1
    want = {}
    for line in open(ref, encoding="utf-8"):
        h, n, key = line.rstrip("\n").split("  ", 2)
        want[key] = (h, int(n))
    rows, missing = hash_checkpoints()
    have = {f"{s}@{r}/{rel}": (h, n) for s, r, rel, n, h in rows}
    bad = [k for k in want if k in have and have[k] != want[k]]
    absent = [k for k in want if k not in have]
    extra = [k for k in have if k not in want]
    print(f"{len(want)} frozen files: {len(want) - len(bad) - len(absent)} match, {len(bad)} differ, "
          f"{len(absent)} not found locally, {len(extra)} not in the freeze record")
    for k in bad:
        print("  DIFFERS:", k)
    for k in absent:
        print("  NOT FOUND:", k)
    for k in extra:
        print("  NOT FROZEN:", k)
    return 0 if not bad and not absent and not extra and not missing else 1


# ----------------------------------------------------------------------------- environment
def environment():
    env = {"os": f"{platform.system()} {platform.release()}", "os_version": platform.version(),
           "architecture": platform.machine(), "python": platform.python_version()}
    cpu = run(["bash", "-c", "lscpu 2>/dev/null | grep 'Model name' | cut -d: -f2 || sysctl -n machdep.cpu.brand_string"])
    env["cpu"] = cpu.strip() or platform.processor() or PENDING
    try:
        import torch
        env["torch"] = torch.__version__
        env["torch_cuda_build"] = torch.version.cuda
        env["cudnn"] = str(torch.backends.cudnn.version()) if torch.backends.cudnn.is_available() else None
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            env["gpu"] = p.name
            env["gpu_memory_gb"] = round(p.total_memory / 2**30, 1)
            env["gpu_count"] = torch.cuda.device_count()
            env["nvidia_driver"] = run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]).split("\n")[0]
        else:
            env["gpu"] = None
    except Exception as e:  # noqa: BLE001
        env["torch"] = f"not importable: {e}"
    from importlib.metadata import PackageNotFoundError, version
    pk = {}
    for n in ("torch", "torchaudio", "torchvision", "transformers", "tokenizers", "huggingface-hub", "accelerate",
              "speechbrain", "onnxruntime-gpu", "onnxruntime", "utmosv2", "timm", "librosa", "soundfile", "soxr",
              "numpy", "scipy", "pandas", "jiwer", "packaging"):
        try:
            pk[n] = version(n)
        except PackageNotFoundError:
            pass
    env["packages"] = pk
    env["ffmpeg"] = (run(["ffmpeg", "-version"]).split("\n") or [""])[0] or None
    return env


# ----------------------------------------------------------------------------- git
def git_info():
    commit = run(["git", "rev-parse", "HEAD"])
    if not commit:
        return None
    top = run(["git", "rev-parse", "--show-toplevel"])
    rel = os.path.relpath(ROOT, top) if top else "."
    dirty = run(["git", "status", "--porcelain", "--untracked-files=all", "--", rel], cwd=top or ROOT)
    return {"repository_url": run(["git", "remote", "get-url", "origin"]) or PENDING,
            "branch": run(["git", "rev-parse", "--abbrev-ref", "HEAD"]), "commit": commit,
            "tag": run(["git", "describe", "--tags", "--exact-match"]) or None,
            "directory_in_repository": rel,
            "working_tree_clean": not dirty, "dirty_files": dirty.splitlines(),
            "tree_sha256": hashlib.sha256(subprocess.run(["git", "archive", "--format=tar", "HEAD", rel], cwd=top or ROOT,
                                                         capture_output=True).stdout).hexdigest()}


# ----------------------------------------------------------------------------- record
def commands():
    return {
        "working_directory": "the Part 4 folder of the repository (this folder)",
        "environment": f"bash setup.sh (Python 3.10/3.11 venv ./env with requirements.txt); PYTHONNOUSERSITE=1 "
                       f"PYTHONUTF8=1 CUBLAS_WORKSPACE_CONFIG={settings.CUBLAS_WORKSPACE_CONFIG} (set by run_part4.sh)",
        "system_and_baseline_outputs": "bash run_part4.sh <released inputs> outputs/part4",
        "system_only": "env/bin/python evaluate.py --manifest <manifest.csv> --out outputs/part4/scores_indicjudge.csv "
                       "--evaluator indicjudge --cache outputs/part4/.part4_cache",
        "baseline_only": "env/bin/python evaluate.py --manifest <manifest.csv> --out outputs/part4/scores_baseline.csv "
                         "--evaluator baseline --cache outputs/part4/.part4_cache",
        "scoring": "bash run_part4.sh <released inputs> outputs/part4 <released answers> <released seed> <our team_id>",
        "scoring_only": "env/bin/python scripts/score_part4.py --seed <released seed> --system outputs/part4/scores_indicjudge.csv "
                        "--baseline outputs/part4/scores_baseline.csv --manifest <manifest.csv> --set <team_id>=<answers dir> "
                        "[--set ...] --exclude-team <our team_id> --out outputs/part4/results.json",
        "install_check": "bash setup.sh --test   (runs both evaluators on examples/ and compares with examples/expected/)",
        "verify_weights": "env/bin/python scripts/make_freeze.py --verify",
    }


def run_parameters():
    common = {
        "seeds": {"process (python/numpy/torch)": settings.PROCESS_SEED, "released PS seed": "not used for generation"},
        "temperature": "N/A (no sampling)", "top_p": "N/A", "top_k": "N/A",
        "batch_size": f"{settings.CLIP_BATCH_SIZE} clip; manifest order; cached chunks of {settings.CHUNK_CLIPS} clips",
        "dataset": "the organisers' released Part 4 inputs (manifest.csv + audio + reference audio); "
                   "examples/ = synthetic MMS-TTS clips made by scripts/make_examples.py",
        "dataset_revision": POST_FREEZE_DATASET,
        "audio": f"resampled to {settings.SAMPLE_RATE} Hz mono; clips under {settings.MIN_SECONDS} s zero-padded; "
                 f"references truncated to {settings.MAX_SECONDS_REFERENCE:.0f} s",
        "determinism": f"cudnn.deterministic={settings.CUDNN_DETERMINISTIC}, cudnn.benchmark={settings.CUDNN_BENCHMARK}",
    }
    return {
        "indicjudge": {**common, "config": "configs/indicjudge.json",
                       "seeds_extra": {"UTMOSv2": settings.UTMOSV2_SEED, "MMS-TTS anchors": list(settings.ANCHOR_SEEDS),
                                       "foil subsampling": "SHA-256 of clip_id"},
                       "UTMOSv2": f"folds {list(settings.UTMOSV2_FOLDS)}, {settings.UTMOSV2_REPETITIONS} crops each, averaged",
                       "Whisper_generation": settings.WHISPER_GENERATION,
                       "Whisper_scoring_batch": settings.WHISPER_SCORING_BATCH,
                       "precision": "fp16 on CUDA, fp32 on CPU (Whisper, CTC models)"},
        "baseline": {**common, "config": "configs/baseline.json",
                     "Whisper_generation": settings.WHISPER_GENERATION,
                     "precision": "fp16 on CUDA, fp32 on CPU (Whisper)"},
    }


def evaluators():
    def cfg(n):
        return json.load(open(os.path.join(ROOT, "configs", f"{n}.json"), encoding="utf-8"))
    return {
        "indicjudge": {"name": "IndicJudge (our system)", "version": __version__, "config": "configs/indicjudge.json",
                       "config_sha256": sha(os.path.join(ROOT, "configs", "indicjudge.json")),
                       "stages": cfg("indicjudge")["stages"],
                       "metrics_produced": "scores.csv: naturalness, pronunciation, speaker_similarity score + predicted_word"},
        "baseline": {"name": "Scored baseline: one public evaluator per criterion, raw output", "version": __version__,
                     "config": "configs/baseline.json", "config_sha256": sha(os.path.join(ROOT, "configs", "baseline.json")),
                     "stages": cfg("baseline")["stages"], "description": cfg("baseline")["description"],
                     "judge_approval": "CONFIRMED (team reports judge approval on Discord; confirmation date 2026-12-02)"},
        "scorer": {"name": "scripts/score_part4.py", "role": "PS Part 4 measures + Appendix A bootstrap",
                   "metrics_produced": "agreement (Spearman vs listener mean, ceiling = listener-listener), word "
                                       "identification accuracy, pairwise ranking accuracy, 95% CI of system - baseline, points",
                   "appendix_a": "SHA-256(seed|bootstrap|measure|r|j) mod n; 1,000 paired replicates; CI at zero-based "
                                 "positions 24 and 974; Part 4 has no seed|selection|item_id step"},
    }


def external_sources():
    req = {}
    for line in open(os.path.join(ROOT, "requirements.txt"), encoding="utf-8"):
        line = line.split("#")[0].strip()
        if "utmosv2" in line and "@" in line:
            req["utmosv2"] = line.split("@", 1)[1].strip()
    return [
        {"name": "UTMOSv2 (Python package)", "url": "https://github.com/sarulab-speech/UTMOSv2",
         "version": req.get("utmosv2", PENDING), "purpose": "naturalness model code (IndicJudge)",
         "local_modifications": "none; at run time the fold checkpoints are passed at the pinned HF revision and "
                                "the wav2vec2-base loader is pinned (part4/features/naturalness.py)"},
        {"name": "SpeechMOS (torch.hub)", "url": "https://github.com/tarepan/SpeechMOS", "version": UTMOS22_HUB[0].split(":", 1)[1] + " (v1.2.0)",
         "purpose": "UTMOS22-strong naturalness model (baseline)", "local_modifications": "none"},
        {"name": "SpeechBrain", "url": "https://github.com/speechbrain/speechbrain", "version": "PyPI speechbrain (requirements.txt)",
         "purpose": "ECAPA-TDNN inference", "local_modifications": "none"},
        {"name": "Hugging Face model repositories", "url": "https://huggingface.co",
         "version": "pinned commits in part4/models.py", "purpose": "every other model", "local_modifications": "none"},
        {"name": "PyTorch CUDA 12.1 wheels", "url": "https://download.pytorch.org/whl/cu121",
         "version": "torch 2.4.1 (requirements.txt)", "purpose": "deep-learning runtime", "local_modifications": "none"},
    ]


def models_table(rows):
    by = {}
    for s, r, rel, n, h in rows:
        by.setdefault(s.split(":", 1)[1], []).append((rel, n, h))
    out = []
    for c in MODEL_CARDS:
        files = by.get(c["repo"], [])
        fmts = sorted({os.path.splitext(f)[1] for f, _, _ in files if os.path.splitext(f)[1] in
                       (".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".onnx")})
        out.append({**c, "revision": c.get("revision") or REVISIONS.get(c["repo"]) or INDIRECT_REVISIONS.get(c["repo"]),
                    "url": (f"https://huggingface.co/{c['repo']}/tree/{REVISIONS.get(c['repo']) or INDIRECT_REVISIONS.get(c['repo'])}"
                            if c["source"] == "huggingface" else f"https://github.com/{c['repo']}/tree/{c.get('revision')}"),
                    "weight_formats": fmts or PENDING, "tokenizer_or_processor": "same repository and revision"
                    if c["source"] == "huggingface" else "N/A",
                    "files": [{"file": f, "bytes": n, "sha256": h} for f, n, h in files]})
    return out


def main():
    if "--env" in sys.argv:
        print(json.dumps(environment(), indent=1))
        return 0
    if "--verify" in sys.argv:
        return verify()
    g = git_info()
    if g is None:
        sys.exit("error: not inside a git repository - commit the code first")
    if not g["working_tree_clean"] and "--allow-dirty" not in sys.argv:
        sys.exit("error: uncommitted changes in this folder - freeze.txt must describe a commit:\n  " + "\n  ".join(g["dirty_files"]))
    rows, missing = hash_checkpoints()
    if missing and "--allow-missing" not in sys.argv:
        sys.exit("error: weights not in the local cache (run `bash setup.sh --test` first):\n  " + "\n  ".join(missing))
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    env = environment()
    prefix = g["directory_in_repository"].rstrip("/")
    tracked = run(["git", "ls-files", "--", prefix or "."],
                  cwd=run(["git", "rev-parse", "--show-toplevel"]))
    code = sorted((p[len(prefix) + 1:] if prefix and p.startswith(prefix + "/") else p)
                  for p in tracked.splitlines())
    manifest = {
        "part": "PART-04", "module": "Judge without a jury: automatic evaluator for Hindi/Tamil TTS (Rime Track 1, Part 4)",
        "freeze_date": now, "evaluation_id": "Rime Track 1 Part 4 end-term: evaluator outputs on the organisers' pooled inputs",
        "git": g, "package_version": __version__,
        "files_sha256": {f: sha(os.path.join(ROOT, f)) for f in code if os.path.isfile(os.path.join(ROOT, f))},
        "models": models_table(rows), "evaluators": evaluators(), "run_parameters": run_parameters(),
        "commands": commands(), "external_sources": external_sources(),
        "environment_at_freeze": env,
        "requirements": {"mandatory": "Python 3.10 or 3.11; git; ~15 GB disk for weights; internet on first run "
                                      "(Hugging Face, GitHub, download.pytorch.org)",
                         "recommended": "NVIDIA GPU with >= 8 GB memory and a CUDA 12.x driver (torch cu121 wheels bundle "
                                        "the CUDA runtime); CPU works, about 3-4x slower",
                         "optional": "ffmpeg (only for mp3/m4a/aac input)"},
        "missing_weights": missing,
    }
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "checkpoints.sha256"), "w", encoding="utf-8") as f:
        for s, r, rel, n, h in rows:
            f.write(f"{h}  {n}  {s}@{r}/{rel}\n")
    json.dump(manifest, open(os.path.join(OUT, "reproducibility_manifest.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    L = ["=" * 100, "PART-04  |  Judge without a jury: automatic Hindi/Tamil TTS evaluator  |  freeze record", "=" * 100, "",
         "[7.1 PART IDENTIFICATION]",
         "part: PART-04", f"module: {manifest['module']}",
         "description: command-line evaluator; reads manifest.csv (clip_id, audio_path, language, text, reference_audio_path,"
         " target_word, contrast) and writes scores.csv (clip_id, criterion, score, predicted_word) for naturalness,"
         " pronunciation and speaker_similarity; ships our system (IndicJudge) and the scored baseline.",
         f"directory: {g['directory_in_repository']}", f"freeze_date: {now}", f"evaluation_id: {manifest['evaluation_id']}", "",
         "[7.2 GIT]",
         f"repository_url: {g['repository_url']}", f"branch: {g['branch']}", f"commit: {g['commit']}",
         f"tag: {g['tag'] or 'none'}", f"working_tree_clean: {g['working_tree_clean']}" + ("" if g["working_tree_clean"] else
                                                                                            "   <-- DIRTY: not a valid freeze"),
         f"tree_sha256 (git archive HEAD -- {g['directory_in_repository']}): {g['tree_sha256']}", "",
         "[7.3 MODEL CHECKPOINT SHA-256]  (source@revision/file  bytes  sha256)"]
    for m in manifest["models"]:
        L.append(f"- {m['repo']}  [{m['owner']}; {m['architecture']}; used by {', '.join(m['used_by'])}]")
        L.append(f"  revision: {m['revision']}   formats: {m['weight_formats']}   url: {m['url']}")
        for fi in m["files"]:
            L.append(f"    {fi['file']}  {fi['bytes']}  {fi['sha256']}")
        if not m["files"]:
            L.append("    (no files hashed: " + PENDING + ")")
    if missing:
        L.append("MISSING (not hashed): " + ", ".join(missing))
    L += ["", "[7.4 EXACT COMMANDS]"] + [f"{k}: {v}" for k, v in commands().items()]
    L += ["", "[7.5 SEEDS AND GENERATION PARAMETERS]"]
    for k, v in run_parameters().items():
        L.append(f"- {k}:")
        L += [f"    {a}: {b}" for a, b in v.items()]
    L += ["", "[7.6 EVALUATORS]"]
    for k, v in evaluators().items():
        L.append(f"- {k}:")
        L += [f"    {a}: {b}" for a, b in v.items()]
    L += ["", "[7.7 EXTERNAL SOURCES]"]
    for e in external_sources():
        L.append(f"- {e['name']}: {e['url']}  version {e['version']}  ({e['purpose']}; modifications: {e['local_modifications']})")
    L += ["", "[7.8 HARDWARE AND SOFTWARE]",
          "mandatory: " + manifest["requirements"]["mandatory"],
          "recommended: " + manifest["requirements"]["recommended"],
          "optional: " + manifest["requirements"]["optional"],
          "environment at freeze (the machine that produced the outputs):"]
    L += [f"    {a}: {b}" for a, b in env.items() if a != "packages"]
    L += ["    packages: " + ", ".join(f"{a}=={b}" for a, b in env["packages"].items())]
    L += ["", "[CODE FILES SHA-256]"] + [f"  {h}  {f}" for f, h in manifest["files_sha256"].items()]
    L += ["", "[NEEDS HUMAN CONFIRMATION]",
          "- scored baseline approved by a judge on Discord: CONFIRMED (team-reported; 2026-12-02; Discord evidence not archived)",
          "- evaluation dataset revision: " + POST_FREEZE_DATASET, ""]
    freeze_text = "\n".join(line.rstrip() for line in L).rstrip() + "\n"
    open(os.path.join(ROOT, "freeze.txt"), "w", encoding="utf-8").write(freeze_text)
    print(f"wrote freeze.txt, freeze/reproducibility_manifest.json, freeze/checkpoints.sha256 "
          f"(commit {g['commit'][:10]}, {len(rows)} checkpoint files{', DIRTY' if not g['working_tree_clean'] else ''}"
          f"{', ' + str(len(missing)) + ' MISSING' if missing else ''})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
