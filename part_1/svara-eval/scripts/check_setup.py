#!/usr/bin/env python3
"""Verify that everything evaluate_tts_cer_similarity.py needs is in place.

Run with the main (tts) environment's Python:
    python scripts/check_setup.py [--model-path models/svara_checkpoints/after_004000]
Exits non-zero if any required check fails.
"""

from __future__ import annotations

import argparse
import importlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src" / "svara_eval"
sys.path.insert(0, str(SRC_DIR))
import eval_config as config  # noqa: E402

HF_MODELS = (
    "kenpath/svara-tts-v1",
    "hubertsiuzdak/snac_24khz",
    "openai/whisper-large-v3",
    "microsoft/wavlm-base-plus-sv",
)
results: list[tuple[str, bool, str, bool]] = []


def check(name: str, ok: bool, detail: str = "", required: bool = True) -> None:
    results.append((name, ok, detail, required))


def check_file(name: str, path: str | Path) -> None:
    check(name, Path(path).is_file(), str(path))


def check_imports_in(name: str, python: str, modules: str, extra_path: str | None = None) -> None:
    if not Path(python).is_file():
        check(name, False, f"interpreter not found: {python}")
        return
    code = (f"import sys; sys.path.insert(0, {extra_path!r}); " if extra_path else "") + f"import {modules}"
    completed = subprocess.run([python, "-c", code], capture_output=True, text=True, timeout=600)
    error = (completed.stderr.strip().splitlines() or [""])[-1]
    check(name, completed.returncode == 0, python if completed.returncode == 0 else f"{python}: {error}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-path", type=Path, action="append", default=[],
                        help="Svara model/adapter dir to check (repeat for several)")
    parser.add_argument("--skip-subprocess-imports", action="store_true",
                        help="Only check that the helper interpreters exist (faster).")
    args = parser.parse_args()

    # Main env packages (this interpreter).
    for module in ("torch", "transformers", "peft", "snac", "soundfile", "librosa",
                   "noisereduce", "fasttext", "pandas"):
        try:
            imported = importlib.import_module(module)
            check(f"tts env: import {module}", True, getattr(imported, "__version__", ""))
        except Exception as exc:  # noqa: BLE001
            check(f"tts env: import {module}", False, f"{type(exc).__name__}: {exc}")
    try:
        import torch
        check("CUDA available", torch.cuda.is_available(),
              torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only (slow)",
              required=False)
    except Exception:  # noqa: BLE001
        pass

    # Helper environments.
    if args.skip_subprocess_imports:
        check("ASR interpreter", Path(config.ASR_PYTHON).is_file(), config.ASR_PYTHON)
        check("TN interpreter", Path(config.TN_PYTHON).is_file(), config.TN_PYTHON)
    else:
        # Run the real ASR script: it applies pyarrow/lightning compatibility
        # shims before importing NeMo, which a bare `import nemo` would miss.
        if Path(config.ASR_PYTHON).is_file() and Path(config.ASR_SCRIPT).is_file():
            completed = subprocess.run([config.ASR_PYTHON, config.ASR_SCRIPT, "--help"],
                                       capture_output=True, text=True, timeout=600)
            error = (completed.stderr.strip().splitlines() or [""])[-1]
            check("ASR env: NeMo loads via ASR script", completed.returncode == 0,
                  config.ASR_PYTHON if completed.returncode == 0 else f"{config.ASR_PYTHON}: {error}")
        else:
            check("ASR env: NeMo loads via ASR script", False,
                  f"missing interpreter or script: {config.ASR_PYTHON}, {config.ASR_SCRIPT}")
        check_imports_in("TN env: import indic_text_normalization", config.TN_PYTHON,
                         "pynini, indic_text_normalization", extra_path=config.INDIC_TN_REPO)

    # Code and models.
    check_file("ASR script", config.ASR_SCRIPT)
    check_file("TN bridge script", config.TN_SCRIPT)
    check_file("IndicConformer model", config.ASR_MODEL)
    check_file("IndicLID code", Path(config.INDICLID_DIR) / "ai4bharat" / "IndicLID.py")
    for model_file in ("indiclid-ftn/model_baseline_roman.bin", "indiclid-ftr/model_baseline_roman.bin",
                       "indiclid-bert/basline_nn_simple.pt"):
        check_file(f"IndicLID {model_file.split('/')[0]}", Path(config.INDICLID_DIR) / "models" / model_file)
    check("indic-text-normalization repo",
          (Path(config.INDIC_TN_REPO) / "indic_text_normalization").is_dir(), config.INDIC_TN_REPO)
    check("ffmpeg on PATH", shutil.which("ffmpeg") is not None, shutil.which("ffmpeg") or "", required=False)

    for model_path in args.model_path:
        is_adapter = (model_path / "adapter_config.json").is_file()
        check("Svara model path", is_adapter or (model_path / "config.json").is_file(),
              f"{model_path} ({'LoRA adapter' if is_adapter else 'full model'})")

    # HF models: only warn, they download on first use.
    try:
        from huggingface_hub import scan_cache_dir
        cached = {repo.repo_id for repo in scan_cache_dir().repos}
    except Exception:  # noqa: BLE001
        cached = set()
    for repo_id in HF_MODELS:
        check(f"HF cache: {repo_id}", repo_id in cached,
              "cached" if repo_id in cached else "not cached; downloads on first run", required=False)
    check("HF_TOKEN set", bool(os.environ.get("HF_TOKEN")), "needed only for gated repos", required=False)

    failed = 0
    for name, ok, detail, required in results:
        status = "OK  " if ok else ("FAIL" if required else "WARN")
        failed += (not ok) and required
        print(f"[{status}] {name}" + (f"  - {detail}" if detail else ""))
    print(f"\n{failed} required check(s) failed." if failed else "\nAll required checks passed.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
