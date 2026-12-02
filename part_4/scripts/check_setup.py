#!/usr/bin/env python
"""Check that this Python environment can run the Part 4 evaluators.

  python scripts/check_setup.py

Checks the Python version, that every package in requirements.txt is installed
at the pinned version (for this operating system), the compute device, and free
disk for the ~14 GB of model weights. Exit code 0 = ready, 1 = something to fix.
"""
import os
import platform
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ok = True


def line(status, msg):
    global ok
    ok &= status != "FAIL"
    print(f"[{status:4}] {msg}")


def main():
    v = sys.version_info
    line("OK" if (v.major, v.minor) in ((3, 10), (3, 11)) else "FAIL",
         f"Python {platform.python_version()} on {platform.system()} {platform.machine()} (need 3.10 or 3.11)")

    from importlib.metadata import PackageNotFoundError, version
    from packaging.requirements import Requirement
    bad = []
    for raw in open(os.path.join(ROOT, "requirements.txt"), encoding="utf-8"):
        raw = raw.split("#")[0].strip()
        if not raw or raw.startswith("-"):
            continue
        r = Requirement(raw)
        if r.marker and not r.marker.evaluate():
            continue
        try:
            have = version(r.name)
        except PackageNotFoundError:
            bad.append(f"{r.name} missing")
            continue
        if r.url:  # utmosv2 from git at a fixed commit
            continue
        want = str(r.specifier).lstrip("=")
        if have != want:
            bad.append(f"{r.name} {have} (want {want})")
    line("FAIL" if bad else "OK", "packages: " + ("; ".join(bad) if bad else "all pinned versions installed"))

    try:
        import torch
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            gb = p.total_memory / 2**30
            line("OK" if gb >= 7.5 else "WARN", f"GPU {p.name}, {gb:.1f} GB "
                 + ("" if gb >= 7.5 else "(under 8 GB: may run out of memory)"))
        else:
            line("WARN", "no CUDA GPU: runs on CPU, roughly 10x slower (IndicJudge ~2-3 min per clip)")
    except Exception as e:  # noqa: BLE001
        line("FAIL", f"torch does not import: {e}")

    failed = []
    for mod in ("transformers", "speechbrain", "onnxruntime", "librosa", "soundfile", "utmosv2", "jiwer"):
        try:
            __import__(mod)
        except Exception as e:  # noqa: BLE001
            failed.append(f"{mod} ({type(e).__name__}: {e})")
    line("FAIL" if failed else "OK", "cannot import: " + "; ".join(failed) if failed else "all modules import")

    hf = os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
    os.makedirs(hf, exist_ok=True)
    free = shutil.disk_usage(hf).free / 2**30
    line("OK" if free > 20 else "WARN", f"{free:.0f} GB free for model weights in {hf} (first run downloads ~14 GB)")
    line("OK" if shutil.which("ffmpeg") else "WARN",
         "ffmpeg found" if shutil.which("ffmpeg") else "no ffmpeg: wav/flac/ogg work; mp3/m4a/aac need ffmpeg")
    print("READY" if ok else "NOT READY - fix the FAIL lines above")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
