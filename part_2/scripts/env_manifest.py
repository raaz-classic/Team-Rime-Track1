#!/usr/bin/env python3
"""Write a non-secret environment manifest for a reproduction run."""
from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path


def command_output(argv: list[str]) -> str | None:
    try:
        return subprocess.run(argv, check=True, capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _required_distributions() -> list[str]:
    names = {"torch", "torchaudio", "deepspeed", "resemble-enhance", "f5-tts", "cached-path", "pydub"}
    req_file = Path(__file__).resolve().parents[1] / "requirements.txt"
    if req_file.exists():
        for raw in req_file.read_text(encoding="utf-8").splitlines():
            line = raw.split("#", 1)[0].strip()
            if not line or line.startswith(("-", "git+")):
                continue
            match = re.match(r"([A-Za-z0-9_.-]+)", line)
            if match:
                names.add(match.group(1))
    return sorted(names, key=str.lower)


def collect() -> dict:
    info: dict = {"python": sys.version, "platform": platform.platform(), "machine": platform.machine(),
                  "processor": platform.processor(), "cpu_count": os.cpu_count(),
                  "libc": platform.libc_ver(),
                  "disk_free_bytes": shutil.disk_usage(Path.cwd()).free,
                  "packages": {name: (md.version(name) if _has_dist(name) else None)
                               for name in _required_distributions()},
                  "ffmpeg": command_output(["ffmpeg", "-version"]),
                  "credentials": "not collected"}
    try:
        import psutil
        info["ram_total_bytes"] = psutil.virtual_memory().total
    except Exception:
        info["ram_total_bytes"] = None
    try:
        import torch
        info["torch_cuda_version"] = torch.version.cuda
        info["cuda_available"] = torch.cuda.is_available()
        info["cuda_devices"] = ([{"name": torch.cuda.get_device_name(i),
                                  "memory_total_bytes": torch.cuda.get_device_properties(i).total_memory}
                                 for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else [])
        info["mps_available"] = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    except Exception as exc:
        info["torch_probe_error"] = type(exc).__name__
    info["nvidia_smi"] = command_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"])
    return info


def _has_dist(name: str) -> bool:
    try:
        md.version(name)
        return True
    except md.PackageNotFoundError:
        return False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=Path("outputs/reports/environment_manifest.json"))
    args = ap.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(collect(), indent=2) + "\n", encoding="utf-8")
    print(f"Wrote non-secret environment manifest: {args.output}")


if __name__ == "__main__":
    main()
