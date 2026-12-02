#!/usr/bin/env python3
"""Run locked inference for Final System (run_eval.sh) and Voice-Gain Baseline (run_compare.sh --only-model-a),
validate completeness of all generated WAVs, and package outputs.zip + outputs_hash.txt.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import wave
import zipfile
from pathlib import Path

import yaml


def validate_wav(path: Path) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"Missing or empty WAV file: {path}")
    with wave.open(str(path), "rb") as wav_file:
        if wav_file.getnchannels() != 1:
            raise RuntimeError(f"Expected mono WAV, got {wav_file.getnchannels()} channels: {path}")
        if wav_file.getnframes() <= 0:
            raise RuntimeError(f"WAV has zero audio frames: {path}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_cmd(cmd: list[str], cwd: Path, env: dict[str, str]) -> None:
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd), env=env, check=True)


def sanitize_id(item_id: str) -> str:
    return item_id.replace("/", "__")


def main() -> int:
    part1_vg_root = Path(__file__).resolve().parents[1]
    svara_eval_dir = (part1_vg_root.parent / "svara-eval").resolve()

    parser = argparse.ArgumentParser(description="Generate locked Part 1 Voice Gain outputs and package outputs.zip.")
    parser.add_argument("--selection-manifest", type=Path, default=part1_vg_root / "selection" / "selected_items.json")
    parser.add_argument("--final-config", type=Path, default=part1_vg_root / "configs" / "final_system.yaml")
    parser.add_argument("--baseline-config", type=Path, default=part1_vg_root / "configs" / "voice_gain_baseline.yaml")
    parser.add_argument("--output-dir", type=Path, default=part1_vg_root / "outputs")
    parser.add_argument("--zip-path", type=Path, default=part1_vg_root / "outputs.zip")
    parser.add_argument("--hash-path", type=Path, default=part1_vg_root / "outputs_hash.txt")
    args = parser.parse_args()

    manifest = json.loads(args.selection_manifest.read_text(encoding="utf-8"))
    selected_sentences = manifest["selected_sentences"]
    speaker_audio = Path(manifest["selected_speaker"]["audio_path"]).resolve()
    sentences_txt = (args.selection_manifest.parent / "selected_sentences.txt").resolve()

    final_cfg = yaml.safe_load(args.final_config.read_text(encoding="utf-8"))
    base_cfg = yaml.safe_load(args.baseline_config.read_text(encoding="utf-8"))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    final_run_dir = (args.output_dir / "final_system_run").resolve()
    base_run_dir = (args.output_dir / "baseline_run").resolve()

    # 1. Final System via run_eval.sh (after_004000, max_retries=0, normalize=off)
    fin_inf = final_cfg["inference"]
    fin_env = os.environ.copy()
    fin_env["MODEL_PATH"] = str((part1_vg_root / final_cfg["model"]["checkpoint_path"]).resolve())
    fin_env["OUTPUT_DIR"] = str(final_run_dir)
    fin_cmd = [
        "bash",
        "scripts/run_eval.sh",
        "--text-file", str(sentences_txt),
        "--reference-audio", str(speaker_audio),
        "--language", fin_inf["language"],
        "--max-retries", str(fin_inf["max_retries"]),
        "--seed", str(fin_inf["seed"]),
    ]
    if fin_inf.get("normalize", False):
        fin_cmd.append("--normalize")
    run_cmd(fin_cmd, cwd=svara_eval_dir, env=fin_env)

    # 2. Voice-Gain Baseline via run_compare.sh --only-model-a (merged_model, pure mode)
    base_inf = base_cfg["inference"]
    base_env = os.environ.copy()
    base_env["MODEL_A"] = str((part1_vg_root / base_cfg["model"]["checkpoint_path"]).resolve())
    base_env["OUTPUT_DIR"] = str(base_run_dir)
    base_cmd = [
        "bash",
        "scripts/run_compare.sh",
        "--only-model-a",
        "--mode-a", "pure",
        "--text-file", str(sentences_txt),
        "--reference-audio", str(speaker_audio),
        "--language", base_inf["language"],
        "--seed", str(base_inf["seed"]),
    ]
    if not base_inf.get("normalize", False):
        base_cmd.append("--no-normalize")
    run_cmd(base_cmd, cwd=svara_eval_dir, env=base_env)

    # 3. Validate completeness & copy to clean structure for outputs.zip
    packaged_dir = args.output_dir / "packaged"
    if packaged_dir.exists():
        shutil.rmtree(packaged_dir)
    (packaged_dir / "final_system").mkdir(parents=True, exist_ok=True)
    (packaged_dir / "baseline").mkdir(parents=True, exist_ok=True)

    fin_lang = fin_inf["language"].lower()
    base_lang = base_inf["language"].lower()
    for idx, item in enumerate(selected_sentences, start=1):
        safe_name = f"{sanitize_id(item['item_id'])}.wav"
        fin_src = final_run_dir / "audio" / fin_lang / f"{idx:04d}.wav"
        base_src = base_run_dir / "audio" / "merged_model" / base_lang / f"{idx}.wav"
        validate_wav(fin_src)
        validate_wav(base_src)
        shutil.copy2(fin_src, packaged_dir / "final_system" / safe_name)
        shutil.copy2(base_src, packaged_dir / "baseline" / safe_name)

    with zipfile.ZipFile(args.zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for wav_path in sorted(packaged_dir.rglob("*.wav")):
            zf.write(wav_path, arcname=wav_path.relative_to(packaged_dir).as_posix())

    zip_hash = sha256_file(args.zip_path)
    args.hash_path.write_text(f"{zip_hash}  {args.zip_path.name}\n", encoding="utf-8")
    print(f"Verified {len(selected_sentences)} final_system + {len(selected_sentences)} baseline WAVs.")
    print(f"Packaged: {args.zip_path}")
    print(f"SHA-256 : {zip_hash} -> {args.hash_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
