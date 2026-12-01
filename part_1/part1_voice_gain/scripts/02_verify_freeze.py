#!/usr/bin/env python3
"""Compute SHA-256 hashes for frozen checkpoints & manifests and write freeze.txt."""

from __future__ import annotations

import argparse
import hashlib
import subprocess
from pathlib import Path

import yaml


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit_hash(repo_dir: Path) -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "<git-commit-unavailable>"


def main() -> int:
    part1_vg_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Verify frozen models/manifests and generate freeze.txt.")
    parser.add_argument("--final-config", type=Path, default=part1_vg_root / "configs" / "final_system.yaml")
    parser.add_argument("--baseline-config", type=Path, default=part1_vg_root / "configs" / "voice_gain_baseline.yaml")
    parser.add_argument("--pipeline-manifest", type=Path, default=None, help="Override path to pipeline_manifest.csv")
    parser.add_argument("--baseline-manifest", type=Path, default=None, help="Override path to baseline_pipeline_manifest.csv")
    parser.add_argument("--output", type=Path, default=part1_vg_root / "freeze.txt")
    args = parser.parse_args()

    final_cfg = yaml.safe_load(args.final_config.read_text(encoding="utf-8"))
    base_cfg = yaml.safe_load(args.baseline_config.read_text(encoding="utf-8"))

    repo_root = part1_vg_root.parents[1]
    commit = git_commit_hash(repo_root)

    final_ckpt = (part1_vg_root / final_cfg["model"]["checkpoint_weights"]).resolve()
    base_ckpt = (part1_vg_root / base_cfg["model"]["checkpoint_weights"]).resolve()

    pipeline_manifest = args.pipeline_manifest or (part1_vg_root / final_cfg["training_data"]["manifest_path"]).resolve()
    baseline_manifest = args.baseline_manifest or (part1_vg_root / base_cfg["training_data"]["manifest_path"]).resolve()

    fin_inf = final_cfg["inference"]
    base_inf = base_cfg["inference"]

    final_sha = sha256_file(final_ckpt) if final_ckpt.is_file() else f"MISSING ({final_ckpt})"
    base_sha = sha256_file(base_ckpt) if base_ckpt.is_file() else f"MISSING ({base_ckpt})"

    pipeline_sha = (
        sha256_file(pipeline_manifest)
        if pipeline_manifest.is_file()
        else f"NOT_PRESENT ({pipeline_manifest})"
    )
    baseline_sha = (
        sha256_file(baseline_manifest)
        if baseline_manifest.is_file()
        else f"NOT_PRESENT ({baseline_manifest})"
    )

    final_cmd = (
        f"bash scripts/run_eval.sh --text-file <SELECTED_SENTENCES> "
        f"--reference-audio <SELECTED_SPEAKER> --language {fin_inf['language']} "
        f"--seed {fin_inf['seed']} --max-retries {fin_inf['max_retries']}"
    )
    base_cmd = (
        f"bash scripts/run_compare.sh --only-model-a "
        f"--text-file <SELECTED_SENTENCES> --reference-audio <SELECTED_SPEAKER> "
        f"--language {base_inf['language']} --no-normalize --seed {base_inf['seed']}"
    )

    lines = [
        f"# Team {final_cfg['team_id']} | git_commit={commit}",
        f"# pipeline_manifest_sha256={pipeline_sha}",
        f"# baseline_pipeline_manifest_sha256={baseline_sha}",
        "",
        "[part1_voice_gain_final_system]",
        "# Your final system trained on pipeline_manifest.csv",
        f"model_checkpoint_sha256={final_sha}",
        f"generation_command={final_cmd}",
        f"generation_seed={fin_inf['seed']}",
        "",
        "[part1_voice_gain_baseline]",
        "# Differing from the final system only in Part 1 training data (baseline_pipeline_manifest.csv)",
        "# under the same starting checkpoint, other data, seeds, hyperparameters, and training steps",
        f"model_checkpoint_sha256={base_sha}",
        f"generation_command={base_cmd}",
        f"generation_seed={base_inf['seed']}",
        "",
        "[other_track1_systems_and_baselines]",
        "# Include checkpoint SHA-256 hashes, generation commands, and seeds for any other Track 1",
    ]

    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote freeze manifest to {args.output}")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
