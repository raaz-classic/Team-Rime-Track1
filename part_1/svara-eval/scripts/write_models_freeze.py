#!/usr/bin/env python3
"""Write models.freeze.txt: every model checkpoint used, with its exact version and SHA-256.

Two kinds of entries:
  - checkpoints from the team Google Drive folder (placed under models/ by
    scripts/setup_models.py); hashes come from scripts/models*.sha256 and are
    re-checked against the files in models/ when they are present;
  - public Hugging Face models, loaded at the commits pinned in
    src/svara_eval/eval_config.py (HF_REVISIONS); each listed file is fetched
    from the local Hugging Face cache (downloaded if missing) and hashed.

Usage (tts env):
    python scripts/write_models_freeze.py            # writes models.freeze.txt
    python scripts/write_models_freeze.py --check    # exit 1 if the file is out of date
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_DIR / "src" / "svara_eval"))
import eval_config  # noqa: E402

OUTPUT = REPO_DIR / "models.freeze.txt"
BASE = "kenpath/svara-tts-v1"

# Team Drive model groups: each file in the corresponding setup manifest is
# included, not just the main weights. Locally present files are re-hashed.
TEAM_MODELS = [
    (
        "Final System: improved-pipeline Svara-TTS v1 checkpoint "
        "(full merged model; pipeline_manifest_final.csv; LoRA r=64, 3 epochs)",
        "models.sha256",
        [
            f"svara_checkpoints/after_004000/{filename}"
            for filename in (
                "chat_template.jinja",
                "config.json",
                "generation_config.json",
                "model.safetensors",
                "tokenizer_config.json",
                "tokenizer.json",
            )
        ],
    ),
    (
        "Voice-Gain Baseline: baseline-pipeline Svara-TTS v1 checkpoint "
        "(full merged model; baseline_pipeline_manifest.csv; LoRA r=64, 3 epochs)",
        "models_compare.sha256",
        [
            f"svara_checkpoints/merged_model/{filename}"
            for filename in (
                "chat_template.jinja",
                "config.json",
                "generation_config.json",
                "model.safetensors",
                "tokenizer_config.json",
                "tokenizer.json",
            )
        ],
    ),
    (
        "Svara-TTS v1 merged_model_small checkpoint (comparison model; not used by "
        "the locked Part 1 baseline/final inference)",
        "models_compare.sha256",
        [
            f"svara_checkpoints/merged_model_small/{filename}"
            for filename in (
                "chat_template.jinja",
                "config.json",
                "generation_config.json",
                "model.safetensors",
                "tokenizer_config.json",
                "tokenizer.json",
            )
        ],
    ),
    (
        "AI4Bharat IndicConformer Maithili hybrid CTC/RNNT large ASR checkpoint; "
        "corresponds to ai4bharat/indicconformer_stt_mai_hybrid_rnnt_large"
        "@5f8353c8f4ba564a013791a10790ee2552e63825 (gated)",
        "models.sha256",
        ["indicconformer_stt_mai_hybrid_rnnt_large.nemo"],
    ),
    (
        "AI4Bharat IndicLID-FTN v1.0 FastText native-script LID checkpoint. "
        "The release filename is model_baseline_roman.bin; IndicLID's native_inference "
        "loads it as FTN. Source archive: "
        "https://github.com/AI4Bharat/IndicLID/releases/download/v1.0/indiclid-ftn.zip",
        "models.sha256",
        ["indiclid/indiclid-ftn/model_baseline_roman.bin"],
    ),
    (
        "AI4Bharat IndicLID-FTR v1.0 FastText roman-script LID checkpoint. "
        "Source archive: "
        "https://github.com/AI4Bharat/IndicLID/releases/download/v1.0/indiclid-ftr.zip",
        "models.sha256",
        ["indiclid/indiclid-ftr/model_baseline_roman.bin"],
    ),
    (
        "AI4Bharat IndicLID-BERT v1.0 roman-script fallback classifier. "
        "The source/training code spells its filename basline_nn_simple.pt. "
        "Source archive: "
        "https://github.com/AI4Bharat/IndicLID/releases/download/v1.0/indiclid-bert.zip",
        "models.sha256",
        ["indiclid/indiclid-bert/basline_nn_simple.pt"],
    ),
]

# Public Hugging Face models: (repo, files, what it is used for)
HF_MODELS = [
    (BASE, ["model-00001-of-00003.safetensors", "model-00002-of-00003.safetensors",
            "model-00003-of-00003.safetensors", "model.safetensors.index.json",
            "config.json", "chat_template.jinja", "special_tokens_map.json",
            "tokenizer.json", "tokenizer_config.json"],
     "Svara-TTS v1 base; used for training and LoRA-adapter inference. The two "
     "frozen Part 1 checkpoints are full merged models and load without this base."),
    ("hubertsiuzdak/snac_24khz", ["config.json", "pytorch_model.bin"],
     "SNAC 24 kHz audio codec required by Svara inference"),
    ("openai/whisper-large-v3",
     ["config.json", "generation_config.json", "model.safetensors",
      "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json",
      "special_tokens_map.json", "added_tokens.json", "normalizer.json",
      "merges.txt", "vocab.json"],
     "Whisper ASR for English, Hindi, and Tamil; includes model and processor/tokenizer assets"),
    ("microsoft/wavlm-base-plus-sv",
     ["config.json", "preprocessor_config.json", "pytorch_model.bin"],
     "WavLM speaker-similarity model and feature extractor; pinned revision uses pytorch_model.bin"),
    ("ai4bharat/IndicBERTv2-MLM-only",
     ["config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"],
     "IndicLID-BERT tokenizer/config assets for the roman-script fallback; classifier weights are the team .pt file"),
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def repo_prefix() -> str:
    """Path of this folder inside the git repository, e.g. 'part_1/svara-eval/'."""
    try:
        top = subprocess.run(["git", "-C", str(REPO_DIR), "rev-parse", "--show-toplevel"],
                             capture_output=True, text=True, check=True).stdout.strip()
        return REPO_DIR.relative_to(Path(top).resolve()).as_posix() + "/"
    except (subprocess.CalledProcessError, FileNotFoundError, ValueError):
        return ""


def manifest_hash(manifest: str, relative: str) -> str:
    for line in (REPO_DIR / "scripts" / manifest).read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, path = line.split(maxsplit=1)
            if path.strip() == relative:
                return digest
    raise SystemExit(f"{relative} is not listed in scripts/{manifest}")


def build() -> str:
    from huggingface_hub import hf_hub_download

    prefix = repo_prefix()
    blocks = [
        "# Model freeze: every checkpoint used by svara-eval, with exact version and SHA-256.",
        "# Generated by scripts/write_models_freeze.py. Do not edit by hand.",
        "# Checkpoint paths are where scripts/setup_models.py puts the files from the team",
        "# Google Drive folder. Team hashes come from the setup SHA-256 manifests and",
        "# are checked against local files when present. Hugging Face assets are pinned",
        "# by src/svara_eval/eval_config.py and cached in ~/.cache/huggingface.",
        "",
        "## Checkpoints (team Google Drive folder)",
    ]
    for name, manifest, files in TEAM_MODELS:
        for relative in files:
            digest = manifest_hash(manifest, relative)
            local = REPO_DIR / "models" / relative
            if local.is_file() and sha256(local) != digest:
                raise SystemExit(
                    f"models/{relative} does not match scripts/{manifest}; fix that first."
                )
            blocks += [
                "",
                f"Model:\n{name}",
                "",
                f"Checkpoint:\n{prefix}models/{relative}",
                "",
                f"SHA-256:\n{digest}",
                "",
                "---",
            ]

    blocks += ["", "## Public Hugging Face models"]
    for repo, files, use in HF_MODELS:
        revision = eval_config.HF_REVISIONS[repo]
        for filename in files:
            path = Path(hf_hub_download(repo, filename, revision=revision))
            blocks += ["", f"Model: {repo} ({use})", f"Repository: {repo}", f"Revision: {revision}",
                       f"File: {filename}", f"SHA-256: {sha256(path)}"]
    return "\n".join(blocks) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Write models.freeze.txt.")
    parser.add_argument("--check", action="store_true", help="Only compare with the existing file.")
    args = parser.parse_args()
    text = build()
    if args.check:
        current = OUTPUT.read_text(encoding="utf-8") if OUTPUT.is_file() else ""
        print("models.freeze.txt is up to date." if current == text else "models.freeze.txt is OUT OF DATE.")
        return 0 if current == text else 1
    OUTPUT.write_text(text, encoding="utf-8")
    print(f"Wrote {OUTPUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
