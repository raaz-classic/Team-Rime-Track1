#!/usr/bin/env python3
"""Calculate Microsoft WavLM speaker-embedding similarity."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoFeatureExtractor, WavLMForXVector

import eval_config


DEFAULT_MODEL = "microsoft/wavlm-base-plus-sv"
TARGET_SAMPLE_RATE = 16000


def load_wavlm(model_name: str, device: torch.device):
    """Load the WavLM feature extractor and model at the pinned revision.

    The pinned commit of microsoft/wavlm-base-plus-sv only has pytorch_model.bin;
    use_safetensors=False stops transformers from fetching an auto-converted
    model.safetensors from a Hub pull request instead.
    """
    revision = eval_config.hf_revision(model_name)
    extra = {"use_safetensors": False} if revision and model_name == DEFAULT_MODEL else {}
    feature_extractor = AutoFeatureExtractor.from_pretrained(model_name, revision=revision)
    model = WavLMForXVector.from_pretrained(model_name, revision=revision, **extra)
    return feature_extractor, model.to(device).eval()


def load_audio(path: Path) -> torch.Tensor:
    import soundfile as sf

    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")
    samples, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
    waveform = torch.from_numpy(samples).mean(dim=1)
    if waveform.numel() == 0:
        raise ValueError(f"Audio file is empty: {path}")
    if sample_rate != TARGET_SAMPLE_RATE:
        target_length = round(waveform.numel() * TARGET_SAMPLE_RATE / sample_rate)
        waveform = F.interpolate(
            waveform.view(1, 1, -1),
            size=target_length,
            mode="linear",
            align_corners=False,
        ).view(-1)
    return waveform


def extract_embedding(
    model: WavLMForXVector,
    feature_extractor: AutoFeatureExtractor,
    waveform: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    inputs = feature_extractor(
        waveform.cpu().numpy(),
        sampling_rate=TARGET_SAMPLE_RATE,
        return_tensors="pt",
        padding=True,
    )
    inputs = {name: value.to(device) for name, value in inputs.items()}
    with torch.inference_mode():
        outputs = model(**inputs)
    embedding = outputs.embeddings
    return F.normalize(embedding, p=2, dim=-1)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Calculate Microsoft WavLM speaker similarity between two audio files."
    )
    parser.add_argument("audio_1", type=Path, help="First audio file.")
    parser.add_argument("audio_2", type=Path, help="Second audio file.")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Hugging Face WavLM speaker model (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Inference device (default: auto).",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA was requested but is not available.", file=sys.stderr)
        return 2
    device_name = (
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else "cpu"
        if args.device == "auto"
        else args.device
    )
    device = torch.device(device_name)

    try:
        print(f"Loading WavLM model: {args.model}")
        feature_extractor, model = load_wavlm(args.model, device)

        first = extract_embedding(
            model, feature_extractor, load_audio(args.audio_1), device
        )
        second = extract_embedding(
            model, feature_extractor, load_audio(args.audio_2), device
        )
        similarity = F.cosine_similarity(first, second, dim=-1).item()
    except ImportError as exc:
        print(
            "Missing dependency. Install torch, transformers, and soundfile "
            "in the inference environment.",
            file=sys.stderr,
        )
        print(f"Details: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"WavLM speaker similarity failed: {exc}", file=sys.stderr)
        return 1

    print(f"Audio 1: {args.audio_1}")
    print(f"Audio 2: {args.audio_2}")
    print(f"WavLM cosine similarity: {similarity:.6f}")
    print("Interpretation: closer to 1.0 indicates greater speaker similarity.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
