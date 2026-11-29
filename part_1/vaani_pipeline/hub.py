"""Loading the Vaani dataset and the ASR/LID model from the Hugging Face Hub.

Authentication uses the token from the ``HF_TOKEN`` environment variable or
a saved ``hf auth login``.
"""

from __future__ import annotations

import inspect
import logging
import os
import sys

import numpy as np
import soundfile as sf

from . import config
from .errors import PipelineError

logger = logging.getLogger(__name__)


def log_environment() -> None:
    """Log the PyTorch build and the accelerators that are available."""
    import torch

    logger.info("PyTorch: %s", torch.__version__)
    logger.info("CUDA available: %s", torch.cuda.is_available())

    if torch.cuda.is_available():
        logger.info("GPU: %s", torch.cuda.get_device_name(0))
        logger.info(
            "GPU memory: %s GB",
            round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2),
        )

    mps = getattr(torch.backends, "mps", None)
    logger.info("MPS available: %s", bool(mps and mps.is_available()))


def resolve_device(requested: str):
    """Check the requested device. Returns None for "auto" (library default)."""
    import torch

    if requested not in config.DEVICE_CHOICES:
        raise PipelineError(f"Unknown device {requested!r}; choose one of {config.DEVICE_CHOICES}.")

    if requested == "auto":
        return None

    if requested == "cuda" and not torch.cuda.is_available():
        raise PipelineError("--device cuda was requested but no CUDA GPU is available.")

    if requested == "mps":
        mps = getattr(torch.backends, "mps", None)
        if not (mps and mps.is_available()):
            raise PipelineError("--device mps was requested but MPS is not available.")

    return requested


def load_vaani_dataset_undecoded():
    """The same stream, with audio left as the original file bytes."""
    from datasets import Audio

    return load_vaani_dataset().cast_column("audio", Audio(decode=False))


def load_vaani_dataset():
    """Stream the Maithili train split of Vaani at the pinned revision."""
    from datasets import load_dataset

    dataset = load_dataset(
        config.DATASET_NAME,
        config.DATASET_CONFIG,
        split=config.DATASET_SPLIT,
        streaming=True,
        token=True,
        revision=config.DATASET_REVISION,
    )

    logger.info("Dataset loaded: %s/%s@%s", config.DATASET_NAME, config.DATASET_CONFIG, config.DATASET_REVISION)
    return dataset


def load_asr_model(device=None):
    """Download Indic Transcribe Core and load it with its bundled code.

    ``device`` is None to let the library choose, or "cuda", "mps" or "cpu".
    """
    from huggingface_hub import snapshot_download

    model_dir = snapshot_download(
        config.MODEL_REPO,
        token=True,
        revision=config.MODEL_REVISION,
    )

    if model_dir not in sys.path:
        sys.path.insert(0, model_dir)

    from indic_transcribe import IndicTranscribe

    if device is None:
        asr = IndicTranscribe.from_pretrained(model_dir)
    else:
        parameters = inspect.signature(IndicTranscribe.from_pretrained).parameters
        if "device" not in parameters:
            raise PipelineError(
                "This model version chooses its device itself; run with --device auto."
            )
        asr = IndicTranscribe.from_pretrained(model_dir, device=device)

        if not str(asr.device).startswith(device):
            raise PipelineError(f"Model loaded on {asr.device}, not on the requested {device}.")

    logger.info("Indic Transcribe Core loaded on %s", asr.device)
    return asr


def check_audio_decoding(dataset) -> None:
    """Decode the first record before processing starts.

    Errors inside the pipeline reject a clip as ``processing_error``; this
    check stops the run instead if audio cannot be decoded at all, for example
    when torchcodec or FFmpeg is missing or mismatched.
    """
    from .audio import decode_audio

    row = next(iter(dataset), None)
    if row is None:
        raise PipelineError("The dataset stream returned no records.")

    try:
        _, sample_rate, metadata = decode_audio(row)
    except Exception as e:
        raise PipelineError(
            f"Audio decoding failed: {e}. Check that torchcodec matches the installed "
            "PyTorch version (see requirements.txt) and that a shared FFmpeg build "
            "(version 4-8) is installed and on PATH."
        ) from e

    logger.info(
        "Audio decoding check passed (%d Hz, %.2f s)", sample_rate, metadata["duration"]
    )


def check_model_runs(asr, temp_dir: str) -> None:
    """Run LID and ASR once on a short test tone before processing starts.

    Errors inside the pipeline reject a clip as ``processing_error``; this
    check stops the run instead if the model cannot run on this device at all.
    """
    from .asr import transcribe_with_token_confidence

    os.makedirs(temp_dir, exist_ok=True)
    path = os.path.join(temp_dir, "model_check.wav")

    sample_rate = 16000
    t = np.arange(2 * sample_rate) / sample_rate
    sf.write(path, (0.1 * np.sin(2 * np.pi * 440 * t)).astype(np.float32), sample_rate)

    try:
        asr.identify(path)
        transcribe_with_token_confidence(asr, path)
    except Exception as e:
        raise PipelineError(
            f"The model failed to run on {asr.device}: {e}. "
            "Try another device with --device cpu."
        ) from e
    finally:
        if os.path.exists(path):
            os.remove(path)

    logger.info("Model check passed on %s", asr.device)
