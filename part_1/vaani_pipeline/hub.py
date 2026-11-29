"""Loading the Vaani dataset and the ASR/LID model from the Hugging Face Hub.

Authentication uses the token from the ``HF_TOKEN`` environment variable or
a saved ``huggingface-cli login``.
"""

from __future__ import annotations

import logging
import sys

from . import config
from .errors import PipelineError

logger = logging.getLogger(__name__)


def require_gpu() -> None:
    """Stop unless a CUDA GPU is available."""
    import torch

    logger.info("PyTorch: %s", torch.__version__)
    logger.info("CUDA available: %s", torch.cuda.is_available())

    if not torch.cuda.is_available():
        raise PipelineError("GPU not detected. A CUDA GPU is required for LID and ASR.")

    logger.info("GPU: %s", torch.cuda.get_device_name(0))
    logger.info(
        "GPU memory: %s GB",
        round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2),
    )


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


def load_asr_model():
    """Download Indic Transcribe Core and load it with its bundled code."""
    from huggingface_hub import snapshot_download

    model_dir = snapshot_download(
        config.MODEL_REPO,
        token=True,
        revision=config.MODEL_REVISION,
    )

    if model_dir not in sys.path:
        sys.path.insert(0, model_dir)

    from indic_transcribe import IndicTranscribe

    asr = IndicTranscribe.from_pretrained(model_dir)

    logger.info("Indic Transcribe Core loaded")
    return asr
