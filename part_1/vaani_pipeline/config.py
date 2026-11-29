"""Fixed settings and file layout of the Part 1 data pipeline.

Every value in this module affects which clips are accepted or how the
manifests are written. Changing any of them changes the output.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

# ---------------------------------------------------------------------------
# Data source
# ---------------------------------------------------------------------------

DATASET_NAME = "ARTPARK-IISc/Vaani"
DATASET_CONFIG = "Maithili"
DATASET_SPLIT = "train"
# Revision required by the problem statement. Source indices are positions in
# the streaming order of this revision.
DATASET_REVISION = "9e6ed4f94f7060e633cbc500480623ae7521522c"

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

MODEL_REPO = "bodhan-ai/indic-transcribe-core"
# Commit of the model repository (latest commit, dated 2026-09-17).
MODEL_REVISION: Optional[str] = "e083ab7dfeeddcb5c0b4a2d7df53f53e7b0f1537"

# Device for LID and ASR. "auto" lets the model library choose (CUDA when
# available). Results can differ slightly between devices and GPU models.
DEVICE_CHOICES = ("auto", "cuda", "mps", "cpu")
DEFAULT_DEVICE = "auto"

ASR_LANGUAGE = "mai"
ASR_ITN = True
ASR_ROMANIZED = False
MAX_NEW_TOKENS = 512

# ---------------------------------------------------------------------------
# Run layout
# ---------------------------------------------------------------------------

PILOT_SIZE = 500
BATCH_SIZE = 500

# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------

MIN_DURATION = 5.0
MAX_DURATION = 30.0
MAX_CLIPPING_RATIO = 0.0001
MAX_SILENCE_RATIO = 0.05

EXPECTED_LANGUAGE = "mai"
MIN_LID_CONFIDENCE = 0.85
MIN_TOKEN_CONFIDENCE = 0.85
MAX_REPETITION_RATIO = 0.50

# ---------------------------------------------------------------------------
# Manifest format
# ---------------------------------------------------------------------------

MANIFEST_COLUMNS = [
    "pair_id",
    "transcript",
    "audio_path",
    "audio_sha256",
]

SHA256_PATTERN = r"[0-9a-f]{64}"

# ---------------------------------------------------------------------------
# Baseline manifest (problem statement, Part 1, "The dataset freeze")
# ---------------------------------------------------------------------------

# Transcripts containing any of these, in any letter case, are dropped.
BASELINE_DROP_MARKERS = ("[unintelligible]", "[inaudible]", "<unknown_segment>")

# Save progress every this many source records.
BASELINE_CHECKPOINT_EVERY = 1000


@dataclass(frozen=True)
class PipelinePaths:
    """Locations of every file the pipeline reads or writes.

    ``base_dir`` is stored as an absolute path. Accepted audio is saved under
    ``base_dir/audio`` and the final manifest stores paths relative to
    ``base_dir`` (``audio/<pair_id>.wav``).
    """

    base_dir: str
    batch_dir: str
    temp_dir: str

    @classmethod
    def from_dirs(
        cls,
        data_dir: str,
        batch_dir: Optional[str] = None,
        temp_dir: Optional[str] = None,
    ) -> "PipelinePaths":
        base = os.path.abspath(data_dir)
        return cls(
            base_dir=base,
            batch_dir=os.path.abspath(batch_dir) if batch_dir else os.path.join(base, "batches"),
            temp_dir=os.path.abspath(temp_dir) if temp_dir else os.path.join(base, "tmp"),
        )

    @property
    def audio_dir(self) -> str:
        return os.path.join(self.base_dir, "audio")

    @property
    def pilot_manifest_path(self) -> str:
        return os.path.join(self.base_dir, "pilot_manifest.csv")

    @property
    def pilot_audit_path(self) -> str:
        return os.path.join(self.base_dir, "pilot_audit.csv")

    @property
    def checkpoint_path(self) -> str:
        return os.path.join(self.batch_dir, "checkpoint.json")

    @property
    def expanded_manifest_path(self) -> str:
        return os.path.join(self.base_dir, "pipeline_manifest_expanded.csv")

    @property
    def excluded_manifest_path(self) -> str:
        return os.path.join(self.base_dir, "excluded_existing_transcripts.csv")

    @property
    def relative_manifest_path(self) -> str:
        return os.path.join(self.base_dir, "pipeline_manifest_relative_paths.csv")

    @property
    def final_manifest_path(self) -> str:
        return os.path.join(self.base_dir, "pipeline_manifest_final.csv")

    def batch_manifest_path(self, batch_number: int) -> str:
        return os.path.join(self.batch_dir, f"batch_{batch_number:04d}_manifest.csv")

    def batch_audit_path(self, batch_number: int) -> str:
        return os.path.join(self.batch_dir, f"batch_{batch_number:04d}_audit.csv")

    def temp_audio_path(self, source_index: int) -> str:
        return os.path.join(self.temp_dir, f"pilot_source_{source_index}.wav")

    # Baseline outputs live in their own directory so their audio never mixes
    # with the pipeline's. Paths in the baseline manifest are relative to it.

    @property
    def baseline_dir(self) -> str:
        return os.path.join(self.base_dir, "baseline")

    @property
    def baseline_audio_dir(self) -> str:
        return os.path.join(self.baseline_dir, "audio")

    @property
    def baseline_rows_path(self) -> str:
        return os.path.join(self.baseline_dir, "baseline_rows.csv")

    @property
    def baseline_checkpoint_path(self) -> str:
        return os.path.join(self.baseline_dir, "baseline_checkpoint.json")

    @property
    def baseline_manifest_path(self) -> str:
        return os.path.join(self.baseline_dir, "baseline_pipeline_manifest.csv")
