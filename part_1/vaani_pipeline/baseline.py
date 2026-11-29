"""Baseline manifest: the pool's existing transcripts, cleaned by fixed rules.

Built as the problem statement specifies (Part 1, "The dataset freeze"):

1. Start with every pool clip marked ``isTranscriptionAvailable = yes`` that
   has a non-empty transcript.
2. Drop clips whose transcript contains [unintelligible], [inaudible] or
   <UNKNOWN_SEGMENT>, in any letter case.
3. In the rest, delete every other tag in angle or square brackets, keeping
   the words between paired tags.
4. Delete any text in curly braces.
5. Delete "--", then collapse whitespace and drop transcripts left empty.
6. Keep each remaining clip once, with its original audio.

Audio is saved byte for byte as stored in Vaani, and hashed as stored.
``pair_id`` is ``mai_`` plus the first 16 hex characters of that hash, and
rows are sorted by ``pair_id``.

Writes ``baseline/baseline_pipeline_manifest.csv`` and ``baseline/audio/``.
The pass is resumable: progress is saved every ``BASELINE_CHECKPOINT_EVERY``
source records.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re

import pandas as pd
from tqdm.auto import tqdm

from . import config
from .config import PipelinePaths
from .errors import PipelineError, ValidationError
from .io_utils import atomic_to_csv, file_sha256

logger = logging.getLogger(__name__)

ANGLE_TAG = re.compile(r"<[^<>]*>")
SQUARE_TAG = re.compile(r"\[[^\[\]]*\]")
CURLY_TEXT = re.compile(r"\{[^{}]*\}")

# The progress file has the manifest's columns only. Rows are appended in
# stream order, so the first row for each hash is its first occurrence.
ROW_COLUMNS = config.MANIFEST_COLUMNS


def has_transcript_flag(row) -> bool:
    flag = str(row.get("isTranscriptionAvailable", "")).strip().lower()
    return flag == "yes"


def clean_transcript(text):
    """Apply steps 2–5. Returns the cleaned transcript, or None to drop the clip."""
    if text is None:
        return None

    text = str(text)

    if not text.strip():
        return None

    lowered = text.lower()
    if any(marker in lowered for marker in config.BASELINE_DROP_MARKERS):
        return None

    text = ANGLE_TAG.sub("", text)
    text = SQUARE_TAG.sub("", text)
    text = CURLY_TEXT.sub("", text)
    text = text.replace("--", "")
    text = " ".join(text.split())

    return text or None


def original_audio_bytes(audio) -> bytes:
    """The clip's audio exactly as stored in the dataset."""
    data = audio.get("bytes") if isinstance(audio, dict) else None

    if data is None:
        path = audio.get("path") if isinstance(audio, dict) else None
        if not path or not os.path.isfile(path):
            raise PipelineError("Audio has neither bytes nor a readable file path.")
        with open(path, "rb") as f:
            data = f.read()

    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValidationError("Audio is not a WAV file; it cannot be saved as .wav unchanged.")

    return data


def save_audio(data: bytes, path: str) -> None:
    if os.path.exists(path):
        return
    temp_path = path + ".tmp"
    with open(temp_path, "wb") as f:
        f.write(data)
    os.replace(temp_path, path)


# ---------------------------------------------------------------------------
# Progress
# ---------------------------------------------------------------------------

def load_progress(paths: PipelinePaths):
    if not os.path.exists(paths.baseline_checkpoint_path):
        return -1, []

    with open(paths.baseline_checkpoint_path) as f:
        checkpoint = json.load(f)

    rows = []
    if os.path.exists(paths.baseline_rows_path):
        saved = pd.read_csv(paths.baseline_rows_path, dtype=str, keep_default_na=False)
        if list(saved.columns) != ROW_COLUMNS:
            raise ValidationError(
                f"{paths.baseline_rows_path} has columns {list(saved.columns)}, expected {ROW_COLUMNS}."
            )
        rows = saved.to_dict("records")

    expected = checkpoint["kept_rows"]
    if len(rows) != expected:
        raise ValidationError(
            f"{paths.baseline_rows_path} has {len(rows)} rows but the checkpoint expects {expected}."
        )

    logger.info("Resuming baseline after source index %d (%d clips kept so far)",
                checkpoint["last_completed_source_index"], len(rows))
    return checkpoint["last_completed_source_index"], rows


def save_progress(paths: PipelinePaths, last_index: int, rows) -> None:
    atomic_to_csv(pd.DataFrame(rows, columns=ROW_COLUMNS), paths.baseline_rows_path, index=False)

    temp_path = paths.baseline_checkpoint_path + ".tmp"
    with open(temp_path, "w") as f:
        json.dump({"last_completed_source_index": int(last_index), "kept_rows": len(rows)}, f, indent=2)
    os.replace(temp_path, paths.baseline_checkpoint_path)


# ---------------------------------------------------------------------------
# Stage
# ---------------------------------------------------------------------------

def collect_baseline_rows(dataset, paths: PipelinePaths):
    """Stream the pool and keep every clip that survives steps 1–5."""
    os.makedirs(paths.baseline_audio_dir, exist_ok=True)

    last_completed, rows = load_progress(paths)

    stats = {"flagged": 0, "kept": 0}
    last_index = last_completed

    for source_index, row in enumerate(tqdm(dataset, desc="Baseline")):
        if source_index <= last_completed:
            continue

        if has_transcript_flag(row):
            stats["flagged"] += 1
            transcript = clean_transcript(row.get("transcript"))

            if transcript is not None:
                data = original_audio_bytes(row["audio"])
                audio_hash = hashlib.sha256(data).hexdigest()
                pair_id = "mai_" + audio_hash[:16]

                save_audio(data, os.path.join(paths.baseline_audio_dir, pair_id + ".wav"))

                rows.append({
                    "pair_id": pair_id,
                    "transcript": transcript,
                    "audio_path": "audio/" + pair_id + ".wav",
                    "audio_sha256": audio_hash,
                })
                stats["kept"] += 1

        last_index = source_index

        if (source_index + 1) % config.BASELINE_CHECKPOINT_EVERY == 0:
            save_progress(paths, last_index, rows)

    save_progress(paths, last_index, rows)

    logger.info("Records scanned this session up to source index %d", last_index)
    logger.info("Flagged with a transcript this session: %d, kept: %d", stats["flagged"], stats["kept"])
    return rows


def write_baseline_manifest(rows, paths: PipelinePaths) -> str:
    """Step 6 and the manifest format: one row per audio, sorted by pair_id."""
    df = pd.DataFrame(rows, columns=ROW_COLUMNS)

    before = len(df)
    df = df.drop_duplicates(subset="audio_sha256", keep="first")
    logger.info("Clips kept: %d; repeated audio removed: %d; unique clips: %d",
                before, before - len(df), len(df))

    if not df["pair_id"].is_unique:
        raise ValidationError("Two different audio hashes share the same 16-character pair_id.")

    for rel_path in df["audio_path"]:
        full_path = os.path.join(paths.baseline_dir, rel_path)
        if not os.path.isfile(full_path):
            raise ValidationError(f"Baseline audio file is missing: {rel_path}")

    manifest = (
        df.sort_values("pair_id", kind="mergesort")[config.MANIFEST_COLUMNS]
        .reset_index(drop=True)
    )

    if manifest["transcript"].str.strip().eq("").any():
        raise ValidationError("Baseline manifest has empty transcripts.")
    if not manifest["pair_id"].is_monotonic_increasing:
        raise ValidationError("Baseline manifest is not sorted by pair_id.")

    atomic_to_csv(manifest, paths.baseline_manifest_path, index=False)

    digest = file_sha256(paths.baseline_manifest_path)
    logger.info("Baseline rows: %d", len(manifest))
    logger.info("Saved to: %s", paths.baseline_manifest_path)
    logger.info("SHA-256: %s", digest)
    return digest


def verify_baseline_audio(paths: PipelinePaths) -> None:
    """Check each saved file's SHA-256 against the manifest."""
    manifest = pd.read_csv(paths.baseline_manifest_path, dtype=str, keep_default_na=False)
    for rel_path, digest in zip(manifest["audio_path"], manifest["audio_sha256"]):
        if file_sha256(os.path.join(paths.baseline_dir, rel_path)) != digest:
            raise ValidationError(f"Audio file does not match its hash: {rel_path}")
    logger.info("All %d baseline audio files match their hashes", len(manifest))


def build_baseline_manifest(dataset, paths: PipelinePaths, verify_audio: bool = True) -> str:
    rows = collect_baseline_rows(dataset, paths)
    digest = write_baseline_manifest(rows, paths)
    if verify_audio:
        verify_baseline_audio(paths)
    return digest
