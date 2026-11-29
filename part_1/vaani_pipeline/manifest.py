"""Stage 3: build the final pipeline manifest from the pilot and batch outputs.

Steps, in order:

1. Combine the pilot manifest and every non-empty batch manifest.
2. Scan the dataset for records that already have a Vaani transcript.
3. Collect the audio hashes recorded in the audits for those source indices
   and remove every manifest row with one of those hashes.
   Writes ``pipeline_manifest_expanded.csv`` and
   ``excluded_existing_transcripts.csv``.
4. Check every audio file and make ``audio_path`` relative to the data
   directory. Writes ``pipeline_manifest_relative_paths.csv``.
5. Drop duplicate hashes and sort by ``audio_sha256``.
   Writes ``pipeline_manifest_final.csv``.
"""

from __future__ import annotations

import glob
import logging
import os
from pathlib import Path

import pandas as pd

from . import config
from .config import PipelinePaths
from .errors import PipelineError, ValidationError
from .io_utils import file_sha256

logger = logging.getLogger(__name__)


def _require(condition, message):
    if not condition:
        raise ValidationError(message)


# ---------------------------------------------------------------------------
# 1. Combine accepted rows
# ---------------------------------------------------------------------------

def load_batch_manifests(paths: PipelinePaths):
    """Concatenate every non-empty batch manifest, in file-name order."""
    batch_files = sorted(
        glob.glob(os.path.join(paths.batch_dir, "*_manifest.csv"))
    )

    valid_batches = []
    skipped_batches = []
    failed_batches = []

    for file in batch_files:
        try:
            # Skip files that contain absolutely no bytes
            if os.path.getsize(file) == 0:
                skipped_batches.append(file)
                continue

            df = pd.read_csv(file)

            # Skip files with headers but no accepted records
            if df.empty:
                skipped_batches.append(file)
                continue

            valid_batches.append(df)

        except pd.errors.EmptyDataError:
            skipped_batches.append(file)

        except Exception as e:
            failed_batches.append((file, str(e)))

    logger.info("Valid batches: %d", len(valid_batches))
    logger.info("Skipped empty batches: %d", len(skipped_batches))
    logger.info("Failed batches: %d", len(failed_batches))

    for file, error in failed_batches:
        logger.error("Could not read %s: %s", file, error)

    if not valid_batches:
        raise PipelineError(f"No valid batch data found in {paths.batch_dir}.")

    batch_df = pd.concat(valid_batches, ignore_index=True)
    logger.info("Total batch rows: %d", len(batch_df))

    return batch_df


def load_pilot_manifest(paths: PipelinePaths):
    if not os.path.exists(paths.pilot_manifest_path):
        raise PipelineError(f"Pilot manifest is missing: {paths.pilot_manifest_path}")

    pilot_df = pd.read_csv(paths.pilot_manifest_path)
    logger.info("Pilot rows: %d", len(pilot_df))
    return pilot_df


# ---------------------------------------------------------------------------
# 2. Records that already have a Vaani transcript
# ---------------------------------------------------------------------------

def scan_existing_transcripts(dataset):
    """Source indices whose ``isTranscriptionAvailable`` flag is "yes".

    Uses the same streaming order as the processing stages.
    Returns ``(indices, total_scanned)``.
    """
    existing_transcript_indices = set()

    total_scanned = 0

    for source_index, row in enumerate(dataset):

        flag = str(
            row.get("isTranscriptionAvailable", "")
        ).strip().lower()

        if flag == "yes":
            existing_transcript_indices.add(source_index)

        total_scanned += 1

        if total_scanned % 10000 == 0:
            logger.info(
                "Scanned %s records | Existing transcripts found: %s",
                f"{total_scanned:,}",
                f"{len(existing_transcript_indices):,}",
            )

    logger.info("Full dataset scan complete")
    logger.info("Total records scanned: %d", total_scanned)
    logger.info("Records with existing transcripts: %d", len(existing_transcript_indices))

    return existing_transcript_indices, total_scanned


# ---------------------------------------------------------------------------
# 3. Remove audio from already-transcribed records
# ---------------------------------------------------------------------------

def load_all_audits(paths: PipelinePaths):
    """Concatenate the pilot audit and every non-empty batch audit."""
    audit_files = [paths.pilot_audit_path]

    audit_files += sorted(
        glob.glob(os.path.join(paths.batch_dir, "*_audit.csv"))
    )

    audit_dfs = []

    for file in audit_files:

        if not os.path.exists(file) or os.path.getsize(file) == 0:
            continue

        try:
            df = pd.read_csv(file)

            if not df.empty:
                audit_dfs.append(df)

        except pd.errors.EmptyDataError:
            continue

    if not audit_dfs:
        raise PipelineError("No audit data found.")

    all_audits = pd.concat(
        audit_dfs,
        ignore_index=True,
    )

    _require("source_index" in all_audits.columns, "Audit files have no source_index column.")
    _require("audio_sha256" in all_audits.columns, "Audit files have no audio_sha256 column.")

    # Normalize source indices
    all_audits["source_index"] = pd.to_numeric(
        all_audits["source_index"],
        errors="coerce",
    )

    logger.info("Audit files read: %d", len(audit_dfs))
    logger.info("Total audit records: %d", len(all_audits))

    return all_audits


def collect_affected_hashes(all_audits, existing_transcript_indices):
    """Hashes of every audited record at an already-transcribed source index."""
    affected_rows = all_audits[
        all_audits["source_index"].isin(
            existing_transcript_indices
        )
    ].copy()

    affected_hashes = set(
        affected_rows["audio_sha256"]
        .dropna()
        .astype(str)
        .str.strip()
        .str.lower()
    )

    logger.info("Matching audit records: %d", len(affected_rows))
    logger.info("Unique affected hashes: %d", len(affected_hashes))

    return affected_hashes


def exclude_existing_transcripts(pilot_df, batch_df, affected_hashes, paths: PipelinePaths):
    """Write the manifest without affected hashes, and the removed rows."""
    # Combine pilot and batch manifests
    all_manifests = pd.concat(
        [pilot_df, batch_df],
        ignore_index=True,
    )

    source_manifest = all_manifests[
        config.MANIFEST_COLUMNS
    ].copy()

    # Normalize hashes
    source_manifest["audio_sha256"] = (
        source_manifest["audio_sha256"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    # Separate rows to remove and retain
    rows_to_remove = source_manifest[
        source_manifest["audio_sha256"].isin(affected_hashes)
    ].copy()

    corrected_manifest = source_manifest[
        ~source_manifest["audio_sha256"].isin(affected_hashes)
    ].copy()

    logger.info("Original combined rows: %d", len(source_manifest))
    logger.info("Rows removed: %d", len(rows_to_remove))
    logger.info("Rows remaining: %d", len(corrected_manifest))

    _require(
        len(source_manifest) == len(rows_to_remove) + len(corrected_manifest),
        "Removed and remaining rows do not add up to the combined manifest.",
    )
    _require(
        not corrected_manifest["audio_sha256"].isin(affected_hashes).any(),
        "Affected hashes remain in the manifest after exclusion.",
    )

    corrected_manifest.to_csv(
        paths.expanded_manifest_path,
        index=False,
    )

    rows_to_remove.to_csv(
        paths.excluded_manifest_path,
        index=False,
    )

    logger.info("Saved expanded manifest: %s", paths.expanded_manifest_path)
    logger.info("Saved exclusions: %s", paths.excluded_manifest_path)

    # Verify saved manifest
    check_df = pd.read_csv(paths.expanded_manifest_path)

    _require(
        len(check_df) == len(corrected_manifest),
        f"Saved expanded manifest has {len(check_df)} rows, expected {len(corrected_manifest)}.",
    )

    logger.info("Saved manifest verified: %d rows", len(check_df))


# ---------------------------------------------------------------------------
# 4. Relative audio paths
# ---------------------------------------------------------------------------

def convert_to_relative_paths(paths: PipelinePaths):
    """Check each audio file and rewrite ``audio_path`` relative to the data directory."""
    manifest_df = pd.read_csv(paths.expanded_manifest_path)

    base_root = Path(paths.base_dir).resolve()

    relative_paths = []
    missing_files = []
    outside_root = []

    for raw_path in manifest_df["audio_path"]:

        audio_path = Path(str(raw_path))

        if not audio_path.is_absolute():
            absolute_path = (base_root / audio_path).resolve()
        else:
            absolute_path = audio_path.resolve()

        # Check whether the audio exists
        if not absolute_path.exists():
            missing_files.append(str(absolute_path))

        # Ensure audio is inside the data directory
        try:
            relative_path = absolute_path.relative_to(base_root)
            relative_paths.append(relative_path.as_posix())

        except ValueError:
            outside_root.append(str(absolute_path))
            relative_paths.append(None)

    logger.info("Total manifest rows: %d", len(manifest_df))
    logger.info("Missing audio files: %d", len(missing_files))
    logger.info("Paths outside the data directory: %d", len(outside_root))

    _require(
        len(missing_files) == 0,
        f"{len(missing_files)} audio files are missing, for example: {missing_files[:5]}",
    )
    _require(
        len(outside_root) == 0,
        f"{len(outside_root)} audio paths are outside the data directory, for example: {outside_root[:5]}",
    )

    # Replace paths only after validation
    manifest_df["audio_path"] = relative_paths

    manifest_df.to_csv(paths.relative_manifest_path, index=False)

    # Read back and verify
    check_df = pd.read_csv(paths.relative_manifest_path)

    _require(len(check_df) == len(manifest_df), "Relative-path manifest row count changed on save.")
    _require(not check_df["audio_path"].isna().any(), "Relative-path manifest has empty audio paths.")

    logger.info("Relative path conversion successful: %s", paths.relative_manifest_path)


# ---------------------------------------------------------------------------
# 5. Deduplicate and sort
# ---------------------------------------------------------------------------

def finalize_manifest(paths: PipelinePaths):
    """Drop duplicate hashes, sort by hash and write the final manifest."""
    manifest_df = pd.read_csv(paths.relative_manifest_path)

    logger.info("Rows before deduplication: %d", len(manifest_df))

    # Normalize hashes
    manifest_df["audio_sha256"] = (
        manifest_df["audio_sha256"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    missing_hashes = manifest_df["audio_sha256"].isna().sum()
    _require(missing_hashes == 0, f"Found {missing_hashes} missing hashes.")

    # Remove duplicate hashes, retaining the first occurrence
    deduplicated_df = manifest_df.drop_duplicates(
        subset="audio_sha256",
        keep="first",
    ).copy()

    logger.info("Duplicate rows removed: %d", len(manifest_df) - len(deduplicated_df))
    logger.info("Rows after deduplication: %d", len(deduplicated_df))

    # Sort hashes in ascending order
    final_manifest = deduplicated_df.sort_values(
        by="audio_sha256",
        ascending=True,
    ).reset_index(drop=True)

    final_manifest.to_csv(
        paths.final_manifest_path,
        index=False,
    )

    # Read back and verify
    check_df = pd.read_csv(paths.final_manifest_path)

    _require(check_df["audio_sha256"].is_unique, "Final manifest has duplicate hashes.")
    _require(check_df["audio_sha256"].is_monotonic_increasing, "Final manifest is not sorted by hash.")
    _require(len(check_df) == len(final_manifest), "Final manifest row count changed on save.")
    _require(not check_df["audio_path"].isna().any(), "Final manifest has empty audio paths.")

    digest = file_sha256(paths.final_manifest_path)

    logger.info("Final rows: %d", len(check_df))
    logger.info("Unique hashes: %d", check_df["audio_sha256"].nunique())
    logger.info("Saved to: %s", paths.final_manifest_path)
    logger.info("SHA-256: %s", digest)

    return digest


# ---------------------------------------------------------------------------
# Stage entry point
# ---------------------------------------------------------------------------

def build_final_manifest(dataset, paths: PipelinePaths):
    batch_df = load_batch_manifests(paths)
    pilot_df = load_pilot_manifest(paths)

    existing_transcript_indices, _ = scan_existing_transcripts(dataset)

    all_audits = load_all_audits(paths)
    affected_hashes = collect_affected_hashes(all_audits, existing_transcript_indices)

    exclude_existing_transcripts(pilot_df, batch_df, affected_hashes, paths)
    convert_to_relative_paths(paths)
    return finalize_manifest(paths)
