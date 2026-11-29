"""Stage 2: the rest of the stream, in resumable batches.

Each batch of ``BATCH_SIZE`` records is written as
``batch_XXXX_manifest.csv`` and ``batch_XXXX_audit.csv``, then
``checkpoint.json`` records the last completed source index. A stopped run
continues from the checkpoint when started again.
"""

from __future__ import annotations

import glob
import json
import logging
import os

import pandas as pd
from tqdm.auto import tqdm

from . import config
from .config import PipelinePaths
from .errors import PipelineError, ValidationError
from .records import process_record

logger = logging.getLogger(__name__)


def load_and_verify_pilot(paths: PipelinePaths):
    """Read the pilot outputs and check they cover source indices 0..PILOT_SIZE-1."""
    for path in (paths.pilot_manifest_path, paths.pilot_audit_path):
        if not os.path.exists(path):
            raise PipelineError(f"Pilot output is missing: {path}. Run the pilot stage first.")

    pilot_manifest = pd.read_csv(paths.pilot_manifest_path)
    pilot_audit = pd.read_csv(paths.pilot_audit_path)

    if len(pilot_audit) != config.PILOT_SIZE:
        raise ValidationError(
            f"Pilot audit should contain {config.PILOT_SIZE} records, found {len(pilot_audit)}."
        )
    if pilot_audit["source_index"].max() != config.PILOT_SIZE - 1:
        raise ValidationError(
            "Unexpected pilot source indices: max is "
            f"{pilot_audit['source_index'].max()}, expected {config.PILOT_SIZE - 1}."
        )

    logger.info("Pilot manifest: %d", len(pilot_manifest))
    logger.info("Pilot audit: %d", len(pilot_audit))
    logger.info("Accepted audio directory: %s", paths.audio_dir)
    logger.info("Batch storage: %s", paths.batch_dir)

    return pilot_manifest, pilot_audit


def load_seen_hashes(pilot_manifest, paths: PipelinePaths):
    """Hashes of audio accepted by the pilot and by every saved batch."""
    seen_hashes = set(
        pilot_manifest["audio_sha256"].dropna().astype(str)
    )

    for path in glob.glob(os.path.join(paths.batch_dir, "batch_*_manifest.csv")):
        # Empty manifest means that batch had no accepted clips
        if os.path.getsize(path) == 0:
            logger.info("Skipping empty manifest: %s", os.path.basename(path))
            continue

        try:
            previous_batch = pd.read_csv(path)
        except pd.errors.EmptyDataError:
            logger.info("Skipping empty manifest: %s", os.path.basename(path))
            continue

        if "audio_sha256" in previous_batch.columns:
            seen_hashes.update(
                previous_batch["audio_sha256"]
                .dropna()
                .astype(str)
            )

    logger.info("Previously accepted unique audio hashes: %d", len(seen_hashes))
    return seen_hashes


def load_checkpoint(paths: PipelinePaths):
    """Read the checkpoint, or start right after the pilot."""
    if os.path.exists(paths.checkpoint_path):
        with open(paths.checkpoint_path, "r") as f:
            checkpoint = json.load(f)

        logger.info("Existing checkpoint recovered: %s", checkpoint)

    else:
        checkpoint = {
            "last_completed_source_index": config.PILOT_SIZE - 1,
            "next_batch_number": 1,
        }

        logger.info("Starting after the %d-record pilot.", config.PILOT_SIZE)

    return checkpoint


def save_completed_batch(paths: PipelinePaths, batch_number, manifest_rows, audit_rows):
    manifest_path = paths.batch_manifest_path(batch_number)
    audit_path = paths.batch_audit_path(batch_number)

    manifest_temp = manifest_path + ".tmp"
    audit_temp = audit_path + ".tmp"

    pd.DataFrame(manifest_rows).to_csv(manifest_temp, index=False)
    pd.DataFrame(audit_rows).to_csv(audit_temp, index=False)

    os.replace(manifest_temp, manifest_path)
    os.replace(audit_temp, audit_path)

    logger.info(
        "Saved batch %04d: %d processed, %d accepted",
        batch_number,
        len(audit_rows),
        len(manifest_rows),
    )


def save_checkpoint(paths: PipelinePaths, last_index, next_batch_number):
    new_checkpoint = {
        "last_completed_source_index": int(last_index),
        "next_batch_number": int(next_batch_number),
    }

    temp_path = paths.checkpoint_path + ".tmp"

    with open(temp_path, "w") as f:
        json.dump(new_checkpoint, f, indent=2)

    os.replace(temp_path, paths.checkpoint_path)

    return new_checkpoint


def run_batches(dataset, asr, paths: PipelinePaths):
    """Process every record after the checkpoint, committing each full batch."""
    os.makedirs(paths.batch_dir, exist_ok=True)
    os.makedirs(paths.audio_dir, exist_ok=True)
    os.makedirs(paths.temp_dir, exist_ok=True)

    pilot_manifest, _ = load_and_verify_pilot(paths)
    seen_hashes = load_seen_hashes(pilot_manifest, paths)
    checkpoint = load_checkpoint(paths)

    last_completed = checkpoint["last_completed_source_index"]
    batch_number = checkpoint["next_batch_number"]

    start_index = last_completed + 1

    logger.info("Resuming from source index: %d", start_index)
    logger.info("Next batch: %d", batch_number)

    manifest_buffer = []
    audit_buffer = []

    records_in_batch = 0
    last_processed_index = last_completed

    for source_index, row in enumerate(tqdm(dataset, desc="Processing Vaani")):

        # Skip records already covered by completed batches
        if source_index < start_index:
            continue

        record, manifest_row = process_record(
            row, source_index, seen_hashes, asr, paths
        )

        audit_buffer.append(record)

        if manifest_row is not None:
            manifest_buffer.append(manifest_row)

        records_in_batch += 1
        last_processed_index = source_index

        # Commit once the batch is complete
        if records_in_batch == config.BATCH_SIZE:

            save_completed_batch(
                paths,
                batch_number,
                manifest_buffer,
                audit_buffer,
            )

            checkpoint = save_checkpoint(
                paths,
                last_processed_index,
                batch_number + 1,
            )

            # Prepare next batch
            batch_number += 1
            manifest_buffer = []
            audit_buffer = []
            records_in_batch = 0

    # Save the final partial batch if the dataset ends
    if records_in_batch > 0:

        save_completed_batch(
            paths,
            batch_number,
            manifest_buffer,
            audit_buffer,
        )

        checkpoint = save_checkpoint(
            paths,
            last_processed_index,
            batch_number + 1,
        )

    logger.info("Processing session completed.")
    logger.info("Last completed source index: %s", checkpoint["last_completed_source_index"])
    logger.info("Next batch number: %s", checkpoint["next_batch_number"])

    return checkpoint
