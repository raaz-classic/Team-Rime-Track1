"""Stage 1: the first ``PILOT_SIZE`` records of the stream.

Writes ``pilot_manifest.csv`` and ``pilot_audit.csv``. The batch stage
continues from the record after the pilot.
"""

from __future__ import annotations

import logging
import os

import pandas as pd
from tqdm.auto import tqdm

from . import config
from .config import PipelinePaths
from .errors import PipelineError
from .io_utils import atomic_to_csv
from .records import process_record

logger = logging.getLogger(__name__)


def pilot_exists(paths: PipelinePaths) -> bool:
    return os.path.exists(paths.pilot_manifest_path) and os.path.exists(paths.pilot_audit_path)


def run_pilot(dataset, asr, paths: PipelinePaths):
    """Process source indices ``0 .. PILOT_SIZE - 1`` with an empty hash set."""
    if os.path.exists(paths.pilot_manifest_path) or os.path.exists(paths.pilot_audit_path):
        raise PipelineError(
            "Pilot output already exists and will not be overwritten: "
            f"{paths.pilot_manifest_path}, {paths.pilot_audit_path}"
        )

    os.makedirs(paths.audio_dir, exist_ok=True)
    os.makedirs(paths.temp_dir, exist_ok=True)

    seen_hashes = set()

    audit_rows = []
    manifest_rows = []

    for source_index, row in enumerate(
        tqdm(dataset, total=config.PILOT_SIZE, desc="Pilot")
    ):
        if source_index >= config.PILOT_SIZE:
            break

        audit_record, manifest_record = process_record(
            row,
            source_index,
            seen_hashes,
            asr,
            paths,
        )

        audit_rows.append(audit_record)

        if manifest_record is not None:
            manifest_rows.append(manifest_record)

    atomic_to_csv(
        pd.DataFrame(manifest_rows, columns=config.MANIFEST_COLUMNS),
        paths.pilot_manifest_path,
        index=False,
    )
    atomic_to_csv(
        pd.DataFrame(audit_rows),
        paths.pilot_audit_path,
        index=False,
    )

    logger.info(
        "Pilot complete: %d processed, %d accepted, %d rejected",
        len(audit_rows),
        len(manifest_rows),
        len(audit_rows) - len(manifest_rows),
    )
