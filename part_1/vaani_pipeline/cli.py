"""Command-line entry point.

    python -m vaani_pipeline run      --data-dir data   # all stages
    python -m vaani_pipeline pilot    --data-dir data
    python -m vaani_pipeline batches  --data-dir data   # resumes from checkpoint
    python -m vaani_pipeline manifest --data-dir data
    python -m vaani_pipeline baseline --data-dir data   # baseline manifest

Add ``--device cuda|mps|cpu`` to choose where LID and ASR run.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

from . import config
from .config import PipelinePaths
from .errors import PipelineError

logger = logging.getLogger("vaani_pipeline")


def _paths(args) -> PipelinePaths:
    return PipelinePaths.from_dirs(args.data_dir, args.batch_dir, args.temp_dir)


def _load_dataset_and_model(args, paths: PipelinePaths):
    from .hub import (
        check_audio_decoding,
        check_model_runs,
        load_asr_model,
        load_vaani_dataset,
        log_environment,
        resolve_device,
    )

    log_environment()
    device = resolve_device(args.device)
    dataset = load_vaani_dataset()
    check_audio_decoding(dataset)
    asr = load_asr_model(device)
    check_model_runs(asr, paths.temp_dir)
    return dataset, asr


def cmd_pilot(args):
    from .pilot import run_pilot

    paths = _paths(args)
    dataset, asr = _load_dataset_and_model(args, paths)
    run_pilot(dataset, asr, paths)


def cmd_batches(args):
    from .batches import run_batches

    paths = _paths(args)
    dataset, asr = _load_dataset_and_model(args, paths)
    run_batches(dataset, asr, paths)


def cmd_manifest(args):
    from .hub import load_vaani_dataset
    from .manifest import build_final_manifest

    dataset = load_vaani_dataset()
    build_final_manifest(dataset, _paths(args))


def cmd_baseline(args):
    from .baseline import build_baseline_manifest
    from .hub import load_vaani_dataset_undecoded

    dataset = load_vaani_dataset_undecoded()
    build_baseline_manifest(dataset, _paths(args))


def cmd_run(args):
    from .batches import run_batches
    from .manifest import build_final_manifest
    from .pilot import pilot_exists, run_pilot

    paths = _paths(args)
    dataset, asr = _load_dataset_and_model(args, paths)

    if pilot_exists(paths):
        logger.info("Pilot output found, skipping pilot stage")
    else:
        run_pilot(dataset, asr, paths)

    run_batches(dataset, asr, paths)
    build_final_manifest(dataset, paths)


def build_parser():
    parser = argparse.ArgumentParser(
        prog="vaani_pipeline",
        description="Build clean Maithili text-audio pairs from the Vaani pool.",
    )

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--data-dir",
        default="data",
        help="Output directory. Accepted audio goes to <data-dir>/audio (default: data).",
    )
    common.add_argument(
        "--batch-dir",
        default=None,
        help="Directory for batch CSVs and checkpoint.json (default: <data-dir>/batches).",
    )
    common.add_argument(
        "--temp-dir",
        default=None,
        help="Directory for temporary WAV files (default: <data-dir>/tmp).",
    )
    common.add_argument(
        "--device",
        choices=config.DEVICE_CHOICES,
        default=config.DEFAULT_DEVICE,
        help="Device for LID and ASR (default: auto, CUDA when available).",
    )
    common.add_argument("--log-level", default="INFO")

    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("run", parents=[common], help="Run every stage in order.").set_defaults(func=cmd_run)
    sub.add_parser("pilot", parents=[common], help="Process the first 500 records.").set_defaults(func=cmd_pilot)
    sub.add_parser("batches", parents=[common], help="Process the remaining records in resumable batches.").set_defaults(func=cmd_batches)
    sub.add_parser("manifest", parents=[common], help="Build pipeline_manifest_final.csv.").set_defaults(func=cmd_manifest)
    sub.add_parser(
        "baseline",
        parents=[common],
        help="Build baseline/baseline_pipeline_manifest.csv (no GPU needed).",
    ).set_defaults(func=cmd_baseline)

    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)

    logging.basicConfig(
        level=args.log_level.upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    try:
        args.func(args)
    except PipelineError as e:
        logger.error("%s", e)
        return 1
    except KeyboardInterrupt:
        logger.warning("Stopped. Completed batches and checkpoints are saved; run the same command to resume.")
        return 130

    return 0


def exit_now(code: int) -> None:
    """Flush output and end the process immediately.

    A Vaani stream that was read only partly (the decoding check, the pilot's
    first 500 records, or a stop with Ctrl+C) leaves an open remote file.
    During normal interpreter shutdown the datasets library retries reading
    it and the process never exits. Every output file is written atomically
    and closed before this point, so skipping that shutdown loses nothing.
    """
    logging.shutdown()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


if __name__ == "__main__":
    exit_now(main())
