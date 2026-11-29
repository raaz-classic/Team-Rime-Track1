#!/usr/bin/env python3
"""
Inference script for AI4Bharat IndicConformer Maithili STT model.
Supports input .wav files via CLI args, directory, or text list, with both RNN-T and CTC decoders.

Usage examples:
    # 1. Single file:
    python NeMo/indic_scripts/inference_maithili.py --wav sample.wav

    # 2. Multiple files with RNN-T decoder (default, most accurate):
    python NeMo/indic_scripts/inference_maithili.py --wav audio1.wav audio2.wav

    # 3. Directory of WAV files with CTC decoder (faster):
    python NeMo/indic_scripts/inference_maithili.py --wav-dir ./wavs/ --decoder ctc

    # 4. Compare both RNN-T and CTC outputs and save to CSV:
    python NeMo/indic_scripts/inference_maithili.py --wav sample.wav --decoder both --output-file results.csv
"""

import os
import sys
import ctypes

# Preload Conda's libstdc++.so.6 globally to satisfy GLIBCXX_3.4.30 for llvmlite/numba
# sys.prefix is the env of the interpreter running this script, even when it is
# launched by absolute path without `conda activate` (CONDA_PREFIX may then point
# at a different env).
conda_prefix = sys.prefix
conda_lib = os.path.join(conda_prefix, "lib")
libstdcxx_path = os.path.join(conda_lib, "libstdc++.so.6")
if os.path.isfile(libstdcxx_path):
    try:
        ctypes.CDLL(libstdcxx_path, mode=ctypes.RTLD_GLOBAL)
    except Exception:
        pass

# Compatibility shims for newer pyarrow and pytorch_lightning versions
try:
    import pyarrow as pa
    if not hasattr(pa, "PyExtensionType"):
        pa.PyExtensionType = pa.ExtensionType
except ImportError:
    pass

try:
    import pytorch_lightning.loggers as pl_loggers
    if not hasattr(pl_loggers, "NeptuneLogger"):
        class DummyNeptuneLogger:
            pass
        pl_loggers.NeptuneLogger = DummyNeptuneLogger
except ImportError:
    pass

import argparse
import csv
import glob
import json
import shutil
import subprocess
import tempfile
import wave
import torch
import nemo.collections.asr as nemo_asr


DEFAULT_MODEL_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "models", "indicconformer_stt_mai_hybrid_rnnt_large.nemo")
)


def ensure_16k_mono(wav_path: str, temp_dir: str) -> str:
    """Check sample rate and channels; resample to 16kHz mono WAV if necessary."""
    try:
        with wave.open(wav_path, "rb") as wf:
            channels = wf.getnchannels()
            sample_rate = wf.getframerate()
            if channels == 1 and sample_rate == 16000:
                return wav_path
    except Exception:
        pass

    # Needs conversion / resampling via ffmpeg
    if shutil.which("ffmpeg"):
        converted_path = os.path.join(temp_dir, f"resampled_{os.path.basename(wav_path)}")
        cmd = [
            "ffmpeg", "-y", "-i", wav_path,
            "-ac", "1", "-ar", "16000",
            "-loglevel", "error",
            converted_path,
        ]
        res = subprocess.run(cmd)
        if res.returncode == 0 and os.path.exists(converted_path):
            return converted_path

    # Fallback to original
    return wav_path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run ASR inference using IndicConformer Maithili STT model."
    )
    parser.add_argument(
        "--wav",
        type=str,
        nargs="+",
        default=None,
        help="One or more paths to .wav audio files.",
    )
    parser.add_argument(
        "--wav-dir",
        type=str,
        default=None,
        help="Directory containing .wav audio files to transcribe.",
    )
    parser.add_argument(
        "--file-list",
        type=str,
        default=None,
        help="Path to a text file containing one audio filepath per line.",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=DEFAULT_MODEL_PATH,
        help=f"Path to the .nemo model checkpoint (default: {DEFAULT_MODEL_PATH})",
    )
    parser.add_argument(
        "--lang-id",
        type=str,
        default="mai",
        help="Language ID for IndicConformer (default: 'mai' for Maithili)",
    )
    parser.add_argument(
        "--decoder",
        type=str,
        choices=["rnnt", "ctc", "both"],
        default="rnnt",
        help="Decoder to use: 'rnnt' (higher accuracy), 'ctc' (faster), or 'both' (default: rnnt)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Inference batch size (default: 1)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use ('cuda' or 'cpu'). Default: auto-detect.",
    )
    parser.add_argument(
        "--output-file",
        "-o",
        type=str,
        default=None,
        help="Optional path to save transcriptions (.csv, .json, or .txt).",
    )
    return parser.parse_args()


def load_model(model_path: str, device: torch.device):
    """Restore ASR model checkpoint onto the target device."""
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Model file not found at: {model_path}")

    print(f"Loading IndicConformer model from: {model_path} ...")
    try:
        model = nemo_asr.models.ASRModel.restore_from(restore_path=model_path, map_location=device)
    except Exception as e:
        print(f"ASRModel restore failed ({e}), falling back to EncDecCTCModel...")
        model = nemo_asr.models.EncDecCTCModel.restore_from(restore_path=model_path, map_location=device)

    model.eval()
    model = model.to(device)
    print(f"Model loaded successfully onto {device}!")
    return model


def run_transcription(model, audio_files: list, decoder: str, lang_id: str, batch_size: int) -> list:
    """Run transcription using specified decoder ('rnnt' or 'ctc')."""
    model.cur_decoder = decoder
    results = model.transcribe(
        audio_files,
        batch_size=batch_size,
        logprobs=False,
        language_id=lang_id,
    )
    # NeMo hybrid models can return a tuple (hypotheses, timestamps) or list
    if isinstance(results, tuple):
        results = results[0]
    return [r.strip() if isinstance(r, str) else str(r) for r in results]


def main():
    args = parse_args()

    # Collect audio files
    audio_paths = []
    if args.wav:
        audio_paths.extend(args.wav)
    if args.wav_dir:
        found = sorted(glob.glob(os.path.join(args.wav_dir, "*.wav")))
        if not found:
            print(f"Warning: No .wav files found in directory: {args.wav_dir}", file=sys.stderr)
        audio_paths.extend(found)
    if args.file_list:
        if os.path.isfile(args.file_list):
            with open(args.file_list, "r", encoding="utf-8") as f:
                paths = [line.strip() for line in f if line.strip() and not line.startswith("#")]
                audio_paths.extend(paths)
        else:
            print(f"Error: File list not found: {args.file_list}", file=sys.stderr)
            sys.exit(1)

    # If no files passed via CLI, prompt interactively
    if not audio_paths:
        try:
            user_input = input("Enter path to audio .wav file: ").strip()
            if user_input:
                audio_paths.append(user_input)
            else:
                print("No audio path provided. Exiting.")
                sys.exit(0)
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            sys.exit(0)

    # Validate audio files
    valid_audios = []
    for p in audio_paths:
        ap = os.path.abspath(p)
        if os.path.isfile(ap):
            valid_audios.append(ap)
        else:
            print(f"Warning: File does not exist, skipping: {p}", file=sys.stderr)

    if not valid_audios:
        print("Error: No valid audio files to transcribe.", file=sys.stderr)
        sys.exit(1)

    # Device selection
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model
    model = load_model(args.model_path, device)

    # Preprocessing (ensure 16kHz mono)
    with tempfile.TemporaryDirectory() as tmp_dir:
        infer_ready_files = [ensure_16k_mono(f, tmp_dir) for f in valid_audios]

        outputs = []
        if args.decoder in ("rnnt", "both"):
            print("\n[Decoding with RNN-T]...")
            rnnt_texts = run_transcription(model, infer_ready_files, "rnnt", args.lang_id, args.batch_size)
        else:
            rnnt_texts = [None] * len(valid_audios)

        if args.decoder in ("ctc", "both"):
            print("\n[Decoding with CTC]...")
            ctc_texts = run_transcription(model, infer_ready_files, "ctc", args.lang_id, args.batch_size)
        else:
            ctc_texts = [None] * len(valid_audios)

        # Assemble and print outputs
        print("\n" + "=" * 70)
        print("TRANSCRIPTION RESULTS")
        print("=" * 70)
        for idx, orig_path in enumerate(valid_audios):
            filename = os.path.basename(orig_path)
            row = {"file": filename, "path": orig_path}
            print(f"[{idx + 1}/{len(valid_audios)}] File: {filename}")

            if rnnt_texts[idx] is not None:
                print(f"  RNN-T : {rnnt_texts[idx]}")
                row["transcript_rnnt"] = rnnt_texts[idx]
            if ctc_texts[idx] is not None:
                print(f"  CTC   : {ctc_texts[idx]}")
                row["transcript_ctc"] = ctc_texts[idx]
            print("-" * 70)
            outputs.append(row)

    # Save to file if requested
    if args.output_file:
        out_path = os.path.abspath(args.output_file)
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        if out_path.endswith(".json"):
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(outputs, f, ensure_ascii=False, indent=2)
        elif out_path.endswith(".csv"):
            keys = ["file", "path"]
            if args.decoder in ("rnnt", "both"):
                keys.append("transcript_rnnt")
            if args.decoder in ("ctc", "both"):
                keys.append("transcript_ctc")
            with open(out_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=keys)
                writer.writeheader()
                writer.writerows(outputs)
        else:  # plain text
            with open(out_path, "w", encoding="utf-8") as f:
                for row in outputs:
                    f.write(f"File: {row['file']}\n")
                    if "transcript_rnnt" in row:
                        f.write(f"RNN-T: {row['transcript_rnnt']}\n")
                    if "transcript_ctc" in row:
                        f.write(f"CTC:   {row['transcript_ctc']}\n")
                    f.write("\n")
        print(f"Transcriptions saved to: {out_path}")


if __name__ == "__main__":
    main()
