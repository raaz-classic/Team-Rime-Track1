#!/usr/bin/env python3
"""Compare two Svara models on text-file sentences using CER and WavLM similarity.

Both models synthesize every sentence in one UTF-8 text file, using either one
explicit language for all lines or IndicLID per sentence. Each model runs in
one of two modes:

  full  the current inference path: automatic reference transcription, Indic TN
        text normalization, reference-audio preprocessing, two leading spaces
        before the target text, sampled generation.
  pure  no reference transcript, text normalization, or reference-audio
        preprocessing, implicit leading prompt padding, or reference clipping.

With --only-model-a, model A defaults to pure mode. Pass --mode-a full to
override this; automatic reference transcription and six-second reference
clipping remain disabled. An explicitly provided --reference-transcript is
used only when model A runs in full mode.

Defaults reproduce the original comparison: model A = merged_model (full),
model B = merged_model_small (pure).

Scoring uses Whisper large-v3 (English/Hindi/Tamil) or IndicConformer
(Maithili) for CER, plus WavLM cosine similarity against the reference audio.
Those are the currently supported ASR metric routes.
"""

from __future__ import annotations

import argparse
import csv
import gc
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

import eval_config
from evaluate_tts_cer_similarity import (
    LANGUAGE_CODES,
    WHISPER_LANGUAGES,
    calculate_cer,
    read_sentences,
    resolve_languages,
    set_seed,
)
from svara_tts_inference import (
    DEFAULT_ASR_MODEL,
    DEFAULT_ASR_PYTHON,
    DEFAULT_ASR_SCRIPT,
    DEFAULT_TN_PYTHON,
    DEFAULT_WHISPER_MODEL,
    INDICLID_INFERENCE_DIR,
    MODEL_NAME,
    SUPPORTED_LANGUAGES,
    SvaraTTSInference,
    _load_whisper_pipeline,
    normalize_text_with_indic_tn,
    save_wave_file,
    transcribe_reference_audio,
)
from wavlm_speaker_similarity import (
    DEFAULT_MODEL as DEFAULT_WAVLM_MODEL,
    extract_embedding,
    load_audio,
    load_wavlm,
)

CHECKPOINTS_DIR = eval_config.MODELS_DIR / "svara_checkpoints"
WAVLM_MIN_SAMPLES = 16000
METRIC_LANGUAGES = set(LANGUAGE_CODES)


def detect_device(name: str | None) -> torch.device:
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_audio_for_wavlm(path: Path) -> torch.Tensor:
    waveform = load_audio(path)
    if waveform.numel() < WAVLM_MIN_SAMPLES:
        waveform = F.pad(waveform, (0, WAVLM_MIN_SAMPLES - waveform.numel()))
    return waveform


def validate_metric_languages(rows: list[dict[str, str]]) -> None:
    unsupported = sorted(
        {row["language"] for row in rows} - METRIC_LANGUAGES
    )
    if unsupported:
        raise ValueError(
            "CER ASR routing is unavailable for detected language(s): "
            + ", ".join(unsupported)
            + ". Available metric routes are: "
            + ", ".join(sorted(METRIC_LANGUAGES))
        )


def load_svara(model_path: str, base_model: str, device: torch.device, preprocess: bool) -> SvaraTTSInference:
    """Load a full model folder, or a LoRA adapter folder on top of base_model."""
    path = Path(model_path)
    adapter = path if (path / "adapter_config.json").is_file() else None
    return SvaraTTSInference(
        model_name=base_model if adapter else model_path,
        device=device,
        preprocess_reference_audio=preprocess,
        adapter_path=adapter,
    )


def generate_model_audio(
    model: dict[str, str],
    rows: list[dict[str, str]],
    output_dir: Path,
    args: argparse.Namespace,
    reference_transcript: str | None,
    device: torch.device,
) -> dict[tuple[str, str], Path]:
    full = model["mode"] == "full"
    use_reference_transcript = full and reference_transcript is not None
    max_reference_seconds = 6.0 if full and not args.only_model_a else 0.0
    print(
        f"[{model['label']}] mode={model['mode']} "
        f"(reference transcript: {'on' if use_reference_transcript else 'off'}; "
        f"reference clipping: {'6 s' if max_reference_seconds else 'off'}; "
        f"text normalization, audio preprocessing, explicit target-text padding: "
        f"{'on' if full else 'off'}; normalization also needs --normalize)"
    )
    svara = load_svara(model["path"], args.base_model, device, preprocess=full)
    paths: dict[tuple[str, str], Path] = {}
    try:
        for index, row in enumerate(rows, start=1):
            audio_path = output_dir / row["language"].lower() / f"{row['id']}.wav"
            paths[(row["language"], row["id"])] = audio_path
            if audio_path.is_file() and not args.force_regenerate:
                print(f"[{model['label']}] Reusing {audio_path}")
                continue
            text = row["sentence"]
            if full and args.normalize:
                text = normalize_text_with_indic_tn(text, row["language"], args.normalizer_python)
            if full:
                text = f"  {text.lstrip()}"
            set_seed(args.seed + index * 1000)
            audio = svara.generate_audio_from_text(
                text=text,
                language=row["language"],
                gender=args.gender,
                reference_audio=args.reference_audio,
                reference_transcript=(
                    reference_transcript if use_reference_transcript else None
                ),
                max_new_tokens=args.max_new_tokens,
                do_sample=not args.no_sample,
                temperature=args.temperature,
                top_p=args.top_p,
                max_reference_seconds=max_reference_seconds,
                add_reference_prompt_padding=full,
            )
            save_wave_file(audio, audio_path)
            print(f"[{model['label']}] Generated {index}/{len(rows)}: {audio_path}")
    finally:
        del svara
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return paths


def transcribe_with_indicconformer(audio_paths: list[Path], args: argparse.Namespace, output_csv: Path) -> dict[str, str]:
    command = [
        str(args.asr_python), str(args.asr_script),
        "--wav", *(str(path) for path in audio_paths),
        "--model-path", str(args.asr_model_path),
        "--lang-id", "mai",
        "--decoder", args.asr_decoder,
        "--batch-size", str(args.asr_batch_size),
        "--output-file", str(output_csv),
    ]
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError(f"IndicConformer failed:\n{completed.stderr or completed.stdout}".strip())
    with output_csv.open("r", encoding="utf-8", newline="") as result_file:
        return {Path(row["path"]).resolve().as_posix(): row.get("transcript_rnnt", "") for row in csv.DictReader(result_file)}


def transcribe_with_whisper(audio_paths: list[Path], language: str, asr_pipeline) -> dict[str, str]:
    code = LANGUAGE_CODES[language]
    transcripts = {}
    for path in audio_paths:
        result = asr_pipeline(str(path), generate_kwargs={"language": code, "task": "transcribe"})
        transcript = result.get("text", "").strip() if isinstance(result, dict) else ""
        if not transcript:
            print(f"[ASR] Whisper returned an empty transcript for {path}", file=sys.stderr)
        transcripts[path.resolve().as_posix()] = transcript
    return transcripts


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def average(values: list[float]) -> str:
    return f"{sum(values) / len(values):.6f}" if values else ""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-a", default=str(CHECKPOINTS_DIR / "merged_model"),
                        help="Model folder or LoRA adapter folder (default: models/svara_checkpoints/merged_model).")
    parser.add_argument("--label-a", default="merged_model")
    parser.add_argument(
        "--mode-a",
        choices=("full", "pure"),
        default=None,
        help="Inference mode for model A (default: full; pure with --only-model-a).",
    )
    parser.add_argument("--model-b", default=str(CHECKPOINTS_DIR / "merged_model_small"),
                        help="Default: models/svara_checkpoints/merged_model_small.")
    parser.add_argument("--label-b", default="merged_model_small")
    parser.add_argument("--mode-b", choices=("full", "pure"), default="pure")
    parser.add_argument("--only-model-a", action="store_true",
                        help="Run only model A (defaults to pure mode); skip automatic reference transcription and 6-second reference clipping.")
    parser.add_argument("--base-model", default=MODEL_NAME, help="Base model for LoRA adapter folders.")
    parser.add_argument("--reference-audio", type=Path, required=True)
    parser.add_argument("--reference-transcript", default=None,
                        help="Transcript of the reference audio for 'full' models (default: transcribed automatically).")
    parser.add_argument("--text-file", type=Path, required=True,
                        help="UTF-8 text file with one sentence per line.")
    parser.add_argument("--language", choices=SUPPORTED_LANGUAGES, default=None,
                        help="Use this language for every sentence; omit to detect each with IndicLID.")
    parser.add_argument("--indiclid-path", default=INDICLID_INFERENCE_DIR,
                        help="IndicLID Inference directory used for automatic language detection.")
    parser.add_argument("--output-dir", type=Path, default=eval_config.REPO_ROOT / "output" / "compare_two_models")
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default=None)
    parser.add_argument("--max-new-tokens", type=int, default=2400)
    parser.add_argument("--normalize", dest="normalize", action="store_true", default=True,
                        help="Indic TN normalization for 'full' models (default: on).")
    parser.add_argument("--no-normalize", dest="normalize", action="store_false")
    parser.add_argument("--normalizer-python", default=DEFAULT_TN_PYTHON)
    parser.add_argument("--gender", default="Female")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--no-sample", action="store_true")
    parser.add_argument("--seed", type=int, default=2026, help="Base seed; sentence i uses seed + i*1000.")
    parser.add_argument("--whisper-model", default=DEFAULT_WHISPER_MODEL)
    parser.add_argument("--wavlm-model", default=DEFAULT_WAVLM_MODEL)
    parser.add_argument("--asr-script", type=Path, default=Path(DEFAULT_ASR_SCRIPT))
    parser.add_argument("--asr-python", type=Path, default=Path(DEFAULT_ASR_PYTHON))
    parser.add_argument("--asr-model-path", type=Path, default=Path(DEFAULT_ASR_MODEL))
    parser.add_argument("--asr-decoder", choices=("rnnt", "ctc"), default="rnnt")
    parser.add_argument("--asr-batch-size", type=int, default=1)
    parser.add_argument("--force-regenerate", action="store_true")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.mode_a is None:
        args.mode_a = "pure" if args.only_model_a else "full"
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be greater than 0")
    if args.temperature <= 0 or not 0 < args.top_p <= 1:
        parser.error("--temperature must be > 0 and --top-p in (0, 1]")
    for path in (args.reference_audio, args.text_file):
        if not path.is_file():
            parser.error(f"File not found: {path}")
    models = [
        {"label": args.label_a, "path": args.model_a, "mode": args.mode_a},
    ]
    if not args.only_model_a:
        models.append({"label": args.label_b, "path": args.model_b, "mode": args.mode_b})
        if args.label_a == args.label_b:
            parser.error("--label-a and --label-b must differ (they name the output folders)")
    for model in models:
        if not Path(model["path"]).is_dir():
            parser.error(f"Model folder not found: {model['path']} (run scripts/setup_models.py --with-compare)")

    try:
        device = detect_device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            parser.error("CUDA was requested but is not available.")
        rows = read_sentences(args.text_file)
        resolve_languages(rows, args.language, args.indiclid_path)
        validate_metric_languages(rows)
        print(f"Evaluating {len(rows)} sentence(s) across detected/selected languages.")
        args.output_dir.mkdir(parents=True, exist_ok=True)

        reference_transcript = args.reference_transcript
        if args.only_model_a:
            print(
                "[REF] --only-model-a: skipping automatic reference "
                "transcription and reference-audio clipping."
            )
        if reference_transcript is None and not args.only_model_a and any(
            model["mode"] == "full" for model in models
        ):
            reference_transcript = transcribe_reference_audio(
                args.reference_audio, "all",
                asr_python=args.asr_python, asr_script=args.asr_script,
                asr_model=args.asr_model_path, whisper_model=args.whisper_model, device=device,
            )
            print(f"[REF] Reference transcript: {reference_transcript}")

        audio: dict[str, dict[tuple[str, str], Path]] = {}
        for model in models:
            audio[model["label"]] = generate_model_audio(
                model, rows, args.output_dir / "audio" / model["label"], args, reference_transcript, device,
            )

        # Speaker similarity
        extractor, wavlm = load_wavlm(args.wavlm_model, device)
        reference_embedding = extract_embedding(wavlm, extractor, load_audio_for_wavlm(args.reference_audio), device)
        similarity: dict[tuple[str, str, str], float] = {}
        for label, paths in audio.items():
            for key, path in paths.items():
                embedding = extract_embedding(wavlm, extractor, load_audio_for_wavlm(path), device)
                similarity[(label, *key)] = F.cosine_similarity(reference_embedding, embedding, dim=-1).item()
        del wavlm
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # Transcribe only languages present in the input text file.
        hypotheses: dict[str, str] = {}
        languages = list(dict.fromkeys(row["language"] for row in rows))
        whisper_languages = [
            language for language in languages
            if language in WHISPER_LANGUAGES
        ]
        whisper = None
        if whisper_languages:
            whisper = _load_whisper_pipeline(args.whisper_model, device)
            whisper.tokenizer.clean_up_tokenization_spaces = False
        for label, paths in audio.items():
            for language in whisper_languages:
                language_paths = [
                    path for (lang, _), path in paths.items()
                    if lang == language
                ]
                hypotheses.update(
                    transcribe_with_whisper(language_paths, language, whisper)
                )
        if whisper is not None:
            del whisper
            gc.collect()
        with tempfile.TemporaryDirectory(prefix="svara_compare_asr_") as temp:
            for label, paths in audio.items():
                if "Maithili" in languages:
                    maithili_paths = [
                        path for (lang, _), path in paths.items()
                        if lang == "Maithili"
                    ]
                    hypotheses.update(
                        transcribe_with_indicconformer(
                            maithili_paths, args, Path(temp) / f"{label}.csv"
                        )
                    )

        # Per-sentence and summary tables
        sentence_rows: list[dict[str, object]] = []
        for row in rows:
            for label, paths in audio.items():
                path = paths[(row["language"], row["id"])]
                hypothesis = hypotheses.get(path.resolve().as_posix(), "")
                errors, chars, score = calculate_cer(row["sentence"], hypothesis)
                sentence_rows.append({
                    "id": row["id"], "language": row["language"], "model": label,
                    "sentence": row["sentence"], "transcription": hypothesis,
                    "character_errors": errors, "reference_characters": chars, "cer": f"{score:.6f}",
                    "wavlm_similarity": f"{similarity[(label, row['language'], row['id'])]:.6f}",
                    "audio_path": str(path),
                })
        scores_path = args.output_dir / "sentence_scores.csv"
        write_csv(scores_path, sentence_rows)

        summary: list[dict[str, object]] = []
        for model in models:
            for language in (*languages, "Overall"):
                selected = [r for r in sentence_rows if r["model"] == model["label"]
                            and (language == "Overall" or r["language"] == language)]
                summary.append({
                    "model": model["label"], "mode": model["mode"], "language": language,
                    "sentence_count": len(selected),
                    "average_wavlm_similarity": average([float(r["wavlm_similarity"]) for r in selected]),
                    "average_cer": average([float(r["cer"]) for r in selected]),
                })
        summary_path = args.output_dir / "comparison_summary.csv"
        write_csv(summary_path, summary)

        for line in summary:
            if line["language"] == "Overall":
                print(f"{line['model']:>24} ({line['mode']}): similarity {line['average_wavlm_similarity']}, "
                      f"CER {line['average_cer']}")
        print(f"Per sentence: {scores_path}\nSummary: {summary_path}")
        return 0
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(f"Model comparison failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
