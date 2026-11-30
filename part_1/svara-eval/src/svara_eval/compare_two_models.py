#!/usr/bin/env python3
"""Compare two Svara models on multilingual WavLM similarity and CER.

Both models synthesize the same sentences (N per language for English, Hindi,
Tamil and Maithili) in the voice of one reference recording. Each model runs in
one of two modes:

  full  the current inference path: automatic reference transcription, Indic TN
        text normalization, reference-audio preprocessing, two leading spaces
        before the target text, sampled generation.
  pure  plain inference: no reference transcript, no normalization, no audio
        preprocessing, no leading spaces.

Defaults reproduce the original comparison: model A = merged_model (full),
model B = merged_model_small (pure).

Scoring is the same as evaluate_tts_cer_similarity.py: CER with Whisper
large-v3 (English/Hindi/Tamil) or IndicConformer (Maithili), and WavLM cosine
similarity against the reference audio.
"""

from __future__ import annotations

import argparse
import csv
import gc
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

import eval_config
from evaluate_tts_cer_similarity import calculate_cer, set_seed
from svara_tts_inference import (
    DEFAULT_ASR_MODEL,
    DEFAULT_ASR_PYTHON,
    DEFAULT_ASR_SCRIPT,
    DEFAULT_TN_PYTHON,
    DEFAULT_WHISPER_MODEL,
    MODEL_NAME,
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

LANGUAGES = {
    "english": ("English", "en"),
    "hindi": ("Hindi", "hi"),
    "tamil": ("Tamil", "ta"),
    "maithili": ("Maithili", "mai"),
}
LANGUAGE_ORDER = ("English", "Hindi", "Tamil", "Maithili")
WHISPER_LANGUAGES = ("English", "Hindi", "Tamil")
CHECKPOINTS_DIR = eval_config.MODELS_DIR / "svara_checkpoints"
DATA_DIR = eval_config.REPO_ROOT / "data" / "sentences"
WAVLM_MIN_SAMPLES = 16000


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


def read_evaluation_rows(input_csv: Path, maithili_path: Path, per_language: int) -> list[dict[str, str]]:
    """English/Hindi/Tamil from a CSV (id,language,sentence); Maithili from a text file.

    Maithili lines may be plain sentences or "<anything>|<sentence>" (the text
    after the first "|" is used).
    """
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    with input_csv.open("r", encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            key = (row.get("language") or "").strip().lower()
            sentence = (row.get("sentence") or "").strip()
            if key in LANGUAGES and key != "maithili" and sentence:
                grouped[key].append({
                    "id": (row.get("id") or str(len(grouped[key]) + 1)).strip(),
                    "language": LANGUAGES[key][0],
                    "sentence": sentence,
                })

    with maithili_path.open("r", encoding="utf-8") as source:
        for index, line in enumerate(source, start=1):
            sentence = line.split("|", 1)[1] if "|" in line else line
            if sentence.strip():
                grouped["maithili"].append({"id": str(index), "language": "Maithili", "sentence": sentence.strip()})

    selected: list[dict[str, str]] = []
    for key in ("english", "hindi", "tamil", "maithili"):
        if len(grouped[key]) < per_language:
            raise ValueError(f"Need {per_language} {LANGUAGES[key][0]} sentences, found {len(grouped[key])}.")
        selected.extend(grouped[key][:per_language])
    return selected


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
    print(f"[{model['label']}] mode={model['mode']} "
          f"(reference transcript, normalization, audio preprocessing, leading spaces: "
          f"{'on' if full else 'off'}; normalization also needs --normalize)")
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
                reference_transcript=reference_transcript if full else None,
                max_new_tokens=args.max_new_tokens,
                do_sample=not args.no_sample,
                temperature=args.temperature,
                top_p=args.top_p,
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
    code = LANGUAGES[language.lower()][1]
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
    parser.add_argument("--mode-a", choices=("full", "pure"), default="full")
    parser.add_argument("--model-b", default=str(CHECKPOINTS_DIR / "merged_model_small"),
                        help="Default: models/svara_checkpoints/merged_model_small.")
    parser.add_argument("--label-b", default="merged_model_small")
    parser.add_argument("--mode-b", choices=("full", "pure"), default="pure")
    parser.add_argument("--base-model", default=MODEL_NAME, help="Base model for LoRA adapter folders.")
    parser.add_argument("--reference-audio", type=Path, required=True)
    parser.add_argument("--reference-transcript", default=None,
                        help="Transcript of the reference audio for 'full' models (default: transcribed automatically).")
    parser.add_argument("--input-csv", type=Path, default=DATA_DIR / "tts_test_sentences.csv",
                        help="CSV with id,language,sentence for English/Hindi/Tamil.")
    parser.add_argument("--maithili-sentences", type=Path, default=DATA_DIR / "maithili_subset.txt",
                        help="One Maithili sentence per line (or '<anything>|<sentence>').")
    parser.add_argument("--sentences-per-language", type=int, default=20)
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
    if args.sentences_per_language < 1 or args.max_new_tokens < 1:
        parser.error("--sentences-per-language and --max-new-tokens must be greater than 0")
    if args.temperature <= 0 or not 0 < args.top_p <= 1:
        parser.error("--temperature must be > 0 and --top-p in (0, 1]")
    for path in (args.reference_audio, args.input_csv, args.maithili_sentences):
        if not path.is_file():
            parser.error(f"File not found: {path}")
    models = [
        {"label": args.label_a, "path": args.model_a, "mode": args.mode_a},
        {"label": args.label_b, "path": args.model_b, "mode": args.mode_b},
    ]
    if args.label_a == args.label_b:
        parser.error("--label-a and --label-b must differ (they name the output folders)")
    for model in models:
        if not Path(model["path"]).is_dir():
            parser.error(f"Model folder not found: {model['path']} (run scripts/setup_models.py --with-compare)")

    try:
        device = detect_device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            parser.error("CUDA was requested but is not available.")
        rows = read_evaluation_rows(args.input_csv, args.maithili_sentences, args.sentences_per_language)
        args.output_dir.mkdir(parents=True, exist_ok=True)

        reference_transcript = args.reference_transcript
        if reference_transcript is None and any(model["mode"] == "full" for model in models):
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

        # Transcription: Whisper is loaded once for all languages and models.
        hypotheses: dict[str, str] = {}
        whisper = _load_whisper_pipeline(args.whisper_model, device)
        whisper.tokenizer.clean_up_tokenization_spaces = False
        for label, paths in audio.items():
            for language in WHISPER_LANGUAGES:
                hypotheses.update(transcribe_with_whisper(
                    [path for (lang, _), path in paths.items() if lang == language], language, whisper))
        del whisper
        gc.collect()
        with tempfile.TemporaryDirectory(prefix="svara_compare_asr_") as temp:
            for label, paths in audio.items():
                maithili_paths = [path for (lang, _), path in paths.items() if lang == "Maithili"]
                hypotheses.update(transcribe_with_indicconformer(maithili_paths, args, Path(temp) / f"{label}.csv"))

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
            for language in (*LANGUAGE_ORDER, "Overall"):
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
