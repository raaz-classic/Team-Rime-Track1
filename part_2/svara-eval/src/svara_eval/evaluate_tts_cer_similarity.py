#!/usr/bin/env python3
"""Generate speech from a text file and calculate CER and WavLM similarity."""

from __future__ import annotations

import argparse
import csv
import gc
import math
import re
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoFeatureExtractor, WavLMForXVector

from svara_tts_inference import (
    DEFAULT_ASR_MODEL,
    DEFAULT_ASR_PYTHON,
    DEFAULT_ASR_SCRIPT,
    DEFAULT_TN_PYTHON,
    DEFAULT_WHISPER_MODEL,
    INDICLID_INFERENCE_DIR,
    SAMPLE_RATE,
    SUPPORTED_LANGUAGES,
    SvaraTTSInference,
    detect_language,
    get_clipped_reference_audio,
    normalize_text_with_indic_tn,
    save_wave_file,
    transcribe_reference_audio,
)
from wavlm_speaker_similarity import extract_embedding, load_audio


LANGUAGE_CODES = {
    "English": "en",
    "Hindi": "hi",
    "Tamil": "ta",
    "Maithili": "mai",
}
WHISPER_LANGUAGES = {"English", "Hindi", "Tamil"}
DEFAULT_OUTPUT_DIR = Path("output/tts_cer_similarity")
DEFAULT_WAVLM_MODEL = "microsoft/wavlm-base-plus-sv"
MIN_WAVLM_SAMPLES = 16000


def detect_device(name: str | None) -> torch.device:
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    import random

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_sentences(path: Path) -> list[dict[str, str]]:
    entries = []
    with path.open("r", encoding="utf-8-sig") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            sentence = line.strip()
            if sentence:
                if sentence.startswith('"'):
                    fields = next(csv.reader([sentence]))
                    extra_fields = [field for field in fields[1:] if field.strip()]
                    if extra_fields:
                        raise ValueError(
                            f"{path}:{line_number}: expected one text field"
                        )
                    sentence = fields[0].strip()
                entries.append({"id": str(len(entries) + 1), "sentence": sentence})
    if not entries:
        raise ValueError(f"No non-empty sentences found in {path}")
    return entries


def detect_code_mixed_language(text: str) -> tuple[str | None, str | None]:
    """Check if text contains a mixture of scripts.

    Returns (language_name, raw_code) or (None, None).
    """
    has_latin = any("a" <= char.lower() <= "z" for char in text)
    has_devanagari = any("\u0900" <= char <= "\u097f" for char in text)
    has_tamil = any("\u0b80" <= char <= "\u0bff" for char in text)

    if has_tamil and (has_latin or has_devanagari):
        return "Tamil", "tam_Tamil"
    if has_devanagari and has_latin:
        return "Hindi", "hin_Deva"
    return None, None


def script_profile(text: str) -> dict[str, int]:
    return {
        "latin": sum("a" <= char.lower() <= "z" for char in text),
        "tamil": sum("\u0b80" <= char <= "\u0bff" for char in text),
        "devanagari": sum("\u0900" <= char <= "\u097f" for char in text),
    }


def check_script_profile(entries: list[dict[str, str]], strict: bool) -> None:
    for entry in entries:
        language = entry["language"]
        profile = script_profile(entry["sentence"])
        present_scripts = [name for name, count in profile.items() if count]
        target_script = {
            "Tamil": "tamil",
            "Hindi": "devanagari",
            "Maithili": "devanagari",
        }.get(language)
        unexpected = [
            name for name in present_scripts
            if name != target_script and name != "latin"
        ]
        print(
            f"[SCRIPT] {entry['id']} | language={language} | "
            f"latin={profile['latin']} tamil={profile['tamil']} "
            f"devanagari={profile['devanagari']}"
        )
        if unexpected:
            message = (
                f"[SCRIPT] WARNING Sentence {entry['id']} mixes "
                f"{'/'.join(present_scripts)} script text; target={language}. "
                "Clean or transliterate the sentence before synthesis."
            )
            if strict:
                raise ValueError(message)
            print(message)


def resolve_languages(
    entries: list[dict[str, str]],
    language: str | None,
    indiclid_path: str,
) -> None:
    if language is not None:
        for entry in entries:
            entry["language"] = language
            # Check if this sentence is code-mixed for normalization bypass
            cm_lang, _ = detect_code_mixed_language(entry["sentence"])
            entry["is_code_mixed"] = cm_lang is not None
        return

    for index, entry in enumerate(entries, start=1):
        cm_lang, cm_code = detect_code_mixed_language(entry["sentence"])
        if cm_lang is not None:
            entry["language"] = cm_lang
            entry["is_code_mixed"] = True
            print(
                f"[{index}/{len(entries)}] Detected Code-Mixed -> {cm_code} ({cm_lang}) "
                f"(Rule-based CodeSwitch Detector)"
            )
        else:
            entry["is_code_mixed"] = False
            detected, raw_code, confidence, model_name = detect_language(
                entry["sentence"], indiclid_dir=indiclid_path
            )
            entry["language"] = detected
            print(
                f"[{index}/{len(entries)}] Detected {raw_code} -> {detected} "
                f"({confidence:.4f}, {model_name})"
            )


def normalize_for_cer(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).strip().lower()
    text = "".join(
        character
        for character in text
        if not unicodedata.category(character).startswith("P")
    )
    return re.sub(r"\s+", " ", text).replace(" ", "")


def character_edit_distance(reference: str, hypothesis: str) -> int:
    previous = list(range(len(hypothesis) + 1))
    for reference_index, reference_character in enumerate(reference, start=1):
        current = [reference_index]
        for hypothesis_index, hypothesis_character in enumerate(hypothesis, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[hypothesis_index] + 1,
                    previous[hypothesis_index - 1]
                    + (reference_character != hypothesis_character),
                )
            )
        previous = current
    return previous[-1]


def calculate_cer(reference: str, hypothesis: str) -> tuple[int, int, float]:
    reference = normalize_for_cer(reference)
    hypothesis = normalize_for_cer(hypothesis)
    errors = character_edit_distance(reference, hypothesis)
    return errors, len(reference), errors / len(reference) if reference else 0.0


def load_audio_for_wavlm(path: Path) -> torch.Tensor:
    waveform = load_audio(path)
    if waveform.numel() < MIN_WAVLM_SAMPLES:
        waveform = F.pad(waveform, (0, MIN_WAVLM_SAMPLES - waveform.numel()))
    return waveform


def has_repetitive_transcription(
    transcript: str,
    minimum_count: int,
    minimum_ratio: float,
) -> bool:
    words = re.findall(r"\S+", transcript.strip().lower())
    if len(words) < minimum_count:
        return False
    counts = {word: words.count(word) for word in set(words)}
    most_common_count = max(counts.values(), default=0)
    longest_run = current_run = 1
    for previous, current in zip(words, words[1:]):
        current_run = current_run + 1 if current == previous else 1
        longest_run = max(longest_run, current_run)
    return (
        most_common_count >= minimum_count
        and most_common_count / len(words) >= minimum_ratio
    ) or longest_run >= minimum_count


def word_count(text: str) -> int:
    return len(re.findall(r"\S+", text.strip()))


def retry_reasons(
    sentence: str,
    audio_path: Path,
    transcript: str,
    minimum_audio_duration: float,
    minimum_asr_word_ratio: float,
    repetition_min_count: int,
    repetition_ratio: float,
) -> list[str]:
    reasons = []
    audio_duration = load_audio(audio_path).numel() / SAMPLE_RATE
    if audio_duration < minimum_audio_duration:
        reasons.append(
            f"audio duration {audio_duration:.2f}s < {minimum_audio_duration:.2f}s"
        )

    expected_words = word_count(sentence)
    transcribed_words = word_count(transcript)
    minimum_words = math.ceil(expected_words * minimum_asr_word_ratio)
    if transcribed_words < minimum_words:
        reasons.append(
            f"ASR words {transcribed_words} < {minimum_words} "
            f"({minimum_asr_word_ratio:.2f} of {expected_words})"
        )

    if has_repetitive_transcription(
        transcript, repetition_min_count, repetition_ratio
    ):
        reasons.append("repetitive ASR transcription")
    return reasons


def transcribe_with_whisper(
    audio_paths: list[Path],
    language: str,
    model_name: str,
    device: torch.device,
) -> dict[str, str]:
    from transformers import pipeline

    pipeline_device = 0 if device.type == "cuda" else -1
    print(f"Loading Whisper model: {model_name}")
    asr_pipeline = pipeline(
        "automatic-speech-recognition",
        model=model_name,
        device=pipeline_device,
    )
    asr_pipeline.tokenizer.clean_up_tokenization_spaces = False
    transcriptions = {}
    for path in audio_paths:
        result = asr_pipeline(
            str(path),
            generate_kwargs={
                "language": LANGUAGE_CODES[language],
                "task": "transcribe",
            },
        )
        transcript = result.get("text", "").strip() if isinstance(result, dict) else ""
        if not transcript:
            raise RuntimeError(f"Whisper returned an empty transcript for {path}")
        transcriptions[str(path.resolve())] = transcript
    return transcriptions


def transcribe_with_indicconformer(
    audio_paths: list[Path],
    language: str,
    asr_python: Path,
    asr_script: Path,
    asr_model: Path,
    output_path: Path,
) -> dict[str, str]:
    if language != "Maithili":
        raise ValueError(
            "IndicConformer routing is currently implemented for Maithili only."
        )
    command = [
        str(asr_python),
        str(asr_script),
        "--wav",
        *(str(path) for path in audio_paths),
        "--model-path",
        str(asr_model),
        "--lang-id",
        "mai",
        "--decoder",
        "rnnt",
        "--batch-size",
        "1",
        "--output-file",
        str(output_path),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        details = (completed.stderr or completed.stdout).strip()
        raise RuntimeError(f"IndicConformer failed{': ' + details if details else '.'}")
    with output_path.open("r", encoding="utf-8", newline="") as result_file:
        return {
            str(Path(row["path"]).resolve()): row.get("transcript_rnnt", "").strip()
            for row in csv.DictReader(result_file)
        }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate one Svara model with CER and WavLM similarity."
    )
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--base-model", default="kenpath/svara-tts-v1")
    parser.add_argument("--text-file", type=Path, required=True)
    parser.add_argument(
        "--language",
        choices=tuple(SUPPORTED_LANGUAGES),
        default=None,
        help="Target language for every line. If omitted, use IndicLID per sentence.",
    )
    parser.add_argument(
        "--no-auto-detect",
        action="store_true",
        help="Require --language instead of using IndicLID.",
    )
    parser.add_argument(
        "--indiclid-path",
        default=INDICLID_INFERENCE_DIR,
        help="IndicLID Inference directory used for automatic language detection.",
    )
    parser.add_argument("--gender", choices=("Female", "Male"), default="Female")
    parser.add_argument("--reference-audio", type=Path, required=True)
    parser.add_argument("--reference-transcript", default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--wavlm-model", default=DEFAULT_WAVLM_MODEL)
    parser.add_argument("--whisper-model", default=DEFAULT_WHISPER_MODEL)
    parser.add_argument("--asr-python", type=Path, default=Path(DEFAULT_ASR_PYTHON))
    parser.add_argument("--asr-script", type=Path, default=Path(DEFAULT_ASR_SCRIPT))
    parser.add_argument("--asr-model", type=Path, default=Path(DEFAULT_ASR_MODEL))
    parser.add_argument("--normalizer-python", default=DEFAULT_TN_PYTHON)
    parser.add_argument("--normalizer-script", type=Path, default=None)
    parser.add_argument("--normalize", action="store_true")
    parser.add_argument(
        "--max-reference-seconds",
        type=float,
        default=6.0,
        help="Maximum duration (seconds) of reference audio to encode into tokens; default: 6.0.",
    )
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=1.3,
        help="Penalty for repeating tokens during generation to avoid word loops; default: 1.3.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=2400)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--no-sample", action="store_true")
    parser.add_argument("--no-reference-asr", action="store_true")
    parser.add_argument("--no-reference-preprocessing", action="store_true")
    parser.add_argument(
        "--strict-script-match",
        action="store_true",
        help="Stop instead of generating text that mixes scripts with the target language.",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=2,
        help="Regenerate audio when ASR detects repetition; default: 2.",
    )
    parser.add_argument(
        "--repetition-min-count",
        type=int,
        default=4,
        help="Minimum repeated-word count that triggers a retry.",
    )
    parser.add_argument(
        "--repetition-ratio",
        type=float,
        default=0.5,
        help="Repeated-word share required to trigger a retry.",
    )
    parser.add_argument(
        "--min-audio-duration",
        type=float,
        default=0.25,
        help="Retry audio shorter than this many seconds; default: 0.25.",
    )
    parser.add_argument(
        "--min-asr-word-ratio",
        type=float,
        default=0.5,
        help="Retry when ASR words are below this fraction of input words; "
        "default: 0.5.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=2026,
        help="Base seed; sentence and retry indices derive unique seeds.",
    )
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default=None)
    parser.add_argument("--force-regenerate", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if not args.model_path.is_dir():
        raise SystemExit(f"Model path not found: {args.model_path}")
    if args.no_auto_detect and args.language is None:
        raise SystemExit("--no-auto-detect requires --language")
    for path in (args.text_file, args.reference_audio):
        if not path.is_file():
            raise SystemExit(f"Required file not found: {path}")
    if (
        args.max_new_tokens < 1
        or args.temperature <= 0
        or not 0 < args.top_p <= 1
        or args.max_retries < 0
        or args.repetition_min_count < 2
        or not 0 < args.repetition_ratio <= 1
        or args.min_audio_duration < 0
        or not 0 < args.min_asr_word_ratio <= 1
    ):
        raise SystemExit("Invalid generation settings.")
    try:
        device = detect_device(args.device)
        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")
        entries = read_sentences(args.text_file)
        resolve_languages(
            entries,
            args.language,
            args.indiclid_path,
        )
        check_script_profile(entries, args.strict_script_match)
        unsupported_languages = sorted(
            {entry["language"] for entry in entries} - set(LANGUAGE_CODES)
        )
        if unsupported_languages:
            raise ValueError(
                "CER ASR routing is unavailable for: "
                + ", ".join(unsupported_languages)
                + ". Supported evaluation languages are: "
                + ", ".join(LANGUAGE_CODES)
            )
        if "Maithili" in {entry["language"] for entry in entries}:
            for path in (args.asr_python, args.asr_script, args.asr_model):
                if not path.is_file():
                    raise SystemExit(f"Required IndicConformer path not found: {path}")
        print("[TEXT] Sentences selected for evaluation:")
        for entry in entries:
            print(
                f"[TEXT] {entry['id']} | language={entry['language']} | "
                f"original={entry['sentence']}"
            )
        args.output_dir.mkdir(parents=True, exist_ok=True)
        audio_dir = args.output_dir / "audio"
        audio_dir.mkdir(parents=True, exist_ok=True)

        # ── Synchronize reference audio and reference transcript ─────────────
        reference_audio_path = args.reference_audio
        if args.max_reference_seconds and args.max_reference_seconds > 0:
            reference_audio_path = get_clipped_reference_audio(
                reference_audio_path,
                max_reference_seconds=args.max_reference_seconds,
                temp_dir=args.output_dir,
            )

        reference_transcript = args.reference_transcript
        if not (reference_transcript and reference_transcript.strip()) and not args.no_reference_asr:
            reference_transcript = transcribe_reference_audio(
                reference_audio_path,
                entries[0]["language"],
                asr_python=args.asr_python,
                asr_script=args.asr_script,
                asr_model=args.asr_model,
                whisper_model=args.whisper_model,
                device=device,
            )
            print(f"Reference transcript: {reference_transcript}")

        adapter_path = args.model_path if (args.model_path / "adapter_config.json").is_file() else None
        model_name = args.base_model if adapter_path else str(args.model_path)
        model = SvaraTTSInference(
            model_name=model_name,
            adapter_path=adapter_path,
            device=device,
            preprocess_reference_audio=not args.no_reference_preprocessing,
        )
        audio_paths: list[Path] = []
        tts_inputs: list[str] = []
        for index, entry in enumerate(entries, start=1):
            language = entry["language"]
            output_path = audio_dir / language.lower() / f"{int(entry['id']):04d}.wav"
            output_path.parent.mkdir(parents=True, exist_ok=True)
            audio_paths.append(output_path)
            print(
                f"[TEXT] {index}/{len(entries)} | language={language} | "
                f"original={entry['sentence']}"
            )
            text = entry["sentence"]
            if args.normalize:
                if entry.get("is_code_mixed", False):
                    print(
                        f"[TEXT] {index}/{len(entries)} | Skipping Indic TN "
                        f"(code-mixed script detected to prevent corruption)"
                    )
                else:
                    text = normalize_text_with_indic_tn(
                        text,
                        language,
                        args.normalizer_python,
                        args.normalizer_script,
                    )
                    print(f"[TEXT] {index}/{len(entries)} | normalized={text}")
            text = f"  {text.lstrip()}"
            tts_inputs.append(text)
            print(f"[TEXT] {index}/{len(entries)} | tts_input={text!r}")
            if output_path.is_file() and not args.force_regenerate:
                print(f"Reusing {index}/{len(entries)}: {output_path}")
                continue
            generation_seed = args.seed + index * 1000
            set_seed(generation_seed)
            print(f"[SEED] Sentence {index}, attempt 0: {generation_seed}")
            audio = model.generate_audio_from_text(
                text=text,
                language=language,
                gender=args.gender,
                reference_audio=reference_audio_path,
                reference_transcript=reference_transcript,
                max_new_tokens=args.max_new_tokens,
                do_sample=not args.no_sample,
                temperature=args.temperature,
                top_p=args.top_p,
                repetition_penalty=args.repetition_penalty,
                max_reference_seconds=args.max_reference_seconds,
            )
            save_wave_file(audio, output_path)
            print(f"Generated {index}/{len(entries)}: {output_path}")

        feature_extractor = AutoFeatureExtractor.from_pretrained(args.wavlm_model)
        wavlm = WavLMForXVector.from_pretrained(args.wavlm_model).to(device).eval()
        reference_embedding = extract_embedding(
            wavlm,
            feature_extractor,
            load_audio_for_wavlm(args.reference_audio),
            device,
        )

        with tempfile.TemporaryDirectory(prefix="tts_eval_asr_") as temp_dir:
            def transcribe_paths(paths: list[Path]) -> dict[str, str]:
                hypotheses: dict[str, str] = {}
                for language in sorted({
                    entry["language"]
                    for entry, path in zip(entries, audio_paths)
                    if path in paths
                }):
                    language_paths = [
                        path
                        for entry, path in zip(entries, audio_paths)
                        if entry["language"] == language and path in paths
                    ]
                    if language in WHISPER_LANGUAGES:
                        hypotheses.update(
                            transcribe_with_whisper(
                                language_paths, language, args.whisper_model, device
                            )
                        )
                    else:
                        hypotheses.update(
                            transcribe_with_indicconformer(
                                language_paths,
                                language,
                                args.asr_python,
                                args.asr_script,
                                args.asr_model,
                                Path(temp_dir) / f"{language.lower()}_transcriptions.csv",
                            )
                        )
                return hypotheses

            hypotheses = transcribe_paths(audio_paths)
            for retry in range(1, args.max_retries + 1):
                retry_reasons_by_index = {
                    index: retry_reasons(
                        entries[index]["sentence"],
                        path,
                        hypotheses.get(str(path.resolve()), ""),
                        args.min_audio_duration,
                        args.min_asr_word_ratio,
                        args.repetition_min_count,
                        args.repetition_ratio,
                    )
                    for index, path in enumerate(audio_paths)
                }
                retry_indices = [
                    index
                    for index, reasons in retry_reasons_by_index.items()
                    if reasons
                ]
                if not retry_indices:
                    break
                print(
                    f"[RETRY] Attempt {retry}/{args.max_retries} for "
                    f"{len(retry_indices)} invalid output(s)."
                )
                retry_paths = []
                for index in retry_indices:
                    entry = entries[index]
                    path = audio_paths[index]
                    print(
                        f"[RETRY] Sentence {entry['id']} | previous ASR: "
                        f"{hypotheses.get(str(path.resolve()), '')} | "
                        f"reason: {', '.join(retry_reasons_by_index[index])}"
                    )
                    generation_seed = args.seed + (index + 1) * 1000 + retry
                    set_seed(generation_seed)
                    print(
                        f"[SEED] Sentence {index + 1}, attempt {retry}: "
                        f"{generation_seed}"
                    )
                    audio = model.generate_audio_from_text(
                        text=tts_inputs[index],
                        language=entry["language"],
                        gender=args.gender,
                        reference_audio=reference_audio_path,
                        reference_transcript=reference_transcript,
                        max_new_tokens=args.max_new_tokens,
                        do_sample=not args.no_sample,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        repetition_penalty=args.repetition_penalty,
                        max_reference_seconds=args.max_reference_seconds,
                    )
                    save_wave_file(audio, path)
                    retry_paths.append(path)
                hypotheses.update(transcribe_paths(retry_paths))

            remaining = [
                (
                    entries[index]["id"],
                    hypotheses.get(str(path.resolve()), ""),
                    retry_reasons(
                        entries[index]["sentence"],
                        path,
                        hypotheses.get(str(path.resolve()), ""),
                        args.min_audio_duration,
                        args.min_asr_word_ratio,
                        args.repetition_min_count,
                        args.repetition_ratio,
                    ),
                )
                for index, path in enumerate(audio_paths)
                if retry_reasons(
                    entries[index]["sentence"],
                    path,
                    hypotheses.get(str(path.resolve()), ""),
                    args.min_audio_duration,
                    args.min_asr_word_ratio,
                    args.repetition_min_count,
                    args.repetition_ratio,
                )
            ]
            if remaining:
                print(f"[RETRY] Invalid outputs remained after retries: {remaining}")

        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        detailed_rows = []
        total_errors = 0
        total_characters = 0
        for entry, audio_path in zip(entries, audio_paths):
            hypothesis = hypotheses.get(str(audio_path.resolve()), "")
            errors, characters, score = calculate_cer(entry["sentence"], hypothesis)
            embedding = extract_embedding(
                wavlm,
                feature_extractor,
                load_audio_for_wavlm(audio_path),
                device,
            )
            similarity = F.cosine_similarity(
                reference_embedding, embedding, dim=-1
            ).item()
            total_errors += errors
            total_characters += characters
            detailed_rows.append(
                {
                    "id": entry["id"],
                    "sentence": entry["sentence"],
                    "hypothesis": hypothesis,
                    "audio_path": str(audio_path),
                    "character_errors": errors,
                    "reference_characters": characters,
                    "cer": f"{score:.6f}",
                    "wavlm_similarity": f"{similarity:.6f}",
                }
            )

        detailed_path = args.output_dir / "sentence_scores.csv"
        with detailed_path.open("w", newline="", encoding="utf-8") as output_file:
            writer = csv.DictWriter(output_file, fieldnames=list(detailed_rows[0]))
            writer.writeheader()
            writer.writerows(detailed_rows)

        summary_path = args.output_dir / "summary.csv"
        with summary_path.open("w", newline="", encoding="utf-8") as output_file:
            writer = csv.writer(output_file)
            writer.writerow(
                ["model_path", "language", "sentence_count", "character_errors",
                 "reference_characters", "corpus_cer", "average_sentence_cer",
                 "average_wavlm_similarity"]
            )
            writer.writerow(
                [
                    str(args.model_path),
                    "Mixed" if args.language is None else args.language,
                    len(entries),
                    total_errors,
                    total_characters,
                    f"{total_errors / total_characters if total_characters else 0.0:.6f}",
                    f"{sum(float(row['cer']) for row in detailed_rows) / len(detailed_rows):.6f}",
                    f"{sum(float(row['wavlm_similarity']) for row in detailed_rows) / len(detailed_rows):.6f}",
                ]
            )
        print(f"Sentence scores: {detailed_path}")
        print(f"Summary: {summary_path}")
        return 0
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(f"TTS evaluation failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())







