#!/usr/bin/env python3
"""Standalone inference script for the Svara TTS model used in the notebook.

This mirrors the logic from `svara_TTS_Inference.ipynb` and can be run as a CLI
utility to synthesize speech from text.

Examples:
    python svara_tts_inference.py --text "नमस्ते दुनिया" --language Hindi --gender Female --output output.wav
    python svara_tts_inference.py --text "Hello there! <happy>" --language English --gender Male
    python svara_tts_inference.py --text "नमस्ते" --reference-audio reference.wav
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import tempfile
import wave
from pathlib import Path


import eval_config

# ── Default path to the IndicLID Inference directory ─────────────────────────
INDICLID_INFERENCE_DIR = eval_config.INDICLID_DIR

# ── IndicLID language-code → Svara language name ──────────────────────────────
# Both native-script and Roman-script codes map to the same Svara language.
# Codes without a Svara equivalent map to None (triggers a fallback / warning).
INDICLID_TO_SVARA = {
    "hin_Deva": "Hindi",    "hin_Latn": "Hindi",
    "mai_Deva": "Maithili", "mai_Latn": "Maithili",
    "ben_Beng": "Bengali",  "ben_Latn": "Bengali",
    "mar_Deva": "Marathi",  "mar_Latn": "Marathi",
    "tel_Telu": "Telugu",   "tel_Latn": "Telugu",
    "kan_Knda": "Kannada",  "kan_Latn": "Kannada",
    "asm_Beng": "Assamese", "asm_Latn": "Assamese",
    "brx_Deva": "Bodo",     "brx_Latn": "Bodo",
    "doi_Deva": "Dogri",
    "guj_Gujr": "Gujarati", "guj_Latn": "Gujarati",
    "mal_Mlym": "Malayalam","mal_Latn": "Malayalam",
    "pan_Guru": "Punjabi",  "pan_Latn": "Punjabi",
    "tam_Tamil": "Tamil",   "tam_Latn": "Tamil",
    "eng_Latn": "English",
    "nep_Deva": "Nepali",   "nep_Latn": "Nepali",
    "san_Deva": "Sanskrit", "san_Latn": "Sanskrit",
    # IndicLID codes that have no direct Svara equivalent → fall back to Hindi
    "brx_Latn": "Bodo",
    "kok_Deva": None,  "kok_Latn": None,
    "kas_Arab": None,  "kas_Deva": None, "kas_Latn": None,
    "mni_Beng": None,  "mni_Meti": None, "mni_Latn": None,
    "ori_Orya": None,  "ori_Latn": None,
    "snd_Arab": None,  "snd_Latn": None,
    "sat_Olch": None,
    "urd_Arab": None,  "urd_Latn": None,
    "other":    None,
}

INDICLID_FALLBACK_LANGUAGE = "Hindi"

MODEL_NAME = "kenpath/svara-tts-v1"
SNAC_MODEL_NAME = "hubertsiuzdak/snac_24khz"
SAMPLE_RATE = 24000
REFERENCE_PREPROCESSING_DEFAULT = True
DEFAULT_TN_PYTHON = eval_config.TN_PYTHON
DEFAULT_ASR_PYTHON = eval_config.ASR_PYTHON
DEFAULT_ASR_SCRIPT = eval_config.ASR_SCRIPT
DEFAULT_ASR_MODEL = eval_config.ASR_MODEL
DEFAULT_WHISPER_MODEL = "openai/whisper-large-v3"
WHISPER_LANGUAGE_CODES = {
    "English": "en",
    "Hindi": "hi",
    "Tamil": "ta",
}
WHISPER_CODE_TO_LANGUAGE = {
    code: language for language, code in WHISPER_LANGUAGE_CODES.items()
}
TN_LANGUAGE_CODES = {
    "Hindi": "hi", "Bengali": "bn", "Marathi": "mr", "Telugu": "te",
    "Kannada": "kn", "Bhojpuri": "bho", "Magahi": "mag",
    "Chhattisgarhi": "hne", "Maithili": "mai", "Assamese": "as",
    "Bodo": "brx", "Dogri": "doi", "Gujarati": "gu", "Malayalam": "ml",
    "Punjabi": "pa", "Tamil": "ta", "English": "en", "Nepali": "ne",
    "Sanskrit": "sa",
}
SUPPORTED_LANGUAGES = [
    "Hindi",
    "Bengali",
    "Marathi",
    "Telugu",
    "Kannada",
    "Bhojpuri",
    "Magahi",
    "Chhattisgarhi",
    "Maithili",
    "Assamese",
    "Bodo",
    "Dogri",
    "Gujarati",
    "Malayalam",
    "Punjabi",
    "Tamil",
    "English",
    "Nepali",
    "Sanskrit",
]


def detect_language(text: str, indiclid_dir: str = INDICLID_INFERENCE_DIR) -> tuple[str, str, float, str]:
    """Detect the language of *text* using IndicLID.

    Returns
    -------
    (svara_language, raw_code, confidence, model_name)
        svara_language : language name accepted by Svara TTS (e.g. "Maithili")
        raw_code       : raw IndicLID code (e.g. "mai_Deva")
        confidence     : prediction confidence score
        model_name     : which sub-model was used (e.g. "IndicLID-FTN")
    """
    indiclid_dir = os.path.abspath(indiclid_dir)
    if indiclid_dir not in sys.path:
        sys.path.insert(0, indiclid_dir)

    try:
        from ai4bharat.IndicLID import IndicLID  # type: ignore
    except ImportError as exc:
        raise ImportError(
            f"Could not import IndicLID from '{indiclid_dir}'. "
            "Make sure the indiclid/Inference directory exists and its models are downloaded."
        ) from exc

    # IndicLID.py uses *relative* model paths (e.g. 'models/indiclid-ftn/...').
    # They must be resolved from within the Inference directory itself.
    original_dir = os.getcwd()
    os.chdir(indiclid_dir)
    try:
        print("[LID] Loading IndicLID models…")
        lid_model = IndicLID(input_threshold=0.5, roman_lid_threshold=0.6)
        print("[LID] IndicLID models loaded.")

        print(f"[LID] Running language identification on input text…")
        results = lid_model.batch_predict([text], batch_size=1)
        # results is a list of (sentence, lang_code, score, model_used)
        _, raw_code, confidence, model_used = results[0]
    finally:
        # Always restore the working directory, even if an exception is raised.
        os.chdir(original_dir)

    svara_language = INDICLID_TO_SVARA.get(raw_code)
    if svara_language is None:
        print(
            f"[LID] ⚠  Language code '{raw_code}' has no direct Svara equivalent. "
            f"Falling back to '{INDICLID_FALLBACK_LANGUAGE}'."
        )
        svara_language = INDICLID_FALLBACK_LANGUAGE

    return svara_language, raw_code, float(confidence), model_used


def detect_device():
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def normalize_text_with_indic_tn(
    text: str,
    language: str,
    normalizer_python: str = DEFAULT_TN_PYTHON,
    normalizer_script: str | Path | None = None,
) -> str:
    """Run Indic Text Normalization in its separate Conda environment."""
    script = Path(normalizer_script) if normalizer_script else Path(__file__).with_name(
        "indic_tn_normalizer.py"
    )
    executable = Path(normalizer_python)
    if not executable.is_file():
        raise FileNotFoundError(
            f"Indic TN Python executable not found: {executable}. "
            "Use --normalizer-python to set its path."
        )
    if not script.is_file():
        raise FileNotFoundError(f"Indic TN bridge script not found: {script}")

    request = json.dumps(
        {"text": text, "language": TN_LANGUAGE_CODES.get(language, language)},
        ensure_ascii=False,
    ) + "\n"
    completed = subprocess.run(
        [str(executable), str(script)],
        input=request,
        text=True,
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "Indic TN process failed: "
            + (completed.stderr or completed.stdout).strip()
        )
    responses = [line for line in completed.stdout.splitlines() if line.strip()]
    if not responses:
        raise RuntimeError("Indic TN process returned no response")
    response = json.loads(responses[-1])
    if response.get("error"):
        raise RuntimeError(f"Indic TN normalization failed: {response['error']}")
    normalized = response.get("text")
    if not isinstance(normalized, str) or not normalized.strip():
        raise RuntimeError("Indic TN returned an empty or invalid normalized text")
    return normalized


def _transcribe_with_indicconformer(
    audio_path: str | Path,
    asr_python: str | Path,
    asr_script: str | Path,
    asr_model: str | Path,
    asr_decoder: str = "rnnt",
) -> str:
    """Transcribe one Maithili reference recording in the IndicConformer env."""
    for path, label in (
        (asr_python, "IndicConformer Python executable"),
        (asr_script, "IndicConformer script"),
        (asr_model, "IndicConformer model"),
    ):
        if not Path(path).is_file():
            raise FileNotFoundError(f"{label} not found: {path}")

    with tempfile.TemporaryDirectory(prefix="svara_reference_asr_") as temp_dir:
        output_path = Path(temp_dir) / "transcription.csv"
        command = [
            str(asr_python),
            str(asr_script),
            "--wav",
            str(audio_path),
            "--model-path",
            str(asr_model),
            "--lang-id",
            "mai",
            "--decoder",
            asr_decoder,
            "--output-file",
            str(output_path),
        ]
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            details = (completed.stderr or completed.stdout).strip()
            raise RuntimeError(
                "IndicConformer reference transcription failed"
                + (f": {details}" if details else ".")
            )
        if not output_path.is_file():
            raise RuntimeError(
                "IndicConformer reference transcription produced no output file."
            )

        with output_path.open("r", encoding="utf-8", newline="") as result_file:
            rows = list(csv.DictReader(result_file))
        transcript = rows[0].get("transcript_rnnt", "").strip() if rows else ""
        if not transcript:
            raise RuntimeError(
                "IndicConformer returned an empty transcript for the reference audio."
            )
        return transcript


def _load_whisper_pipeline(
    model_name: str,
    device=None,
):
    try:
        from transformers import pipeline
    except ImportError as exc:
        raise ImportError(
            "Whisper reference transcription requires torch and transformers "
            "in the active TTS environment."
        ) from exc

    selected_device = device or detect_device()
    pipeline_device = 0 if selected_device.type == "cuda" else -1
    print(f"[ASR] Loading Whisper model: {model_name}")
    return pipeline(
        "automatic-speech-recognition",
        revision=eval_config.hf_revision(model_name),
        model=model_name,
        device=pipeline_device,
    )


def _detect_whisper_language(
    audio_path: str | Path,
    asr_pipeline,
) -> tuple[str | None, str | None]:
    """Detect the reference language using Whisper's language logits."""
    import librosa
    import torch

    samples, sample_rate = librosa.load(str(audio_path), sr=16000, mono=True)
    feature_inputs = asr_pipeline.feature_extractor(
        samples,
        sampling_rate=sample_rate,
        return_tensors="pt",
    )
    model = asr_pipeline.model
    model_dtype = next(model.parameters()).dtype
    input_features = feature_inputs.input_features.to(
        device=model.device,
        dtype=model_dtype,
    )

    with torch.no_grad():
        detected_ids = model.detect_language(
            input_features=input_features,
        )

    language_ids = {
        asr_pipeline.tokenizer.convert_tokens_to_ids(f"<|{code}|>"): code
        for code in WHISPER_CODE_TO_LANGUAGE
    }
    detected_code = language_ids.get(int(detected_ids[0]))
    detected_language = (
        WHISPER_CODE_TO_LANGUAGE.get(detected_code)
        if detected_code is not None
        else None
    )
    return detected_code, detected_language


def _transcribe_with_whisper(
    audio_path: str | Path,
    language_code: str,
    model_name: str = DEFAULT_WHISPER_MODEL,
    device=None,
    asr_pipeline=None,
) -> str:
    """Transcribe a detected English, Hindi, or Tamil reference."""
    if asr_pipeline is None:
        asr_pipeline = _load_whisper_pipeline(model_name, device)
    asr_pipeline.tokenizer.clean_up_tokenization_spaces = False
    result = asr_pipeline(
        str(audio_path),
        generate_kwargs={"language": language_code, "task": "transcribe"},
    )
    transcript = result.get("text", "").strip() if isinstance(result, dict) else ""
    if not transcript:
        raise RuntimeError("Whisper returned an empty transcript for the reference audio.")
    return transcript


def get_clipped_reference_audio(
    audio_path: str | Path,
    max_reference_seconds: float = 6.0,
    temp_dir: str | Path | None = None,
) -> Path:
    """Return a path to audio clipped to max_reference_seconds if needed.

    If the audio is already shorter than max_reference_seconds or clipping is disabled (<= 0),
    returns the original audio_path. Otherwise, writes the clipped portion to a temporary WAV.
    """
    import soundfile as sf

    if max_reference_seconds is None or max_reference_seconds <= 0:
        return Path(audio_path)

    audio_path = Path(audio_path)
    info = sf.info(str(audio_path))
    if info.duration <= max_reference_seconds:
        return audio_path

    # Need clipping
    samples, sample_rate = sf.read(str(audio_path), dtype="float32", always_2d=True)
    samples = samples.mean(axis=1)
    max_samples = int(max_reference_seconds * sample_rate)
    clipped_samples = samples[:max_samples]

    if temp_dir is None:
        target_dir = Path(tempfile.gettempdir())
    else:
        target_dir = Path(temp_dir)
        target_dir.mkdir(parents=True, exist_ok=True)

    clipped_path = target_dir / f"clipped_ref_{audio_path.stem}_{max_reference_seconds:.1f}s.wav"
    sf.write(str(clipped_path), clipped_samples, sample_rate)
    print(
        f"[AUDIO] Clipped reference audio from {info.duration:.2f}s to {max_reference_seconds:.2f}s: {clipped_path}"
    )
    return clipped_path


def transcribe_reference_audio(
    audio_path: str | Path,
    target_language: str,
    *,
    asr_python: str | Path = DEFAULT_ASR_PYTHON,
    asr_script: str | Path = DEFAULT_ASR_SCRIPT,
    asr_model: str | Path = DEFAULT_ASR_MODEL,
    whisper_model: str = DEFAULT_WHISPER_MODEL,
    device=None,
) -> str:
    """Detect and transcribe the reference language independently of TTS text."""
    whisper = _load_whisper_pipeline(whisper_model, device)
    detected_code, detected_language = _detect_whisper_language(audio_path, whisper)
    if detected_language is not None:
        print(
            f"[ASR] Reference language detected as {detected_language} "
            f"({detected_code}) by Whisper; TTS language is {target_language}."
        )
        return _transcribe_with_whisper(
            audio_path,
            detected_code,
            whisper_model,
            device,
            asr_pipeline=whisper,
        )

    print(
        "[ASR] Reference is not detected as English, Hindi, or Tamil; "
        "assuming Maithili and using IndicConformer."
    )
    return _transcribe_with_indicconformer(
        audio_path,
        asr_python,
        asr_script,
        asr_model,
    )


class SvaraTTSInference:
    def __init__(
        self,
        model_name: str = MODEL_NAME,
        device=None,
        preprocess_reference_audio: bool = REFERENCE_PREPROCESSING_DEFAULT,
        adapter_path: str | Path | None = None,
    ):
        import torch
        from peft import PeftModel
        from snac import SNAC
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = device or detect_device()
        self.model_name = model_name
        self.preprocess_reference_audio = preprocess_reference_audio
        self.adapter_path = Path(adapter_path) if adapter_path else None
        self.hf_token = os.getenv("HF_TOKEN")

        tokenizer_source = self.adapter_path if self.adapter_path else model_name
        print(f"Loading tokenizer for {tokenizer_source}...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(tokenizer_source),
            token=self.hf_token,
            revision=eval_config.hf_revision(tokenizer_source),
        )

        print(f"Loading model {model_name} on {self.device}...")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, token=self.hf_token, revision=eval_config.hf_revision(model_name)
        )
        self.model.to(self.device)
        if self.adapter_path:
            print(f"Loading LoRA adapter from {self.adapter_path}...")
            self.model = PeftModel.from_pretrained(
                self.model,
                str(self.adapter_path),
            )
        self.model.eval()

        print(f"Loading SNAC model {SNAC_MODEL_NAME} on {self.device}...")
        self.snac_model = SNAC.from_pretrained(
            SNAC_MODEL_NAME, revision=eval_config.hf_revision(SNAC_MODEL_NAME)
        )
        self.snac_model.to(self.device)
        self.snac_model.eval()

    def build_prompt(self, text: str, language: str, gender: str) -> str:
        voice = f"{language} ({gender})"
        formatted_text = f"<|audio|> {voice}: {text}<|eot_id|>"
        return "<custom_token_3>" + formatted_text + "<custom_token_4><custom_token_5>"

    def _build_clone_prompt(self, text: str, audio_tokens: list[int], transcript: str | None = None):
        """Build the reference-audio prompt used by the repository's API."""
        import torch

        blocks = [torch.tensor([[128000]], dtype=torch.int64)]

        if transcript and transcript.strip():
            transcript_ids = self.tokenizer(
                transcript, return_tensors="pt", add_special_tokens=False
            ).input_ids
            blocks.append(torch.cat([
                torch.tensor([[128259]], dtype=torch.int64),
                torch.tensor([[156939]], dtype=torch.int64),
                transcript_ids,
                torch.tensor([[128260, 128009]], dtype=torch.int64),
            ], dim=1))

        reference_ids = torch.tensor([audio_tokens], dtype=torch.int64)
        blocks.append(torch.cat([
            torch.tensor([[128261, 128257]], dtype=torch.int64),
            reference_ids,
            torch.tensor([[128258, 128262, 128009]], dtype=torch.int64),
        ], dim=1))

        target_ids = self.tokenizer(
            text, return_tensors="pt", add_special_tokens=False
        ).input_ids
        blocks.append(torch.cat([
            torch.tensor([[128259, 156939]], dtype=torch.int64),
            target_ids,
            torch.tensor([[128260, 128009, 128261, 128257]], dtype=torch.int64),
        ], dim=1))
        return torch.cat(blocks, dim=1)

    @staticmethod
    def _preprocess_reference_audio(samples, sample_rate: int):
        """Clean a reference recording before extracting voice-cloning tokens."""
        import librosa
        import noisereduce as nr
        import numpy as np

        if samples.size == 0:
            raise ValueError("Reference audio is empty.")

        cleaned = nr.reduce_noise(
            y=samples,
            sr=sample_rate,
            stationary=False,
            prop_decrease=0.8,
        )

        speech_intervals = librosa.effects.split(cleaned, top_db=30)
        if len(speech_intervals):
            keep_pause_samples = int(0.15 * sample_rate)
            min_gap_samples = int(0.6 * sample_rate)
            pieces = [cleaned[speech_intervals[0][0]:speech_intervals[0][1]]]
            for previous, current in zip(speech_intervals, speech_intervals[1:]):
                gap_start, gap_end = previous[1], current[0]
                gap_length = gap_end - gap_start
                if gap_length > min_gap_samples:
                    pieces.append(np.zeros(keep_pause_samples, dtype=cleaned.dtype))
                else:
                    pieces.append(cleaned[gap_start:gap_end])
                pieces.append(cleaned[current[0]:current[1]])
            cleaned = np.concatenate(pieces)

        peak = float(np.max(np.abs(cleaned), initial=0.0))
        target_peak = 10 ** (-1.0 / 20)
        if peak > target_peak:
            cleaned = cleaned * (target_peak / peak)
        return cleaned.astype(np.float32, copy=False)

    def _encode_reference_audio(
        self, audio_path: str | Path, max_reference_seconds: float = 6.0
    ) -> list[int]:
        """Encode a reference recording into Svara's offset SNAC tokens.

        If the reference audio exceeds `max_reference_seconds` (default: 6.0s),
        it is automatically truncated to keep the prompt compact and prevent attention drift.
        """
        import numpy as np
        import torch

        audio_path = Path(audio_path)
        try:
            import soundfile as sf

            samples, sample_rate = sf.read(str(audio_path), dtype="float32", always_2d=True)
            samples = samples.mean(axis=1)
        except (ImportError, RuntimeError, OSError):
            # Use the system FFmpeg when libsndfile cannot read the format.
            command = [
                "ffmpeg", "-v", "error", "-i", str(audio_path),
                "-f", "f32le", "-ac", "1", "-ar", str(SAMPLE_RATE), "pipe:1",
            ]
            try:
                result = subprocess.run(command, check=True, capture_output=True)
            except (FileNotFoundError, subprocess.CalledProcessError) as exc:
                raise RuntimeError(
                    "Could not read reference audio. Install soundfile or FFmpeg."
                ) from exc
            samples = np.frombuffer(result.stdout, dtype=np.float32)
            sample_rate = SAMPLE_RATE

        waveform = torch.from_numpy(np.asarray(samples, dtype=np.float32))
        waveform = waveform.to(device=self.device, dtype=torch.float32)
        if sample_rate != SAMPLE_RATE:
            target_length = round(waveform.numel() * SAMPLE_RATE / sample_rate)
            waveform = torch.nn.functional.interpolate(
                waveform.view(1, 1, -1),
                size=target_length,
                mode="linear",
                align_corners=False,
            ).view(-1)

        if self.preprocess_reference_audio:
            samples = self._preprocess_reference_audio(
                waveform.detach().to("cpu").numpy(),
                SAMPLE_RATE,
            )
            waveform = torch.from_numpy(samples).to(
                device=self.device, dtype=torch.float32
            )

        # ── Automatically clip reference audio to max_reference_seconds ────────
        if max_reference_seconds and max_reference_seconds > 0:
            max_samples = int(max_reference_seconds * SAMPLE_RATE)
            if waveform.numel() > max_samples:
                original_duration = waveform.numel() / SAMPLE_RATE
                waveform = waveform[:max_samples]
                print(
                    f"[AUDIO] Clipped reference audio from {original_duration:.2f}s "
                    f"to {max_reference_seconds:.2f}s for optimal voice cloning."
                )

        with torch.no_grad():
            # SNAC expects audio shaped as (batch, channels, samples).
            codes = self.snac_model.encode(waveform.unsqueeze(0).unsqueeze(0))

        offsets = [128266 + (i * 4096) for i in range(7)]
        audio_tokens = []
        for i in range(codes[0].shape[1]):
            audio_tokens.extend([
                int(codes[0][0][i]) + offsets[0],
                int(codes[1][0][2 * i]) + offsets[1],
                int(codes[2][0][4 * i]) + offsets[2],
                int(codes[2][0][4 * i + 1]) + offsets[3],
                int(codes[1][0][2 * i + 1]) + offsets[4],
                int(codes[2][0][4 * i + 2]) + offsets[5],
                int(codes[2][0][4 * i + 3]) + offsets[6],
            ])
        return audio_tokens

    def generate_audio_from_text(
        self,
        text: str,
        language: str,
        gender: str,
        reference_audio: str | Path | None = None,
        reference_transcript: str | None = None,
        max_new_tokens: int = 800,
        do_sample: bool = True,
        temperature: float = 0.7,
        top_p: float = 0.95,
        repetition_penalty: float = 1.2,
        max_reference_seconds: float = 6.0,
        add_reference_prompt_padding: bool = True,
    ):
        """Generate 24 kHz audio; optionally disable reference prompt padding or clipping."""
        import numpy as np
        import torch

        if reference_audio is not None:
            audio_tokens = self._encode_reference_audio(
                reference_audio, max_reference_seconds=max_reference_seconds
            )
            if add_reference_prompt_padding and text and not text.startswith(" "):
                text = f"  {text.lstrip()}"
            modified_input_ids = self._build_clone_prompt(
                text, audio_tokens, reference_transcript
            ).to(self.device)
        else:
            prompt = self.build_prompt(text, language, gender)
            input_ids = self.tokenizer(prompt, return_tensors="pt").input_ids
            start_token = torch.tensor([[128259]], dtype=torch.int64)
            end_tokens = torch.tensor([[128009, 128260, 128261, 128257]], dtype=torch.int64)
            modified_input_ids = torch.cat([start_token, input_ids, end_tokens], dim=1)
            modified_input_ids = modified_input_ids.to(self.device)

        generation_kwargs = {
            "input_ids": modified_input_ids,
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "repetition_penalty": repetition_penalty,
            "num_return_sequences": 1,
            "eos_token_id": 128258,
        }
        if do_sample:
            generation_kwargs.update(temperature=temperature, top_p=top_p)

        with torch.no_grad():
            generated_ids = self.model.generate(**generation_kwargs)

        snac_tokens = self._extract_snac_tokens(generated_ids)
        audio_waveform = self._decode_snac_tokens(snac_tokens)
        audio_array = audio_waveform.detach().squeeze().to("cpu").numpy()
        return np.asarray(audio_array, dtype=np.float32)

    def _extract_snac_tokens(self, generated_ids: torch.Tensor) -> list[int]:
        START_OF_SPEECH_TOKEN = 128257
        END_OF_SPEECH_TOKEN = 128258
        AUDIO_CODE_BASE_OFFSET = 128266
        AUDIO_CODE_MAX = AUDIO_CODE_BASE_OFFSET + (7 * 4096) - 1

        row = generated_ids[0]
        token_indices = (row == START_OF_SPEECH_TOKEN).nonzero(as_tuple=True)[0]

        if len(token_indices) == 0:
            raise ValueError("No speech tokens found in generated output.")

        start_idx = token_indices[-1].item() + 1
        audio_tokens = row[start_idx:]
        audio_tokens = audio_tokens[audio_tokens != END_OF_SPEECH_TOKEN]
        audio_tokens = audio_tokens[audio_tokens != 128263]  # PAD token

        valid_mask = (audio_tokens >= AUDIO_CODE_BASE_OFFSET) & (audio_tokens <= AUDIO_CODE_MAX)
        audio_tokens = audio_tokens[valid_mask]

        snac_tokens = [int(token) - AUDIO_CODE_BASE_OFFSET for token in audio_tokens.tolist()]
        new_length = (len(snac_tokens) // 7) * 7
        return snac_tokens[:new_length]

    def _decode_snac_tokens(self, snac_tokens: list[int]):
        import torch

        codes_lvl = [[] for _ in range(3)]
        llm_codebook_offsets = [i * 4096 for i in range(7)]

        for i in range(0, len(snac_tokens), 7):
            codes_lvl[0].append(snac_tokens[i] - llm_codebook_offsets[0])
            codes_lvl[1].append(snac_tokens[i + 1] - llm_codebook_offsets[1])
            codes_lvl[1].append(snac_tokens[i + 4] - llm_codebook_offsets[4])
            codes_lvl[2].append(snac_tokens[i + 2] - llm_codebook_offsets[2])
            codes_lvl[2].append(snac_tokens[i + 3] - llm_codebook_offsets[3])
            codes_lvl[2].append(snac_tokens[i + 5] - llm_codebook_offsets[5])
            codes_lvl[2].append(snac_tokens[i + 6] - llm_codebook_offsets[6])

        hierarchical_codes = []
        for lvl_codes in codes_lvl:
            tensor = torch.tensor(lvl_codes, dtype=torch.long, device=self.device).unsqueeze(0)
            hierarchical_codes.append(tensor)

        with torch.no_grad():
            audio_hat = self.snac_model.decode(hierarchical_codes)
        return audio_hat


def save_wave_file(audio_array, output_path: str | Path) -> None:
    import numpy as np

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    waveform = np.asarray(audio_array, dtype=np.float32).reshape(-1)
    waveform = np.clip(waveform, -1.0, 1.0)
    pcm = np.int16(waveform * 32767.0)

    with wave.open(str(output_path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(SAMPLE_RATE)
        wav_file.writeframes(pcm.tobytes())


def resolve_output_path(output_arg: str | None, language: str, gender: str, text: str) -> Path:
    base_dir = Path(output_arg) if output_arg else Path("output")

    if output_arg and output_arg.endswith(os.sep) or output_arg and Path(output_arg).suffix == "":
        base_dir = Path(output_arg)
    elif output_arg is None:
        base_dir = Path("output")

    if base_dir.suffix.lower() == ".wav":
        base_dir.parent.mkdir(parents=True, exist_ok=True)
        return base_dir

    base_dir.mkdir(parents=True, exist_ok=True)

    safe_text = re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")
    safe_text = safe_text[:40] if safe_text else "speech"
    filename = f"svara_{language.lower()}_{gender.lower()}_{safe_text}.wav"
    return base_dir / filename


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate speech with the Svara TTS model.")
    parser.add_argument("--text", type=str, default="आज का मौसम बहुत अच्छा है। आप कैसे हैं? <happy>", help="Text to synthesize.")
    parser.add_argument(
        "--language", type=str, choices=SUPPORTED_LANGUAGES, default=None,
        help=(
            "Language for the voice. If omitted, IndicLID will automatically detect "
            "the language from the input text."
        ),
    )
    parser.add_argument("--gender", type=str, choices=["Female", "Male"], default="Female", help="Gender for the voice.")
    parser.add_argument("--output", type=str, default=None, help="Output WAV file path or directory. Defaults to ./output/")
    parser.add_argument("--reference-audio", type=Path, default=None, help="Reference WAV/audio file for zero-shot voice cloning.")
    parser.add_argument("--reference-transcript", type=str, default=None, help="Optional transcript of the reference audio.")
    parser.add_argument(
        "--no-reference-asr",
        action="store_true",
        help="Do not automatically transcribe reference audio when --reference-transcript is omitted.",
    )
    parser.add_argument(
        "--asr-python",
        type=Path,
        default=Path(DEFAULT_ASR_PYTHON),
        help="Python executable for the IndicConformer environment.",
    )
    parser.add_argument(
        "--asr-script",
        type=Path,
        default=Path(DEFAULT_ASR_SCRIPT),
        help="IndicConformer inference script.",
    )
    parser.add_argument(
        "--asr-model",
        type=Path,
        default=Path(DEFAULT_ASR_MODEL),
        help="IndicConformer Maithili checkpoint.",
    )
    parser.add_argument(
        "--whisper-model",
        type=str,
        default=DEFAULT_WHISPER_MODEL,
        help="Hugging Face Whisper model for English, Hindi, and Tamil references.",
    )
    parser.add_argument(
        "--no-reference-preprocessing",
        action="store_true",
        help="Disable denoising, long-silence removal, and peak protection for reference audio.",
    )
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
    parser.add_argument("--max-new-tokens", type=int, default=2400, help="Maximum speech tokens to generate. Larger values allow longer audio; default: 2400.")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature (default: 0.7).")
    parser.add_argument("--top-p", type=float, default=0.95, help="Nucleus sampling probability (default: 0.95).")
    parser.add_argument(
        "--no-sample",
        action="store_true",
        help="Disable sampling and use deterministic greedy generation.",
    )
    parser.add_argument("--normalize", action="store_true", help="Normalize text with Indic Text Normalization before TTS.")
    parser.add_argument("--normalizer-python", type=str, default=DEFAULT_TN_PYTHON, help="Python executable from the indic_tn environment.")
    parser.add_argument("--normalizer-script", type=Path, default=None, help="Optional path to the Indic TN bridge script.")
    parser.add_argument("--model-name", type=str, default=MODEL_NAME, help="HF model repository.")
    parser.add_argument("--device", type=str, default=None, choices=["cpu", "cuda", "mps"], help="Force a device. Defaults to auto detection.")
    parser.add_argument(
        "--no-auto-detect",
        action="store_true",
        help="Disable IndicLID auto language detection. Requires --language to be set explicitly.",
    )
    parser.add_argument(
        "--indiclid-path",
        type=str,
        default=INDICLID_INFERENCE_DIR,
        help="Path to the indiclid/Inference directory containing the IndicLID models.",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be greater than 0")
    if args.temperature <= 0:
        parser.error("--temperature must be greater than 0")
    if not 0 < args.top_p <= 1:
        parser.error("--top-p must be between 0 and 1")

    # ── Validate: if auto-detect is disabled, language must be explicit ───────
    if args.no_auto_detect and args.language is None:
        parser.error("--no-auto-detect requires --language to be set explicitly.")

    try:
        import snac  # noqa: F401
    except ImportError:
        print("Missing dependency: 'snac'. Install it with: pip install snac", file=sys.stderr)
        return 1

    try:
        import transformers  # noqa: F401
    except ImportError:
        print("Missing dependency: 'transformers'. Install it with: pip install transformers", file=sys.stderr)
        return 1

    try:
        import torch

        # ── Step 1: Determine language ────────────────────────────────────────
        print("=" * 60)
        if args.language is not None:
            # User explicitly provided a language — use it directly
            language = args.language
            print(f"[LID] Language : {language}  (manually specified via --language)")
        elif args.no_auto_detect:
            language = INDICLID_FALLBACK_LANGUAGE
            print(f"[LID] Auto-detect disabled. Using fallback language: {language}")
        else:
            # Auto-detect using IndicLID
            svara_lang, raw_code, confidence, lid_model_used = detect_language(
                args.text, indiclid_dir=args.indiclid_path
            )
            language = svara_lang
            print(f"[LID] Detected : {raw_code}  →  {language}")
            print(f"[LID] Confidence : {confidence:.4f}  (via {lid_model_used})")
        print("=" * 60)

        # ── Step 2: Load TTS model ────────────────────────────────────────────
        device = detect_device() if args.device is None else torch.device(args.device)
        print(f"[TTS] Device   : {device}")
        print(f"[TTS] Model    : {args.model_name}")
        model = SvaraTTSInference(
            model_name=args.model_name,
            device=device,
            preprocess_reference_audio=not args.no_reference_preprocessing,
        )

        if args.reference_audio is not None and not args.reference_audio.is_file():
            raise FileNotFoundError(f"Reference audio file not found: {args.reference_audio}")

        # ── Step 3: Reference audio handling & transcription ──────────────────
        reference_audio_path = args.reference_audio
        reference_transcript = args.reference_transcript
        if reference_audio_path is not None:
            # Clip reference audio first so audio and ASR transcript match 1:1
            if args.max_reference_seconds and args.max_reference_seconds > 0:
                reference_audio_path = get_clipped_reference_audio(
                    reference_audio_path,
                    max_reference_seconds=args.max_reference_seconds,
                )

            if reference_transcript and reference_transcript.strip():
                print("[ASR] Using explicitly supplied --reference-transcript.")
            elif not args.no_reference_asr:
                reference_transcript = transcribe_reference_audio(
                    reference_audio_path,
                    language,
                    asr_python=args.asr_python,
                    asr_script=args.asr_script,
                    asr_model=args.asr_model,
                    whisper_model=args.whisper_model,
                    device=device,
                )
                print(f"[ASR] Reference transcript: {reference_transcript}")
            else:
                print("[ASR] Automatic reference transcription disabled.")

        # ── Step 4: Text normalization (optional) ─────────────────────────────
        tts_text = args.text
        if args.normalize:
            print(f"[TN]  Normalizing text for language: {language}")
            tts_text = normalize_text_with_indic_tn(
                args.text,
                language,
                args.normalizer_python,
                args.normalizer_script,
            )
            print(f"[TN]  Original text  : {args.text}")
            print(f"[TN]  Normalized text: {tts_text}")

        tts_text = f"  {tts_text.lstrip()}"

        # ── Step 5: Verbose synthesis summary ────────────────────────────────
        print("=" * 60)
        print(f"[TTS] Language : {language}")
        print(f"[TTS] Gender   : {args.gender}")
        print(f"[TTS] Text     : {tts_text}")
        if args.reference_audio:
            print(f"[TTS] Mode     : Voice Cloning  (reference: {reference_audio_path})")
            if reference_transcript:
                print(f"[TTS] Ref. transcript: {reference_transcript}")
        else:
            print(f"[TTS] Mode     : Standard TTS")
            print(f"[TTS] Voice    : {language} ({args.gender})")
        print(f"[TTS] Max tokens: {args.max_new_tokens}")
        print("=" * 60)
        print("[TTS] Generating audio…")

        # ── Step 6: Generate ──────────────────────────────────────────────────
        audio = model.generate_audio_from_text(
            tts_text,
            language,
            args.gender,
            reference_audio=reference_audio_path,
            reference_transcript=reference_transcript,
            max_new_tokens=args.max_new_tokens,
            do_sample=not args.no_sample,
            temperature=args.temperature,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            max_reference_seconds=args.max_reference_seconds,
        )

        # ── Step 7: Save ──────────────────────────────────────────────────────
        output_path = resolve_output_path(args.output, language, args.gender, args.text)
        save_wave_file(audio, output_path)
        duration = len(audio) / SAMPLE_RATE
        print("=" * 60)
        print(f"[TTS] ✓ Saved audio to : {output_path}")
        print(f"[TTS] ✓ Duration       : {duration:.2f} seconds")
        print("=" * 60)
        return 0

    except Exception as exc:  # pragma: no cover - CLI error surface
        print(f"Error generating speech: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
