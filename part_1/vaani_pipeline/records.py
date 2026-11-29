"""Processing of a single Vaani record: filters, LID, ASR and audio saving."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil

import numpy as np
import soundfile as sf

from . import asr as asr_inference
from . import config
from .audio import decode_audio
from .config import PipelinePaths
from .transcript import transcript_quality

logger = logging.getLogger(__name__)


def sha256_file(filepath):
    """SHA-256 of a file, read in 1 MiB chunks."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def process_record(row, source_index, seen_hashes, asr, paths: PipelinePaths):
    """Run one record through every filter.

    Checks run in this order and stop at the first failure: decode, duration,
    clipping, silence, hash/duplicate, LID, ASR confidence, repetition.
    ``seen_hashes`` is updated in place with every unique hash that reaches
    the duplicate check.

    Returns ``(audit_row, manifest_row)``; ``manifest_row`` is None for a
    rejected record. Accepted audio is copied to ``paths.audio_dir`` as
    ``<pair_id>.wav``.
    """
    temp_path = paths.temp_audio_path(source_index)

    audit = {
        "source_index": source_index,
        "decision": "REJECTED",
        "rejection_reason": "",
        "duration": None,
        "sample_rate": None,
        "peak_amplitude": None,
        "clipping_ratio": None,
        "silence_ratio": None,
        "audio_sha256": None,
        "lid_prediction": None,
        "lid_confidence": None,
        "lid_topk": None,
        "transcript": None,
        "word_count": None,
        "repetition_ratio": None,
        "mean_token_confidence": None,
        "token_count": None,
        "audio_path": None,
    }

    final_path = None

    def reject(reason):
        audit["decision"] = "REJECTED"
        audit["rejection_reason"] = reason
        return audit, None

    try:
        # 1. Decode audio
        audio_array, sample_rate, metadata = decode_audio(row)

        audio_array = np.asarray(audio_array).squeeze()

        if audio_array.size == 0:
            return reject("empty_or_undecodable_audio")

        duration = float(
            metadata.get("duration", len(audio_array) / sample_rate)
        )

        audit.update({
            "duration": duration,
            "sample_rate": int(sample_rate),
            "peak_amplitude": metadata.get("peak_amplitude"),
            "clipping_ratio": metadata.get("clipping_ratio"),
            "silence_ratio": metadata.get("silence_ratio"),
        })

        # 2. Duration filter
        if duration < config.MIN_DURATION:
            return reject("duration_below_5_seconds")

        if duration > config.MAX_DURATION:
            return reject("duration_above_30_seconds")

        # 3. Basic audio-quality filters
        clipping_ratio = float(metadata.get("clipping_ratio", 0.0))
        silence_ratio = float(metadata.get("silence_ratio", 0.0))

        if clipping_ratio > config.MAX_CLIPPING_RATIO:
            return reject("excessive_clipping")

        if silence_ratio > config.MAX_SILENCE_RATIO:
            return reject("excessive_silence")

        # Save temporary audio for hashing, LID and ASR
        sf.write(temp_path, audio_array, sample_rate)

        audio_hash = sha256_file(temp_path)
        audit["audio_sha256"] = audio_hash

        # 4. Duplicate check
        if audio_hash in seen_hashes:
            return reject("duplicate_audio")

        # Track every decoded unique audio, not only accepted audio
        seen_hashes.add(audio_hash)

        # 5. Language identification
        lid_result = asr.identify(temp_path)

        audit["lid_topk"] = json.dumps(
            [(str(lang), float(score)) for lang, score in lid_result],
            ensure_ascii=False,
        )

        if not lid_result:
            return reject("lid_failed_or_empty_result")

        lid_prediction = str(lid_result[0][0])
        lid_confidence = float(lid_result[0][1])

        audit["lid_prediction"] = lid_prediction
        audit["lid_confidence"] = lid_confidence

        if lid_prediction != config.EXPECTED_LANGUAGE:
            return reject("wrong_language_prediction")

        if lid_confidence <= config.MIN_LID_CONFIDENCE:
            return reject("low_maithili_lid_confidence")

        # 6. ASR and token confidence
        asr_result = asr_inference.transcribe_with_token_confidence(asr, temp_path)

        transcript = asr_result["transcript"]
        mean_confidence = asr_result["mean_token_confidence"]
        token_count = asr_result["token_count"]

        audit["transcript"] = transcript
        audit["mean_token_confidence"] = mean_confidence
        audit["token_count"] = token_count

        if not transcript.strip():
            return reject("empty_transcript")

        if mean_confidence <= config.MIN_TOKEN_CONFIDENCE:
            return reject("low_mean_token_confidence")

        # 7. Transcript repetition check
        quality = transcript_quality(transcript)

        word_count = quality.get("word_count")
        repetition_ratio = quality.get("repetition_ratio")

        audit["word_count"] = word_count
        audit["repetition_ratio"] = repetition_ratio

        if quality.get("empty", False):
            return reject("empty_transcript")

        if (
            repetition_ratio is not None
            and float(repetition_ratio) > config.MAX_REPETITION_RATIO
        ):
            return reject("excessive_repetition")

        # 8. Save accepted audio
        pair_id = "mai_" + audio_hash[:16]
        final_path = os.path.join(paths.audio_dir, pair_id + ".wav")

        shutil.copy2(temp_path, final_path)

        manifest_row = {
            "pair_id": pair_id,
            "transcript": transcript,
            "audio_path": final_path,
            "audio_sha256": audio_hash,
        }

        audit["decision"] = "ACCEPTED"
        audit["rejection_reason"] = ""
        audit["audio_path"] = final_path

        return audit, manifest_row

    except Exception as e:
        logger.warning("Source index %s rejected after an error: %s", source_index, e)
        audit["decision"] = "REJECTED"
        audit["rejection_reason"] = (
            "processing_error: " + str(e)[:300]
        )
        return audit, None

    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)
