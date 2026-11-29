"""Audio decoding and signal-level quality measurements."""

from __future__ import annotations

import numpy as np


def decode_audio(row):
    """Decode a Vaani row to mono float32 and measure basic quality.

    Returns ``(audio, sample_rate, metadata)`` where metadata holds
    ``duration``, ``peak_amplitude``, ``clipping_ratio`` and ``silence_ratio``.
    """
    decoded = row["audio"].get_all_samples()

    audio = decoded.data.detach().cpu().numpy()
    sr = int(decoded.sample_rate)

    if audio.ndim == 2:
        # Convert channels to mono
        if audio.shape[0] <= 8:
            audio = audio.mean(axis=0)
        else:
            audio = audio.mean(axis=1)

    if audio.ndim != 1:
        raise ValueError(f"Unexpected audio shape: {audio.shape}")

    audio = audio.astype(np.float32)

    if not np.isfinite(audio).all():
        raise ValueError("Audio contains NaN or infinite values")

    duration = len(audio) / sr

    peak = float(np.max(np.abs(audio))) if len(audio) else 0

    clipping_ratio = float(
        np.mean(np.abs(audio) >= 0.999)
    ) if len(audio) else 1

    # 20 ms frames
    frame_size = max(1, int(sr * 0.02))

    frames = [
        audio[i:i + frame_size]
        for i in range(0, len(audio), frame_size)
    ]

    rms_values = np.array([
        np.sqrt(np.mean(frame ** 2))
        for frame in frames if len(frame)
    ])

    silence_ratio = float(
        np.mean(rms_values < 1e-4)
    ) if len(rms_values) else 1

    return audio, sr, {
        "duration": duration,
        "peak_amplitude": peak,
        "clipping_ratio": clipping_ratio,
        "silence_ratio": silence_ratio,
    }
