import numpy as np
import audio_utils as au
from preprocess_pipeline import enforce_bounds, assemble_anchor, _bool_to_segments

SR = 44100


def tone(f, s=2.0, sr=SR, a=0.3):
    t = np.arange(int(s * sr)) / sr
    return (a * np.sin(2 * np.pi * f * t)).astype(np.float32)


def rms(x):
    return float(np.sqrt(np.mean(x ** 2)))


def test_hpf_removes_20hz_keeps_200hz():
    lo, hi = tone(20), tone(200)
    mid = slice(SR // 2, -SR // 2)
    assert rms(au.highpass(lo, SR)[mid]) < 0.05 * rms(lo[mid])     # >= 26 dB attenuation at 20 Hz
    assert abs(rms(au.highpass(hi, SR)[mid]) / rms(hi[mid]) - 1) < 0.02


def test_lufs_target_and_limiter_ceiling():
    rng = np.random.default_rng(0)
    y = (rng.standard_normal(SR * 3) * 0.05).astype(np.float32)
    y[1000:1100] = 0.99                                            # transient that must be limited
    out = au.loudness_normalize(y, SR)
    assert abs(au.lufs(out, SR) - (-23.0)) <= 0.5
    assert np.max(np.abs(out)) <= 0.89125
    assert au.true_peak(out) <= 0.89125


def test_soft_limiter_never_exceeds_ceiling():
    x = np.linspace(-3, 3, 10001).astype(np.float32)
    assert np.max(np.abs(au.soft_limiter(x))) <= 0.89125
    small = np.array([0.1, -0.3], np.float32)
    assert np.allclose(au.soft_limiter(small), small)


def test_segment_bounds():
    y16 = np.random.default_rng(1).standard_normal(16000 * 40).astype(np.float32) * 0.1
    segs = [(0.0, 1.0), (1.3, 3.0), (5.0, 25.0), (26.0, 27.0)]
    kept, dropped = enforce_bounds(segs, y16)
    for a, b in kept:
        assert 2.5 <= b - a <= 12.0
    assert all(b - a < 2.5 for a, b in dropped)


def test_fallback_vad_rules():
    m = np.array([0] * 10 + [1] * 50 + [0] * 5 + [1] * 50 + [0] * 30, bool)   # 30 ms frames, 150 ms gap < 400 ms
    segs = _bool_to_segments(m, 0.03, len(m) * 0.03)
    assert len(segs) == 1


def test_anchor_10_to_12s():
    sr = 24000
    segs = [{"idx": i, "t0": i * 5.0, "audio": np.ones(int(d * sr), np.float32) * 0.1, "passed": True, "Q": q}
            for i, (d, q) in enumerate([(4.0, 4.0), (3.0, 3.9), (5.0, 4.2), (2.6, 3.0), (6.0, 4.1)])]
    a, used = assemble_anchor(segs, sr, [])
    assert 10.0 <= len(a) / sr <= 12.0, len(a) / sr


def test_anchor_truncation_cuts_at_pause():
    from preprocess_pipeline import cut_at_pause
    sr = 16000
    y = np.ones(sr * 5, np.float32) * 0.3
    y[int(4.0 * sr):int(4.1 * sr)] = 0.0                  # a pause at 4.0-4.1 s
    out = cut_at_pause(y, sr, 4.5)
    assert 4.0 * sr <= len(out) <= 4.1 * sr
