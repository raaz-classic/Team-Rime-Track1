import numpy as np
import guards

SR = 24000
TEXT = "Hello, your O T P is four eight two nine one zero."


def speechlike(seconds=3.5, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR)) / SR
    f0 = 120 + 30 * np.sin(2 * np.pi * 0.7 * t) + 10 * rng.standard_normal(len(t)).cumsum() / len(t)
    env = np.abs(np.sin(2 * np.pi * 2.3 * t + rng.uniform(0, 6))) * (0.5 + 0.5 * rng.random(len(t)) ** 8)
    env = np.convolve(env, np.ones(2400) / 2400, mode="same") * (1 + 0.6 * np.sin(2 * np.pi * 0.31 * t + 1.3))
    return (0.2 * env * np.sin(2 * np.pi * np.cumsum(f0) / SR)).astype(np.float32)


def test_clean_passes():
    r, _ = guards.check(speechlike(), SR, TEXT)
    assert r.passed, r.reasons


def test_rejects_clipped():
    y = speechlike(); y[5000:5200] = 1.0
    r, _ = guards.check(y, SR, TEXT)
    assert not r.passed and any("clipping" in x for x in r.reasons)


def test_rejects_silent():
    r, _ = guards.check(np.zeros(SR * 3, np.float32), SR, TEXT)
    assert not r.passed and "silence" in r.reasons


def test_rejects_nan():
    y = speechlike(); y[10] = np.nan
    r, _ = guards.check(y, SR, TEXT)
    assert "nan_or_inf" in r.reasons


def test_rejects_looped_audio():
    chunk = speechlike(0.8, seed=3)
    y = np.tile(chunk, 6)                       # 4.8 s of an exactly repeated 0.8 s chunk
    r, _ = guards.check(y, SR, TEXT)
    assert not r.passed and any("loop" in x for x in r.reasons), r.metrics


def test_rejects_token_loop_and_bad_codebook():
    frame = [128266 + i * 4096 + 5 for i in range(7)]
    looped = [t - 128266 for t in frame] * 40
    r, _ = guards.check(speechlike(), SR, TEXT, snac=looped)
    assert any("token_loop" in x for x in r.reasons)
    bad = [5000] * 14
    r, _ = guards.check(speechlike(), SR, TEXT, snac=bad)
    assert any("snac_range" in x for x in r.reasons)


def test_duration_bounds_reject_too_long():
    r, _ = guards.check(np.tile(speechlike(3.0, 1), 8), SR, TEXT)
    assert any("duration" in x for x in r.reasons)


def test_never_drop_everything():
    rs = [guards.GuardResult(False, ["silence"], {}), guards.GuardResult(False, ["a", "b"], {})]
    keep = guards.select_survivors(rs)
    assert keep == [0] and "KEPT_DESPITE_FAILURE" in rs[0].reasons[-1]


def test_rerank_picks_known_best():
    import rerank
    raw = {"ecapa": np.array([0.30, 0.10, 0.50, 0.20]), "asr": np.array([0.20, 0.05, 0.40, 0.30]),
           "nisqa": np.array([0.30, 0.20, 0.10, 0.40]), "prosody": np.array([1.0, 0.8, 0.2, 1.5])}
    total, norm = rerank.combine(raw)
    assert int(np.argmin(total)) == 1
    assert all(0 <= v.min() and v.max() <= 1 for v in norm.values())


def test_rerank_constant_term_ignored():
    import rerank
    raw = {"ecapa": np.array([0.2, 0.2]), "asr": np.array([0.5, 0.1]), "nisqa": np.array([0.3, 0.3]),
           "prosody": np.array([1.0, 1.0])}
    total, norm = rerank.combine(raw, normalization="minmax")
    assert np.all(norm["ecapa"] == 0) and int(np.argmin(total)) == 1


def test_absolute_normalisation_resists_outlier():
    """spk2_en en_04 (rerank's own terms): a Whisper-loop candidate (CER 11.3) must not hide the CER gap between a
    high-voice-match / bad-text take (CER 0.885) and a lower-voice-match / good-text take (CER 0.221)."""
    import rerank
    raw = {"ecapa": np.array([1 - 0.852, 1 - 0.557, 1 - 0.828]), "asr": np.array([0.885, 0.221, 11.287]),
           "nisqa": np.array([(5 - 2.896) / 4, (5 - 4.418) / 4, (5 - 2.352) / 4]), "prosody": np.array([0.5, 0.9, 0.6])}
    assert int(np.argmin(rerank.combine(raw, normalization="minmax")[0])) == 0     # old rule picks the bad-text take
    total, norm = rerank.combine(raw, normalization="absolute")
    assert int(np.argmin(total)) == 1 and all(0 <= v.min() and v.max() <= 1 for v in norm.values())


def test_whisper_loop_detector():
    import audio_utils as au
    loop = "Ember of Othone and Dr. Misha are always in the middle of the fight, " + "fighting, " * 200
    ok = "Your OTP is four eight two nine one zero and five hundred rupees have been credited to your account."
    assert au.compression_ratio(loop) > au.LOOP_CR > au.compression_ratio(ok)
