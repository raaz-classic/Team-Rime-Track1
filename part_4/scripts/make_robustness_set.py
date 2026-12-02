#!/usr/bin/env python
"""Build a deliberately broken manifest to test that every clip still gets valid output.

  python scripts/make_robustness_set.py <good manifest.csv> <out_dir>
"""
import os
import shutil
import sys

import numpy as np
import pandas as pd
import soundfile as sf


def main(src, out):
    base = os.path.dirname(os.path.abspath(src))
    os.makedirs(os.path.join(out, "audio"), exist_ok=True)
    m = pd.read_csv(src, dtype=str, keep_default_na=False)
    for c in ("audio_path", "reference_audio_path"):
        m[c] = [p if (not p or os.path.isabs(p)) else os.path.join(base, p) for p in m[c]]
    hi = m[m["language"].str.lower().str.startswith("h")].iloc[0]
    ta = m[m["language"].str.lower().str.startswith("t")].iloc[0]
    A = lambda n: os.path.join(out, "audio", n)  # noqa: E731
    open(A("corrupt.wav"), "wb").write(os.urandom(3000))
    sf.write(A("empty.wav"), np.zeros(0, dtype=np.float32), 16000)
    sf.write(A("tiny.wav"), (0.1 * np.random.RandomState(0).randn(1600)).astype(np.float32), 16000)
    sf.write(A("silent.wav"), np.zeros(32000, dtype=np.float32), 16000)
    w, sr = sf.read(hi["audio_path"], dtype="float32")
    import librosa
    w44 = librosa.resample(w if w.ndim == 1 else w.mean(1), orig_sr=sr, target_sr=44100)
    sf.write(A("stereo44k.flac"), np.stack([w44, 0.5 * w44], 1), 44100)
    shutil.copy(hi["audio_path"], A("relative.wav"))
    rows = [
        dict(hi, clip_id="rb_missing_audio", audio_path=A("does_not_exist.wav")),
        dict(hi, clip_id="rb_corrupt_audio", audio_path=A("corrupt.wav")),
        dict(hi, clip_id="rb_empty_audio", audio_path=A("empty.wav")),
        dict(ta, clip_id="rb_tiny_audio", audio_path=A("tiny.wav")),
        dict(ta, clip_id="rb_silent_audio", audio_path=A("silent.wav")),
        dict(hi, clip_id="rb_stereo_44k_flac", audio_path=A("stereo44k.flac")),
        dict(hi, clip_id="rb_relative_path", audio_path="audio/relative.wav"),
        dict(hi, clip_id="rb_no_reference", reference_audio_path=""),
        dict(ta, clip_id="rb_bad_reference", reference_audio_path=A("corrupt.wav")),
        dict(ta, clip_id="rb_language_caps", language="  TAMIL "),
        dict(ta, clip_id="rb_language_unknown", language="xx"),
        dict(hi, clip_id="rb_empty_text", text=""),
        dict(hi, clip_id="rb_half_minimal_pair", contrast=""),
        dict(hi, clip_id="rb_target_not_in_text", target_word="कमल", contrast="कमाल"),
        dict(ta, clip_id="rb_no_minimal_pair", target_word="", contrast=""),
    ]
    good = pd.concat([m[m["language"].str.lower().str.startswith(L)].head(3) for L in ("h", "t")])
    r = pd.concat([good, pd.DataFrame(rows)], ignore_index=True)  # 6 normal clips + the broken ones
    r.to_csv(os.path.join(out, "manifest.csv"), index=False)
    print(f"{len(r)} rows ({len(rows)} broken) -> {out}/manifest.csv")


if __name__ == "__main__":
    main(*sys.argv[1:3])
