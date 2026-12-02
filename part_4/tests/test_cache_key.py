#!/usr/bin/env python
"""Cache identity must change when manifest, audio bytes or reference bytes change."""
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from part4.runner import chunk_cache_name, input_key  # noqa: E402


def main():
    assert chunk_cache_name("stage", "input", ["a", "b"]) == chunk_cache_name("stage", "input", ["a", "b"])
    assert chunk_cache_name("stage", "input", ["a", "b"]) != chunk_cache_name("stage", "input", ["a", "b", "c"])
    with tempfile.TemporaryDirectory() as d:
        manifest = os.path.join(d, "manifest.csv")
        audio = os.path.join(d, "audio.wav")
        ref = os.path.join(d, "reference.wav")
        open(manifest, "wb").write(b"clip_id,audio_path\nclip,audio.wav\n")
        open(audio, "wb").write(b"audio-v1")
        open(ref, "wb").write(b"reference-v1")
        clips = [{"audio_path": audio, "ref_path": ref}]
        initial = input_key(manifest, clips)
        open(audio, "wb").write(b"audio-v2")
        assert input_key(manifest, clips) != initial, "audio content did not invalidate cache"
        initial = input_key(manifest, clips)
        open(ref, "wb").write(b"reference-v2")
        assert input_key(manifest, clips) != initial, "reference content did not invalidate cache"
        initial = input_key(manifest, clips)
        open(manifest, "ab").write(b"\n")
        assert input_key(manifest, clips) != initial, "manifest content did not invalidate cache"
    print("ALL PASS")


if __name__ == "__main__":
    main()
