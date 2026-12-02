import os

import pytest

os.environ.setdefault("WANDB_MODE", "disabled")
ui = pytest.importorskip("f5_tts.infer.utils_infer")


def test_duration_patch_replaces_byte_count():
    from engines import _patch_f5_duration
    assert _patch_f5_duration() == "char_count (patched)"
    names = ui.infer_batch_process.__code__.co_names
    assert "_rime_char_count" in names
    # script-neutral: same count for one Latin and one Devanagari letter, unlike UTF-8 bytes (1 vs 3)
    assert ui._rime_char_count("a") == ui._rime_char_count("क") == 1
