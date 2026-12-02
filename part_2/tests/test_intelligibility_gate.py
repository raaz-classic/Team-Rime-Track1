import numpy as np
import rerank


def test_gate_prefers_intelligible_take_for_english(monkeypatch):
    monkeypatch.setitem(rerank.R, "intelligibility_gate", {"langs": ["en"], "max_whisper_cer": 0.30})
    total = np.array([0.10, 0.30, 0.25])      # take 0: best voice score but unintelligible
    cers = [0.90, 0.10, 0.20]
    assert rerank.pick(total, cers, "en") == 2
    assert rerank.pick(total, cers, "hi") == 0  # other languages unchanged


def test_gate_falls_back_to_lowest_cer(monkeypatch):
    monkeypatch.setitem(rerank.R, "intelligibility_gate", {"langs": ["en"], "max_whisper_cer": 0.30})
    assert rerank.pick(np.array([0.1, 0.5, 0.4]), [0.9, 0.5, 0.6], "en") == 1
    assert rerank.pick(np.array([0.1, 0.5]), [None, None], "en") == 0
