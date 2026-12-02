import evaluate as ev
import rerank


def test_ps_norm_matches_ps_definition():
    assert ev.ps_norm("Hello,  World!") == "hello world"
    assert ev.ps_norm("है।") == "है"                     # danda is punctuation
    assert ev.ps_cer("Hello, World.", "hello world") == 0.0


def test_rerank_hypothesis_is_spoken_form():
    out = rerank.spoken_form("OTP 482910", "en")
    assert "482910" not in out and "four" in out
