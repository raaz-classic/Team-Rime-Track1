import run_all as ra


def test_ensemble_uses_engines_that_support_each_language():
    try:
        texts = ra.load_texts()
    except FileNotFoundError:   # fresh checkout (e.g. the A4000): build the sentence table in memory
        import text_pipeline
        texts = {d["id"]: d for d in text_pipeline.run()}
    if not ra.CFG["engines"].get("ensemble"):
        return
    spk = ["spk1_hi"]
    indic = {(j[1], j[2]) for j in ra.jobs_for("indicf5", "LITE", texts, spk)}
    english_f5 = {(j[1], j[2]) for j in ra.jobs_for("english_f5", "LITE", texts, spk)}
    sv = {(j[1], j[2]) for j in ra.jobs_for("svara_ft", "LITE", texts, spk)}
    for sid in ra.CFG["lite"]["subset"]:
        lang = texts[sid]["language"]
        assert (sid, "final" if texts[sid]["engine"] == "indicf5" else "final_alt") in indic if lang in {"hi", "ta"} else (sid, "final" if texts[sid]["engine"] == "indicf5" else "final_alt") not in indic
        if lang == "en":
            assert (sid, "final_alt") in english_f5
        else:
            assert not any(x[0] == sid for x in english_f5)
        assert (sid, "final" if texts[sid]["engine"] == "svara" else "final_alt") in sv


def test_fallback_prefers_clipping_over_truncation():
    """All candidates failed: a full clip with a few clipped samples must beat a truncated clip (spk2_en mai_07)."""
    import guards
    trunc = guards.GuardResult(passed=False, reasons=["duration 2.82s outside [5.92, 30.60]"],
                               metrics={"loop": False, "clip_frac": 0.0})
    clipped = guards.GuardResult(passed=False, reasons=["clipping (0.0109% samples >= 0.999)"],
                                 metrics={"loop": False, "clip_frac": 0.000109})
    assert guards.select_survivors([trunc, clipped]) == [1]


def test_fallback_prefers_full_length_supported_take():
    """spk2_en en_07 (2026-11-29): all takes failed. IndicF5 on Latin text is babble; among the Svara takes the
    full-length one (no EOS) must beat the 3.8 s truncated one."""
    import guards
    short = guards.GuardResult(False, ["duration 3.84s outside [6.30, 29.80]"], {"duration_s": 3.84, "expected_s": 13.5})
    capped = guards.GuardResult(False, ["no_eos (cut at the length limit; incomplete)"], {"duration_s": 17.07, "expected_s": 13.5})
    babble = guards.GuardResult(False, ["clipping (0.0038% samples >= 0.999)"],
                                {"duration_s": 14.2, "expected_s": 13.5, "clip_frac": 3.8e-5, "unsupported_script": True})
    assert guards.select_survivors([short, capped, babble]) == [1]


def test_repetition_penalty_catches_whisper_loop_but_not_normal_repetition():
    import rerank
    assert rerank.repetition_penalty("hey hey hey hey hey") > 0
    assert rerank.repetition_penalty("Thank you, thank you for calling.") == 0
