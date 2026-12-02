"""HELD-OUT evaluation. Runs only after selection is frozen (outputs/final + selections.json).

  * WavLM-SV cosine (microsoft/wavlm-base-plus-sv) vs (a) the anchor and (b) the raw reference, plus a negative control
    against the OTHER speakers' raw references.
  * IndicConformer CER/WER (ai4bharat/indic-conformer-600m-multilingual) for hi / ta / mai.
    English: IndicConformer has no English, so facebook/wav2vec2-large-960h-lv60-self is used. It is NOT IndicConformer,
    but it is also not the reranker's Whisper, so it is still held out from selection.
  * Entity accuracy: each OTP/PIN/ID/phone/amount/date/time/percentage entity counts as correct if its digit string
    appears in the ASR digit stream (digit words/numerals -> digits) or its exact spoken form appears in the
    normalised ASR text.
  * White-box plots: pYIN F0, LPC F1-F3 (order 2 + sr/1000, voiced frames only), energy envelope.
"""
from __future__ import annotations

import json
import os
import logging
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

import audio_utils as au
from text_pipeline import DIGIT_WORDS

CFG = au.CFG
E = CFG["evaluate"]
ROOT = Path(__file__).parent
REP = ROOT / CFG["paths"]["reports"]
PLOTS = ROOT / CFG["paths"]["plots"]
PLOTS.mkdir(parents=True, exist_ok=True)
log = logging.getLogger("rime.eval")
STATUS: dict = {}


# ------------------------------------------------------------------ WavLM-SV
MIN_WAVLM_S = 0.5
@lru_cache(maxsize=1)
def _wavlm():
    from transformers import AutoFeatureExtractor, WavLMForXVector
    repo = E["wavlm_models"][0]
    rev = E.get("wavlm_revision")
    fe = AutoFeatureExtractor.from_pretrained(repo, revision=rev)
    m = WavLMForXVector.from_pretrained(repo, revision=rev).eval()
    return fe, m


def wavlm_embed(y16: np.ndarray) -> np.ndarray:
    import torch
    fe, m = _wavlm()
    with torch.no_grad():
        e = m(**fe(y16, sampling_rate=16000, return_tensors="pt")).embeddings[0].numpy()
    return e / (np.linalg.norm(e) + 1e-9)


# ------------------------------------------------------------------ ASR (held-out)
@lru_cache(maxsize=1)
def _indicconformer():
    from transformers import AutoModel
    return AutoModel.from_pretrained(E["indicconformer"], trust_remote_code=True,
                                     revision=E.get("indicconformer_revision"))


@lru_cache(maxsize=1)
def _w2v_en():
    from transformers import AutoProcessor, Wav2Vec2ForCTC
    rev = E.get("english_asr_revision")
    return (AutoProcessor.from_pretrained(E["english_asr"], revision=rev),
            Wav2Vec2ForCTC.from_pretrained(E["english_asr"], revision=rev).eval())


def heldout_asr(y16: np.ndarray, lang: str) -> tuple[str, str]:
    import torch
    if lang in E["indicconformer_langs"]:
        try:
            m = _indicconformer()
            return str(m(torch.from_numpy(y16).float().unsqueeze(0), lang, "rnnt")), "IndicConformer-600M (rnnt)"
        except Exception as e:  # noqa
            STATUS["indicconformer"] = f"NOT EXECUTED - {type(e).__name__}: {str(e)[:160]}"
            log.warning("IndicConformer failed: %s: %s", type(e).__name__, str(e)[:300])
            return None, "unavailable"
    proc, m = _w2v_en()
    with torch.no_grad():
        ids = m(**proc(y16, sampling_rate=16000, return_tensors="pt")).logits.argmax(-1)
    return proc.batch_decode(ids)[0].lower(), "wav2vec2-large-960h-lv60-self (NOT IndicConformer)"


# ------------------------------------------------------------------ entity accuracy
NUMERALS = str.maketrans("०१२३४५६७८९௦௧௨௩௪௫௬௭௮௯", "01234567890123456789")


def digit_stream(hyp: str, lang: str) -> str:
    words = {w: str(i) for i, w in enumerate(DIGIT_WORDS[lang])}
    extra = {"en": {"oh": "0", "o": "0"}, "hi": {"शुन्य": "0", "सुन्य": "0", "छः": "6", "दू": "2"},
             "mai": {"दो": "2", "चार": "4", "छः": "6"}, "ta": {"சைபர்": "0", "பூஜ்யம்": "0"}}.get(lang, {})
    words.update(extra)
    out = []
    for tok in au.text_norm(hyp.translate(NUMERALS)).split():
        if tok.isdigit():
            out.append(tok)
        elif tok in words:
            out.append(words[tok])
    return "".join(out)


def entity_accuracy(entities: list[dict], hyp: str, lang: str) -> tuple[int, int, list]:
    if hyp is None:
        return 0, 0, []
    ds, nh = digit_stream(hyp, lang), au.text_norm(hyp)
    total = ok = 0
    detail = []
    for e in entities:
        if e["type"] == "acronym" or not e["digits"]:
            continue
        total += 1
        hit = (e["digits"] in ds) or (au.text_norm(e["spoken"]) in nh)
        ok += hit
        detail.append(f"{e['raw']}:{'OK' if hit else 'MISS'}")
    return ok, total, detail


# ------------------------------------------------------------------ white-box features
def f0_track(y16):
    import librosa
    f0, v, _ = librosa.pyin(y16, fmin=60, fmax=500, sr=16000, frame_length=1024, hop_length=160)
    return f0, v


def formants(y16, sr_target=None):
    import librosa
    sr = sr_target or E["formant_sr"]
    y = au.resample(y16, 16000, sr)
    y = np.append(y[0], y[1:] - 0.97 * y[:-1])
    order = E["lpc_order_extra"] + sr // 1000
    fl, hop = int(0.025 * sr), int(0.010 * sr)
    f0, v = f0_track(y16)
    out = []
    for i, start in enumerate(range(0, len(y) - fl, hop)):
        if i >= len(v) or not v[i]:
            continue
        fr = y[start:start + fl] * np.hamming(fl)
        if np.sum(fr ** 2) < 1e-6:
            continue
        a = librosa.lpc(fr, order=order)
        r = [z for z in np.roots(a) if np.imag(z) > 0]
        fs = sorted((np.angle(z) * sr / (2 * np.pi), -sr / np.pi * np.log(np.abs(z))) for z in r)
        fs = [f for f, bw in fs if 90 < f < 4500 and bw < 400]
        if len(fs) >= 3:
            out.append(fs[:3])
    return np.array(out) if out else np.zeros((0, 3))


def energy_env(y16, hop=160):
    n = len(y16) // hop
    return 10 * np.log10(np.mean(y16[: n * hop].reshape(n, hop) ** 2, axis=1) + 1e-10)


def plots(speakers, finals: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    PLOTS.mkdir(parents=True, exist_ok=True)
    stats = []
    for spk in speakers:
        a16, _ = au.load_mono(ROOT / CFG["paths"]["anchors"] / spk / "anchor_16k.wav")
        items = [("anchor", a16)] + [(sid, au.resample(au.load_mono(p)[0], 24000, 16000)) for sid, p in finals.get(spk, [])]
        fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
        fm_rows = []
        for name, y in items:
            f0, v = f0_track(y)
            fv = f0[v & np.isfinite(f0)]
            t = np.linspace(0, 1, len(f0))
            ax[0].plot(t, f0, lw=1.6 if name == "anchor" else 0.8, label=name, color="k" if name == "anchor" else None)
            env = energy_env(y)
            ax[2].plot(np.linspace(0, 1, len(env)), env, lw=1.4 if name == "anchor" else 0.7, label=name,
                       color="k" if name == "anchor" else None)
            fm = formants(y)
            fm_rows.append((name, fm))
            stats.append({"speaker": spk, "item": name, "f0_median_hz": float(np.median(fv)) if len(fv) else np.nan,
                          "f0_p5_hz": float(np.percentile(fv, 5)) if len(fv) else np.nan,
                          "f0_p95_hz": float(np.percentile(fv, 95)) if len(fv) else np.nan,
                          "voiced_frac": float(np.mean(v)),
                          **{f"F{j + 1}_mean": float(fm[:, j].mean()) if len(fm) else np.nan for j in range(3)},
                          **{f"F{j + 1}_std": float(fm[:, j].std()) if len(fm) else np.nan for j in range(3)},
                          "n_formant_frames": int(len(fm))})
        ax[0].set(title=f"{spk}: pYIN F0 (time-normalised; compare statistics, not alignment)", xlabel="relative time", ylabel="Hz")
        ax[0].legend(fontsize=6, ncol=2)
        w = 0.8 / len(fm_rows)
        for i, (name, fm) in enumerate(fm_rows):
            if len(fm):
                ax[1].bar(np.arange(3) + i * w, fm.mean(0), w, yerr=fm.std(0), label=name, capsize=2,
                          color="k" if name == "anchor" else None)
        ax[1].set_xticks(np.arange(3) + 0.4 - w / 2, ["F1", "F2", "F3"])
        ax[1].set(title="LPC formants, voiced frames (mean ± std)", ylabel="Hz")
        ax[1].legend(fontsize=6, ncol=2)
        ax[2].set(title="Energy envelope (10 ms)", xlabel="relative time", ylabel="dB")
        fig.tight_layout()
        fig.savefig(PLOTS / f"whitebox_{spk}.png", dpi=110)
        plt.close(fig)
    pd.DataFrame(stats).to_csv(REP / "whitebox_stats.csv", index=False)


def heatmaps(df: pd.DataFrame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f = df[df.system == "final"]
    langs = ["hi", "en", "ta", "mai"]
    spks = sorted(f.speaker.unique())
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    for a, (col, title, cmap) in zip(ax, [("wavlm_raw", "WavLM-SV cos vs raw reference", "viridis"),
                                          ("cer", "Held-out CER", "magma_r")]):
        M = np.full((len(spks), len(langs)), np.nan)
        for i, s in enumerate(spks):
            for j, l in enumerate(langs):
                v = f[(f.speaker == s) & (f.lang == l)][col].dropna()
                if len(v):
                    M[i, j] = v.mean()
        im = a.imshow(M, cmap=cmap, aspect="auto")
        for i in range(len(spks)):
            for j in range(len(langs)):
                a.text(j, i, "n/a" if np.isnan(M[i, j]) else f"{M[i, j]:.2f}", ha="center", va="center",
                       color="w" if not np.isnan(M[i, j]) else "gray", fontsize=9)
        a.set_xticks(range(len(langs)), langs); a.set_yticks(range(len(spks)), spks); a.set_title(title)
        fig.colorbar(im, ax=a)
    fig.tight_layout(); fig.savefig(PLOTS / "crosslingual_heatmap.png", dpi=120); plt.close(fig)


# ------------------------------------------------------------------ main
def system_files(spk, sid, lang, sel_row: dict | None = None):
    d = ROOT / CFG["paths"]["candidates"] / spk / lang
    out = {}
    fin = ROOT / CFG["paths"]["final"] / spk / f"{sid}.wav"
    if fin.exists():
        out["final"] = fin
    # ensemble ablation: best-of-N of the router engine alone (same pooled rerank score), see run_all.run_rerank
    if sel_row and sel_row.get("single_engine_wav") and (ROOT / sel_row["single_engine_wav"]).exists():
        out["single_engine"] = ROOT / sel_row["single_engine_wav"]
    for name, pat in [("final_minus_rerank", f"{sid}__final__c0_norm.wav"), ("baseline", f"{sid}__baseline__c0_norm.wav"),
                      ("base_svara", f"{sid}__base_svara__c0_norm.wav")]:
        if (d / pat).exists():
            out[name] = d / pat
    return out


def _enhance_note() -> str:
    """Derived from preprocess_report.json (an earlier hard-coded sentence wrongly said no anchor had enhanced audio)."""
    p = REP / "preprocess_report.json"
    pre = json.loads(p.read_text()) if p.exists() else []
    used = [f"{r['speaker']} seg{s['idx']} (lock {s['ecapa_lock']:.3f})" for r in pre for s in r["segments"]
            if s.get("enhance_applied") and s["idx"] in r["anchor"]["segments_used"]]
    return ("Final minus Enhance: NOT EXECUTED (no anchor was rebuilt without enhancement, so there is no measured "
            "effect of Resemble-Enhance on the held-out metrics). Enhanced audio inside the anchors that were used: "
            + (", ".join(used) if used else "none") + ". See preprocess_report.json.")


def run(mode, texts, speakers, only: set | None = None):
    """only={(speaker, sid), ...}: re-evaluate just those cells (after a re-selection) and merge them into the existing
    eval_scores.csv / part2_official.csv; everything downstream is recomputed from the merged tables."""
    REP.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)
    sel = json.loads((REP / "selections.json").read_text())
    raw16 = {s: au.load_mono(ROOT / CFG["paths"]["anchors"] / s / "raw_16k.wav")[0] for s in speakers}
    anc16 = {s: au.load_mono(ROOT / CFG["paths"]["anchors"] / s / "anchor_16k.wav")[0] for s in speakers}
    emb_raw = {s: wavlm_embed(raw16[s]) for s in speakers}
    emb_anc = {s: wavlm_embed(anc16[s]) for s in speakers}
    pre = json.loads((REP / "preprocess_report.json").read_text()) if (REP / "preprocess_report.json").exists() else []
    spk_lang = {r["speaker"]: r["language"] for r in pre}      # enrollment language, recorded by preprocessing
    rows, finals = [], {}
    for s in sel:
        if s.get("status") != "EXECUTED":
            continue
        spk, sid, lang = s["speaker"], s["sid"], s["lang"]
        if only is not None and (spk, sid) not in only:
            continue
        t = texts[sid]
        for system, path in system_files(spk, sid, lang, s).items():
            y16 = au.resample(au.load_mono(path)[0], 24000, 16000)
            others = [o for o in speakers if o != spk]
            too_short = len(y16) < int(MIN_WAVLM_S * 16000)   # WavLM-SV's TDNN cannot embed < ~0.1 s; recorded, not crashed
            e = None if too_short else wavlm_embed(y16)
            cos = (lambda ref: np.nan) if too_short else (lambda ref: au.cosine(e, ref))
            hyp, asr_name = heldout_asr(y16, lang)
            ok, tot, det = entity_accuracy(t["entities"], hyp, lang)
            used_engine = s.get("selected_engine", t["engine"]) if system == "final" else (
                "svara" if system == "base_svara" else t["engine"])
            rows.append({"speaker": spk, "sid": sid, "lang": lang, "engine": used_engine, "router_engine": t["engine"],
                         "system": system,
                         "cross_lingual": lang != spk_lang.get(spk),
                         "wavlm_anchor": cos(emb_anc[spk]), "wavlm_raw": cos(emb_raw[spk]),
                         "wavlm_neg_mean": float(np.mean([cos(emb_raw[o]) for o in others])),
                         "wavlm_neg_max": float(np.max([cos(emb_raw[o]) for o in others])),
                         "too_short_for_wavlm": too_short,
                         "heldout_asr": asr_name, "hyp": hyp,
                         "cer": au.cer(t["normalized"], hyp) if hyp is not None else np.nan,
                         "wer": au.wer(t["normalized"], hyp) if hyp is not None else np.nan,
                         "entities_ok": ok, "entities_total": tot,
                         "entity_acc": ok / tot if tot else np.nan, "entity_detail": " ".join(det),
                         "duration_s": len(y16) / 16000, "audio_path": str(path)})
            if system == "final":
                finals.setdefault(spk, []).append((sid, path))
            log.info(f"[eval] {spk} {sid} {system}: wavlm_raw={rows[-1]['wavlm_raw']:.3f} cer={rows[-1]['cer']}")
    df = pd.DataFrame(rows)
    new_cells = df
    if only is not None:
        cell = lambda d: d.apply(lambda r: (r.speaker, r.sid) in only, axis=1)
        old_df = pd.read_csv(REP / "eval_scores.csv")
        df = pd.concat([old_df[~cell(old_df)], df], ignore_index=True)
        finals = {}
        for _, r in df[df.system == "final"].iterrows():
            finals.setdefault(r.speaker, []).append((r.sid, Path(r.audio_path)))
    df.to_csv(REP / "eval_scores.csv", index=False)
    # reference-to-reference control: how similar are the raw references to each other?
    ctrl = [{"a": a, "b": b, "wavlm_cos": au.cosine(emb_raw[a], emb_raw[b])} for a in speakers for b in speakers if a < b]
    ctrl += [{"a": s, "b": s + "(anchor)", "wavlm_cos": au.cosine(emb_raw[s], emb_anc[s])} for s in speakers]
    pd.DataFrame(ctrl).to_csv(REP / "wavlm_reference_controls.csv", index=False)
    ablation(df)
    heatmaps(df)
    plots(speakers, finals)
    STATUS.setdefault("indicconformer", "EXECUTED" if df[df.lang != "en"].cer.notna().any() else STATUS.get("indicconformer", "?"))
    (REP / "eval_status.json").write_text(json.dumps(STATUS, indent=2))
    if os.environ.get("RIME_SKIP_OFFICIAL"):
        STATUS["part2_official"] = "NOT EXECUTED - skipped for speed (RIME_SKIP_OFFICIAL set); part2_official.csv is stale for re-evaluated cells"
        (REP / "eval_status.json").write_text(json.dumps(STATUS, indent=2))
        return df
    try:
        official_part2(new_cells if only is not None else df, texts, merge=only)
        STATUS["part2_official"] = "EXECUTED"
    except Exception as e:  # noqa
        log.exception("official Part 2 score card failed")
        STATUS["part2_official"] = f"NOT EXECUTED - {type(e).__name__}: {str(e)[:160]}"
    (REP / "eval_status.json").write_text(json.dumps(STATUS, indent=2))
    return df


# ------------------------------------------------------------------ official PS Part 2 measures
PS_LANGS = ["hi", "ta", "en"]          # Part 2 automatic measures: averaged over these with equal weight


def ps_norm(s: str) -> str:
    """PS 'Fixed measurement tools': Unicode NFC, lowercase, remove punctuation, collapse whitespace."""
    import unicodedata
    s = unicodedata.normalize("NFC", s or "").lower()
    s = "".join(ch for ch in s if not unicodedata.category(ch).startswith("P"))
    return re.sub(r"\s+", " ", s).strip()


def ps_cer(ref: str, hyp: str) -> float:
    r, h = ps_norm(ref), ps_norm(hyp)
    return au._lev(r, h) / max(1, len(r))


def official_part2(df: pd.DataFrame, texts: dict, systems=("final", "single_engine"), merge: set | None = None):
    """Speaker similarity = WavLM-SV cosine(enrollment clip, output) [already in df.wavlm_raw: the raw reference IS the
    enrollment clip, <= 30 s]; intelligibility = CER of openai/whisper-large-v3 run with the sentence's language,
    after ps_norm, against the input text. Per target language, then the equal-weight mean over hi/ta/en.
    Maithili (Part 1 language) is synthesised and listed, but the PS scores it through Part 1's listener voice-gain
    test; Whisper has no Maithili, so its CER here uses Hindi decoding and is informational only.
    Note: openai/whisper-large-v3 is ALSO the reranker's ASR, so this CER is not held-out (IndicConformer CER is)."""
    for fn in (_wavlm, _indicconformer, _w2v_en):
        fn.cache_clear()
    au.free_memory()
    model = CFG["preprocess"]["asr"]["whisper_gpu"]
    sub = df[df.system.isin(systems)].copy()
    hyps, c_raw, c_norm = [], [], []
    for _, r in sub.iterrows():
        y16 = au.resample(au.load_mono(r.audio_path)[0], 24000, 16000)
        h = au.transcribe(y16, r.lang, model)
        t = texts[r.sid]
        hyps.append(h); c_raw.append(ps_cer(t["raw"], h)); c_norm.append(ps_cer(t["normalized"], h))
    au.release_whisper()
    sub["whisper_hyp"], sub["ps_cer_vs_input_text"], sub["ps_cer_vs_normalized_text"] = hyps, c_raw, c_norm
    keep = ["speaker", "sid", "lang", "system", "engine", "wavlm_raw", "ps_cer_vs_input_text", "ps_cer_vs_normalized_text",
            "whisper_hyp", "cer"]
    sub = sub[keep]
    if merge is not None:   # replace only the re-evaluated cells in the existing table
        old = pd.read_csv(REP / "part2_official.csv").rename(
            columns={"speaker_sim_wavlm": "wavlm_raw", "heldout_cer_indicconformer": "cer"})
        old = old[~old.apply(lambda r: (r.speaker, r.sid) in merge, axis=1)]
        sub = pd.concat([old, sub], ignore_index=True)
    sub.rename(columns={"wavlm_raw": "speaker_sim_wavlm", "cer": "heldout_cer_indicconformer"}).to_csv(
        REP / "part2_official.csv", index=False)
    card = {"definition": {"speaker_similarity": "mean WavLM-SV (microsoft/wavlm-base-plus-sv) cosine, enrollment clip vs output",
                           "intelligibility": "mean CER, openai/whisper-large-v3 with language set, NFC+lowercase+no punctuation+"
                                              "collapsed whitespace, reference = input text",
                           "part2_average": "equal-weight mean over hi, ta, en (PS Part 2)",
                           "mai": "Part 1 language: synthesised; scored by listeners in Part 1 (voice gain); shown for information"},
            "systems": {}}
    for sysname, g in sub.groupby("system"):
        per = {}
        for lang, gl in g.groupby("lang"):
            per[lang] = {"n": int(len(gl)), "speaker_similarity": round(float(gl.wavlm_raw.mean()), 4),
                         "whisper_cer": round(float(gl.ps_cer_vs_input_text.mean()), 4),
                         "whisper_cer_vs_normalized": round(float(gl.ps_cer_vs_normalized_text.mean()), 4)}
        langs = [l for l in PS_LANGS if l in per]
        card["systems"][sysname] = {
            "per_language": per,
            "part2_average_hi_ta_en": {
                "languages_present": langs,
                "speaker_similarity": round(float(np.mean([per[l]["speaker_similarity"] for l in langs])), 4) if langs else None,
                "whisper_cer": round(float(np.mean([per[l]["whisper_cer"] for l in langs])), 4) if langs else None}}
    (REP / "part2_scorecard.json").write_text(json.dumps(card, indent=2, ensure_ascii=False))
    log.info(f"[eval] Part 2 score card written: {json.dumps(card['systems'].get('final', {}).get('part2_average_hi_ta_en'))}")


def ablation(df: pd.DataFrame):
    if df.empty:
        return
    metrics = ["wavlm_anchor", "wavlm_raw", "wavlm_neg_mean", "cer", "wer", "entity_acc"]
    order = ["baseline", "final_minus_rerank", "base_svara", "single_engine", "final"]
    parts = []
    for key in ["lang", "speaker"]:
        g = df.groupby([key, "system"])[metrics].mean().reset_index().rename(columns={key: "group"})
        g.insert(0, "by", key)
        n = df.groupby([key, "system"]).size().reset_index(name="n").rename(columns={key: "group"})
        parts.append(g.merge(n, on=["group", "system"]))
    tab = pd.concat(parts)
    tab["system"] = pd.Categorical(tab.system, order)
    tab = tab.sort_values(["by", "group", "system"])
    tab.to_csv(REP / "ablation.csv", index=False)
    lines = ["# Ablation (held-out metrics, means over sentences; n = sentence count)", "",
             "Systems: **baseline** = Iteration-1 reference (librosa trim + naive resample, uncurated, raw text, N=1); "
             "**final_minus_rerank** = curated anchor + normaliser, candidate c0 only (N=1); **base_svara** = base "
             "kenpath Svara with the same anchor/text/seed as c0 (fine-tune ablation, Svara sentences only); "
             "**single_engine** = best-of-N of the router engine alone (IndicF5 for hi/ta, Svara for en/mai); "
             "**final** = full pipeline: Best-of-N over BOTH engines' candidates (ensemble).", ""]
    for by in ["lang", "speaker"]:
        sub = tab[tab.by == by]
        lines.append(f"## By {by}")
        lines.append("")
        lines.append("| " + " | ".join([by, "system", "n"] + metrics) + " |")
        lines.append("|" + "---|" * (len(metrics) + 3))
        for _, r in sub.iterrows():
            lines.append("| " + " | ".join([str(r.group), str(r.system), str(int(r.n))] +
                                           ["n/a" if pd.isna(r[m]) else f"{r[m]:.3f}" for m in metrics]) + " |")
        lines.append("")
    # paired fine-tune ablation
    sv = df[df.engine == "svara"]
    if {"base_svara", "final_minus_rerank"} <= set(sv.system):
        lines += ["## Base Svara vs fine-tuned Svara (paired: same anchor, text, seed, temperature; N=1)", "",
                  "| speaker | sid | system | wavlm_raw | cer | entity_acc |", "|---|---|---|---|---|---|"]
        for _, r in sv[sv.system.isin(["base_svara", "final_minus_rerank"])].sort_values(["speaker", "sid", "system"]).iterrows():
            name = "base Svara" if r.system == "base_svara" else "fine-tuned Svara (4k)"
            lines.append(f"| {r.speaker} | {r.sid} | {name} | {r.wavlm_raw:.3f} | {r.cer:.3f} | "
                         f"{'n/a' if pd.isna(r.entity_acc) else f'{r.entity_acc:.2f}'} |")
        lines.append("")
    lines += [_enhance_note(), ""]
    (REP / "ablation.md").write_text("\n".join(lines))
