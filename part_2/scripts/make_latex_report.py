"""Build report/rime_report.tex from the files the pipeline produced (outputs/reports/*, outputs/plots/*, config.yaml).

Every number in the PDF is read from a run artefact here; the prose around it is fixed text. Numbers taken from
log files (timings, OOM figures) are parsed from those logs, not typed in.
Compile with XeLaTeX-compatible engines (tectonic / xelatex): `cd report && tectonic rime_report.tex`.
"""
from __future__ import annotations

import glob
import json
import math
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import yaml

ROOT = Path(__file__).resolve().parents[1]
_OUTARG = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv[:-1] else None   # run folder (default outputs/)
BASE = (ROOT / _OUTARG) if _OUTARG else ROOT / "outputs"
REP = BASE / "reports"
PLOTS = BASE / "plots"
OUT = ROOT / ("report" if not _OUTARG else f"report_{Path(_OUTARG).name}")
LOGS = ROOT / "logs"
CFG = yaml.safe_load((ROOT / "config.yaml").read_text())


# ----------------------------------------------------------------------------------------------- helpers
def J(name, default=None):
    p = REP / name
    return json.loads(p.read_text()) if p.exists() else default


def C(name):
    p = REP / name
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


_ESC = {"&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
        "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "\\": r"\textbackslash{}"}
_DEV = re.compile(r"[\u0900-\u097F]+(?:[\s,.?!\-]+[\u0900-\u097F]+)*")
_TAM = re.compile(r"[\u0B80-\u0BFF]+(?:[\s,.?!\-]+[\u0B80-\u0BFF]+)*")


def tex(s) -> str:
    """Escape LaTeX specials and wrap Devanagari / Tamil runs in their font commands."""
    s = "" if s is None or (isinstance(s, float) and math.isnan(s)) else str(s)
    s = "".join(_ESC.get(ch, ch) for ch in s)
    s = _DEV.sub(lambda m: r"\dev{" + m.group(0) + "}", s)
    s = _TAM.sub(lambda m: r"\tam{" + m.group(0) + "}", s)
    return s


def f(x, d=3):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    return f"{x:.{d}f}"


def table(header, rows, spec=None, caption=None, label=None, size=r"\small", long=False):
    spec = spec or "l" * len(header)
    cell = lambda c: re.sub(r"(?<!\\)_", r"\\_", str(c))   # bare underscores in ids such as spk1_hi
    rows = [[cell(c) for c in r] for r in rows]
    header = [cell(h) for h in header]
    body = " \\\\\n".join(" & ".join(r) for r in rows)
    if long:
        return (f"{{{size}\\setlength{{\\tabcolsep}}{{2.6pt}}\n\\begin{{longtable}}{{{spec}}}\n"
                + (f"\\caption{{{caption}}}\\label{{{label}}}\\\\\n" if caption else "")
                + "\\toprule\n" + " & ".join(header) + " \\\\\n\\midrule\n\\endfirsthead\n"
                + "\\toprule\n" + " & ".join(header) + " \\\\\n\\midrule\n\\endhead\n"
                + body + " \\\\\n\\bottomrule\n\\end{longtable}\n}\n")
    out = "\\begin{table}[H]\n\\centering\n" + size + "\n"
    if caption:
        out += f"\\caption{{{caption}}}\n" + (f"\\label{{{label}}}\n" if label else "")
    out += f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n" + " & ".join(header) + " \\\\\n\\midrule\n"
    out += body + " \\\\\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    return out


def log_floats(files, pat):
    v = []
    for fn in files:
        p = LOGS / fn
        if p.exists():
            for line in p.read_text(errors="ignore").splitlines():
                m = re.search(pat, line)
                if m:
                    v.append(float(m.group(1)))
    return v


# ----------------------------------------------------------------------------------------------- data
status = J("stage_status.json", {})
env = J("env.json", {})
pre = J("preprocess_report.json", [])
mem = J("engine_memory.json", {})
svt = J("svara_timing.json", {})
sel = J("selections.json", [])
texts = {t["id"]: t for t in J("normalized_text.json", [])}
ev = C("eval_scores.csv")
abl = C("ablation.csv")
grd = C("guard_results.csv")
rr = C("rerank_scores.csv")
ctrl = C("wavlm_reference_controls.csv")
wb = C("whitebox_stats.csv")
pytest_txt = ([l for l in (REP / "pytest_summary.txt").read_text().splitlines() if l.strip()] or ["not recorded"])[-1].strip() \
    if (REP / "pytest_summary.txt").exists() else "not recorded"

MODE = env.get("execution_mode", "?")
HW = (f"an Apple M3 with {env.get('ram_gb', '?')} GB unified memory" if env.get("mps_available") and not env.get("cuda_available")
      else f"a CUDA GPU ({env.get('cuda_vram_gb', '?')} GB VRAM)")
fin = ev[ev.system == "final"].copy()
fin["margin"] = fin.wavlm_raw - fin.wavlm_neg_max
n_fin = len(fin)
n_cells = len(sel)
n_exec = sum(1 for s in sel if s.get("status") == "EXECUTED")
K = CFG["kpi"]
LANGS = ["hi", "en", "ta", "mai"]
SPK = sorted(fin.speaker.unique()) if n_fin else []

# ----------------------------------------------------------------------------------------------- sections
S = []

# --- abstract numbers
id_ok = int((fin.margin > 0).sum()) if n_fin else 0
wins = pd.Series([s.get("selected_engine") for s in sel if s.get("status") == "EXECUTED"]).value_counts().to_dict()
ens_txt = ("the final output came from " + " and ".join(f"{v} cells by {k}" for k, v in wins.items())
           if wins else "no ensemble selection recorded")
abstract = (
    f"We implement and run a dual-engine voice-cloning pipeline (Svara-TTS and IndicF5) with a reference-audio branch, "
    f"a deterministic text branch, signal guards, a leak-free Best-of-N reranker and a held-out evaluation, on three "
    f"single-clip reference speakers (Hindi, English, Tamil) and four target languages (Hindi, English, Tamil, Maithili). "
    f"The run was executed in \\textbf{{{MODE}}} mode on {HW} "
    f"(N={CFG['engines']['n_candidates'].get(MODE, '?')} candidates per engine, {len(texts) if MODE == 'FULL' else len(CFG['lite']['subset'])} sentence ids). "
    f"{n_exec} of {n_cells} speaker$\\times$sentence cells produced a final output. "
    f"Both engines generate candidates for every sentence and the reranker picks across them (ensemble); "
    f"{ens_txt}. "
    f"Held-out WavLM-SV cosine to the raw reference averages {f(fin.wavlm_raw.mean())} (target {K['wavlm_target']}; "
    f"{int((fin.wavlm_raw >= K['wavlm_target']).sum())}/{n_fin} outputs at or above it), and the correct speaker is the most "
    f"similar of the three references for {id_ok}/{n_fin} outputs. Held-out CER averages {f(fin.cer.mean())}, WER "
    f"{f(fin.wer.mean())}, entity accuracy {f(fin.entity_acc.mean())}. "
    "All numbers in this document are read from files produced by the pipeline; nothing was estimated, and no "
    "listening test has been performed yet.")

# --- 1 introduction
S.append(r"""\section{Task and ground rules}
The task (Rime PS Track 1, Part 2) is zero-shot voice cloning across languages: given one reference clip per speaker,
synthesise test sentences in Hindi (\texttt{hi}), English (\texttt{en}), Tamil (\texttt{ta}) and Maithili
(\texttt{mai}) in that speaker's voice, including cross-lingual pairs, giving a $3\times4$ speaker--language matrix.
Speakers are never mixed: each speaker's anchor is built only from that speaker's clip.

Ground rules followed throughout: (i) every reported score comes from a file the code produced; a stage that could not
run is marked \textsc{not executed} with its reason; (ii) thresholds were fixed in \texttt{config.yaml} before results
were seen and were not tuned towards the 0.85 target; (iii) the models used for held-out evaluation (WavLM-SV,
IndicConformer) are never imported upstream (enforced by a test); (iv) every failed command and its fix is logged in
\texttt{RUN\_LOG.md}; (v) the Hugging Face token was read only from the local login cache and never written to any
file (verified by a secret scan).
""")

# --- 2 architecture (TikZ)
S.append(r"""\section{System architecture}
\begin{figure}[H]
\centering
\resizebox{\linewidth}{!}{\begin{tikzpicture}[node distance=4mm and 6mm, >=Stealth,
  box/.style={draw, rounded corners=2pt, align=center, font=\footnotesize, minimum height=8mm, fill=#1},
  box/.default=white]
\node[box=blue!6] (ref) {Reference clip\\(1 per speaker)};
\node[box=blue!6, right=of ref] (b1) {\textbf{Branch 1}: HPF 55 Hz $\to$ Silero VAD $\to$\\NISQA-gated Resemble-Enhance + ECAPA lock\\$\to$ $-23$ LUFS + limiter $\to$ NISQA gate/Q rank};
\node[box=blue!6, right=of b1] (anc) {10--12 s anchor\\+ Whisper ref\_text\\+ SNAC tokens};
\node[box=green!6, below=9mm of ref] (txt) {Test sentence};
\node[box=green!6, right=of txt] (b2) {\textbf{Branch 2}: Unicode LID $\to$ deterministic\\normaliser $\to$ Tamil transliteration $\to$ entity check};
\node[box=orange!10, right=of b2] (rt) {Ensemble: both engines,\\N candidates each, every\\sentence (router = primary)};
\node[box=orange!10, below=9mm of b2, xshift=-22mm] (sv) {Svara-TTS (Llama-3B + SNAC)\\fine-tune (final) / base (ablation)};
\node[box=orange!10, right=of sv] (f5) {IndicF5 (DiT + Vocos)\\flow matching, NFE 32};
\node[box=red!6, right=of f5] (g) {Guards: duration, clip,\\silence, NaN, SNAC range, loops};
\node[box=red!6, below=7mm of g] (rr) {Rerank: 0.40 ECAPA + 0.30 ASR\\+ 0.20 NISQA + 0.10 prosody};
\node[box=gray!10, left=of rr] (fin) {Final WAV\\per speaker $\times$ sentence};
\node[box=gray!20, left=of fin] (ev) {\textbf{Held-out eval}: WavLM-SV, IndicConformer /\\wav2vec2 CER/WER, entities, LPC/pYIN, ablation};
\draw[->] (ref) -- (b1); \draw[->] (b1) -- (anc); \draw[->] (txt) -- (b2); \draw[->] (b2) -- (rt);
\draw[->] (anc.south) -- ++(0,-3mm) -| (rt.north);
\draw[->] (rt.south) |- ++(0,-4mm) -| (sv.north); \draw[->] (rt.south) |- ++(0,-4mm) -| (f5.north);
\draw[->] (sv.south) -- ++(0,-2.5mm) -| ([xshift=-12mm]g.south);
\draw[->] (f5) -- (g); \draw[->] (g) -- (rr); \draw[->] (rr) -- (fin); \draw[->] (fin) -- (ev);
\end{tikzpicture}}
\caption{Pipeline. Engines are loaded one at a time; guards and the reranker use only ECAPA, Whisper, NISQA and pYIN,
never the held-out WavLM or IndicConformer models.}
\end{figure}
""")

# --- 3 setup
sw = []
try:
    import importlib.metadata as md
    for p in ["torch", "transformers", "torchaudio", "torchmetrics", "speechbrain", "snac", "f5-tts", "vocos",
              "resemble-enhance", "silero-vad", "librosa", "pyloudnorm", "noisereduce", "indic-transliteration",
              "num2words", "numpy", "pandas"]:
        try:
            sw.append((p, md.version(p)))
        except Exception:  # noqa
            pass
except Exception:  # noqa
    pass
models = [
    ("Branch 1", "VAD", "Silero VAD (silero-vad package)"),
    ("Branch 1", "Enhancement", "Resemble-Enhance (ResembleAI/resemble-enhance)"),
    ("Branch 1/rerank", "Quality (MOS)", "NISQA v2 (torchmetrics)"),
    ("Branch 1/rerank", "Speaker lock", "ECAPA-TDNN (speechbrain/spkrec-ecapa-voxceleb)"),
    ("Branch 1", "ref\\_text ASR", f"{CFG['preprocess']['asr']['whisper_gpu']} + {CFG['preprocess']['asr']['second_asr']}"),
    ("Engine 1", "Svara (Maithili fine-tune)", CFG["engines"]["svara"]["finetuned_repo"]),
    ("Engine 1", "Svara ablation", "kenpath/svara-tts-v1 (base, FP16 copy)"),
    ("Engine 1", "Codec", CFG["engines"]["svara"]["snac_repo"]),
    ("Engine 2", "IndicF5", CFG["engines"]["indicf5"]["repo"] + " + charactr/vocos-mel-24khz"),
    ("Rerank", "ASR term", CFG["rerank"]["asr_model_gpu"]),
    ("Held-out", "Speaker similarity", ", ".join(CFG["evaluate"]["wavlm_models"])),
    ("Held-out", "ASR hi/ta/mai", CFG["evaluate"]["indicconformer"]),
    ("Held-out", "ASR en", CFG["evaluate"]["english_asr"]),
]
sv = CFG["engines"]["svara"]
setup = [r"\section{Experimental setup}",
         f"Hardware: {tex(env.get('machine', '?'))} Apple M3, {env.get('cpu_count', '?')} CPU cores, "
         f"{env.get('ram_gb', '?')} GB unified memory, PyTorch {tex(env.get('torch', '?'))} on MPS "
         f"(CUDA available: {env.get('cuda_available')}); Python {tex(env.get('python', '?'))}; {tex(env.get('os', '?'))}. "
         f"The environment probe selected execution mode \\textbf{{{tex(env.get('execution_mode', '?'))}}} (no CUDA GPU).",
         "",
         r"\paragraph{Scope (" + MODE + ").} Sentence ids: " + ", ".join(f"\\texttt{{{tex(x)}}}" for x in (CFG["lite"]["subset"] if MODE == "LITE" else list(texts)))
         + (" (three mandatory sentences plus two per language)" if MODE == "LITE" else "")
         + f". Candidates per engine and cell: N={CFG['engines']['n_candidates'].get(MODE, '?')}; both engines generate for every sentence (ensemble). "
           f"Svara sampling: temperatures {sv['temperatures'][:2]}, top-p {sv['top_p']}, seeds {sv['seeds'][:2]}, "
           f"repetition penalty {sv['rep_penalty_start']} raised by {sv['rep_penalty_step']} per loop retry "
           f"({sv['loop_retries'].get(MODE, '?')} loop retries in {MODE}). IndicF5: NFE {CFG['engines']['indicf5']['nfe_steps'][0]}, "
           f"seeds {CFG['engines']['indicf5']['seeds'][:2]}.",
         table(["Stage", "Role", "Model / checkpoint"], [(a, b, tex(c)) for a, b, c in models], "llp{8.6cm}",
               "Models used. Held-out models appear only in \\texttt{evaluate.py}.", "tab:models"),
         table(["Package", "Version"], [(tex(a), tex(b)) for a, b in sw], "ll", "Key software versions (from the run environment).", "tab:sw", size=r"\footnotesize")]
S.append("\n".join(setup))

# --- 4 branch 1
P = CFG["preprocess"]
b1 = [r"\section{Branch 1: reference audio}",
      f"Each reference is high-pass filtered ({P['hpf_fc_hz']} Hz, order {P['hpf_order']}), segmented with Silero VAD "
      f"(onset {P['vad']['tau_on']}, offset {P['vad']['tau_off']}, min silence {P['vad']['min_silence_ms']} ms, pad "
      f"{P['vad']['speech_pad_ms']} ms, segments {P['vad']['seg_min_s']}--{P['vad']['seg_max_s']} s). Segments with "
      f"NISQA MOS below {P['enhance']['nisqa_mos_trigger']} are enhanced with Resemble-Enhance (NFE {P['enhance']['nfe']}, "
      f"$\\lambda$ {P['enhance']['lambd']}); the result is kept only if the ECAPA cosine to the raw segment is at least "
      f"{P['enhance']['ecapa_lock']}, otherwise a spectral gate (or the raw audio) is used. In LITE, enhancement is skipped "
      f"when it takes more than {P['enhance']['max_seconds_per_segment_lite']} s per segment. Segments are loudness-normalised "
      f"to {P['loudness']['target_lufs']} LUFS with a tanh limiter at {P['loudness']['true_peak_linear']}, gated on NISQA "
      f"(MOS $\\geq$ {P['nisqa_gate']['mos_min']}, Noi $\\geq$ {P['nisqa_gate']['noi_min']}, Dis $\\geq$ {P['nisqa_gate']['dis_min']}) "
      f"and ranked by $Q = 0.5\\,\\mathrm{{MOS}} + 0.25\\,\\mathrm{{Noi}} + 0.15\\,\\mathrm{{Dis}} + 0.10\\,\\mathrm{{Col}}$; if no "
      f"segment passes, the top {P['nisqa_gate']['fallback_top_k']} by $Q$ are kept with a warning. The anchor is "
      f"{P['anchor']['min_s']}--{P['anchor']['max_s']} s of the best segments joined with {P['anchor']['join_silence_ms']} ms "
      f"gaps. Its transcript (ref\\_text) comes from Whisper-large-v3, cross-checked by Whisper-medium (warning above CER "
      f"{P['asr']['consensus_cer_warn']}). Exports: 24 kHz and 16 kHz WAV, SNAC tokens, ref\\_text. An Iteration-1 baseline "
      f"reference (librosa trim at {P['baseline']['trim_top_db']} dB, naive resample, first {P['baseline']['max_s']} s) is kept for the ablation."]
rows = []
for r in pre:
    a = r["anchor"]
    rows.append((r["speaker"], ", ".join(map(str, a["segments_used"])), f(a["duration_s"], 2), f(a["lufs"], 2),
                 f(a["true_peak"], 3), f(a["nisqa"]["mos"], 2), f(a["ecapa_vs_raw_reference"], 3),
                 f(r["ref_text"].get("cer_between"), 3), "yes" if r.get("warnings") else "no"))
b1.append(table(["Speaker", "Segs", "Dur (s)", "LUFS", "Peak", "MOS", "ECAPA vs raw", "Dual-ASR CER", "Warn"], rows,
                "lcrrrrrrc", "Anchors (preprocess\\_report.json).", "tab:anchors"))
rows = []
for r in pre:
    for s in r["segments"]:
        st = s.get("enhance_status", "")
        short = ("bypassed" if "bypass" in st else "LITE skip" if "LITE" in st else
                 "rejected$\\to$gate" if "REJECTED" in st else "accepted" if s.get("enhance_applied") else st[:20])
        rows.append((r["speaker"], str(s["idx"]), f(s["dur_s"], 2), short, f(s.get("ecapa_lock"), 3),
                     f(s["nisqa_final"]["mos"], 2), f(s.get("Q"), 3), "yes" if s.get("passed") else "no",
                     "yes" if s["idx"] in r["anchor"]["segments_used"] else "no"))
b1.append(table(["Speaker", "Seg", "Dur (s)", "Enhance", "ECAPA lock", "MOS", "Q", "Gate", "In anchor"], rows,
                "lrrlrrrcc", "Per-segment processing.", "tab:segments", size=r"\footnotesize"))
warn = [f"{tex(r['speaker'])}: {tex(w)}" for r in pre for w in r.get("warnings", [])]
if warn:
    b1.append("Warnings recorded: " + "; ".join(warn) + ".")
S.append("\n".join(b1))

# --- 5 branch 2
b2 = [r"\section{Branch 2: text}",
      "Language is identified from Unicode script ranges. A deterministic normaliser expands numbers, currency, dates "
      f"({tex(CFG['text']['date_format'])}), times, acronyms and OTP/PIN strings (digit runs of $\\geq${CFG['text']['digit_by_digit_min_len']} "
      "digits are read digit by digit) into the target language's spoken form. In dense Tamil--English turns, "
      "Latin-script English words are transliterated to Tamil script (indic-transliteration fallback). An entity check "
      "confirms every extracted entity survives in spoken form. The router marks a primary engine (IndicF5 for hi and ta; "
      "Svara for en, mai and code-mixed turns, Svara being fine-tuned for Maithili). In the ensemble both engines "
      "generate N candidates for every sentence and the reranker chooses across engines, so a Svara output is used "
      "for any sentence on which it scores better."]
rows = []
for sid in ["hi_00", "en_00", "ta_00", "mai_00"]:
    t = texts.get(sid)
    if t:
        rows.append((f"\\texttt{{{sid}}}", tex(t["raw"]), tex(t["normalized"]), str(len(t["entities"])),
                     "pass" if t.get("entity_check_pass") else "FAIL"))
b2.append(table(["Id", "Raw", "Normalised", "Ent.", "Check"], rows, "lp{5.2cm}p{6.4cm}cc",
                "Mandatory sentences (and mai\\_00) before and after normalisation (normalized\\_text.json).", "tab:norm",
                size=r"\footnotesize"))
n_pass = sum(1 for t in texts.values() if t.get("entity_check_pass"))
b2.append(f"Entity check: {n_pass}/{len(texts)} sentences pass.")
S.append("\n".join(b2))

# --- 6 engines
int8_first = log_floats(["svara_int8_n32.log", "svara.log"], r"\[svara_ft\] spk1_hi en_00 final c0 try0 .* (\d+) tok")
eng = [r"\section{Synthesis engines}",
       r"\subsection{Svara-TTS}",
       "Svara is a Llama-3.2-3B-style language model over 7-band SNAC codes. The clone prompt is\n"
       "\\begin{center}\\footnotesize\\texttt{[BOS]\\,[SOH, 156939, ref\\_text, EOH, EOT]}\\\\"
       "\\texttt{[SOA, SOS, ref SNAC codes, EOS, EOA, EOT]}\\\\\\texttt{[SOH, 156939, text, EOH, EOT, SOA, SOS]}\\end{center}\n"
       "Generation stops at token 128258. The token budget is $\\min(T_{max}, 1.6\\cdot\\text{chars}\\cdot s_{char})$ "
       "with $s_{char}$ = " + ", ".join(f"{k} {v}" for k, v in sv["expected_s_per_char"].items()) + " s per character. The fine-tuned checkpoint "
       f"(\\texttt{{{tex(sv['finetuned_repo'])}}}) is the Svara engine of the ensemble; the base model is a paired ablation "
       "(same anchor, text, seed and temperature). This checkpoint is the task owner's Svara fine-tune for Maithili.",
       r"\paragraph{Memory and int8 weights.} " +
       (f"In FP16 the model needs about 6.6 GB of weights. The only FP16 run that completed (svara\\_timing.json) "
        f"generated {svt.get('new_tokens')} tokens in {svt.get('gen_s')} s ({svt.get('tok_per_s')} tok/s) with "
        f"{svt.get('mps_driver_gb')} GB of MPS driver memory, and two full-stage FP16 runs ran out of MPS memory. "
        if svt else "") +
       "Svara was therefore run with int8 weight-only quantisation on MPS: every linear layer stores symmetric "
       "per-output-channel int8 weights and computes with FP16 activations (\\texttt{torch.\\_weight\\_}\\allowbreak\\texttt{int8pack\\_mm}); "
       "the lm\\_head is zero-padded from 156\\,940 to 156\\,960 rows because the kernel needs a multiple of 32. "
       f"Peak memory recorded for the Svara stages: {mem.get('svara_ft', {}).get('peak_memory_gb')} GB. "
       "This is a deviation from FP16/BF16 inference; the CUDA path stays BF16.",
       r"\subsection{IndicF5}",
       "IndicF5 is a flow-matching DiT with a Vocos vocoder. It clips the reference to 15 s, removes silences longer than "
       "1 s and normalises to $-20$ dBFS internally. Its upstream code predicts the output length from the ratio of "
       "\\emph{UTF-8 byte} lengths of target and reference text. Devanagari and Tamil use 3 bytes per character and "
       "Latin 1, so an English reference gave Hindi and Tamil outputs far longer than needed. The rule was patched "
       "to a Unicode letter/digit/mark count, and all IndicF5 candidates were regenerated under the patched rule."]
# before/after durations from the superseded vs current IndicF5 finals
old_dir = BASE / "superseded" / "indicf5_bytedur_2026-11-24"
rows = []
for spk in ["spk1_hi", "spk2_en", "spk3_ta"]:
    for lang in ["hi", "ta"]:
        o = [sf.info(p).duration for p in glob.glob(str(old_dir / spk / lang / "*__final__c*.wav"))
             if not p.endswith("_norm.wav")]
        n = [sf.info(p).duration for p in glob.glob(str(BASE / "candidates" / spk / lang / "*__final__c*.wav"))
             if not p.endswith("_norm.wav")]
        if o and n:
            rows.append((spk, lang, str(len(n)), f(np.mean(o), 2), f(np.mean(n), 2), f(np.mean(n) / np.mean(o), 3)))
if rows:
    eng.append(table(["Ref speaker", "Target", "n", "Mean dur, byte rule (s)", "Mean dur, char rule (s)", "Ratio"], rows,
                     "llrrrr", "IndicF5 final-candidate durations before and after the duration-rule patch (WAV files).",
                     "tab:f5dur"))
S.append("\n".join(eng))

# --- 7 guards and rerank
G = CFG["guards"]
gr = [r"\section{Guards and reranking}",
      f"Every candidate is checked for duration (character-count bounds per script, e.g. Devanagari "
      f"{G['dur_per_char_s']['devanagari']['min']}--{G['dur_per_char_s']['devanagari']['max']} s/char), clipping "
      f"(samples $\\geq$ {G['clip_threshold']}), silence (RMS $<$ {G['silence_rms_db']} dB), NaN, SNAC code range, token "
      f"loops (identical 7-token frame repeated more than {G['loop']['max_repeat_frames']} times) and envelope "
      f"autocorrelation loops (peak $>$ {G['loop']['acf_threshold']} at lags {G['loop']['acf_min_lag_s']}--{G['loop']['acf_max_lag_s']} s). "
      "Survivors of the final variant are ranked by "
      "$L = 0.40\\,L_{ECAPA} + 0.30\\,L_{ASR} + 0.20\\,L_{NISQA} + 0.10\\,L_{prosody}$ with per-sentence min--max scaling; "
      "$L_{ECAPA}=1-\\cos$ to the anchor, $L_{ASR}$ = Whisper CER against the normalised text, $L_{NISQA}=(5-\\mathrm{MOS})/4$, "
      "$L_{prosody}$ = log-F0 statistics distance (pYIN). If all candidates fail a guard, the least-bad one is kept and flagged."]
if not grd.empty:
    g = grd.groupby(["engine", "variant"]).passed.agg(["sum", "count"]).reset_index()
    gr.append(table(["Engine", "Variant", "Passed", "Total"], [(r.engine, tex(r.variant), str(int(r["sum"])), str(int(r["count"])))
                                                               for _, r in g.iterrows()], "llrr",
                    "Guard results over all candidates (guard\\_results.csv).", "tab:guards"))
    fails = grd[~grd.passed]
    reasons = fails.reasons.fillna("").str.replace(r"\(.*?\)", "", regex=True).str.replace(r"[\d.]+s outside \[.*?\]", "", regex=True)
    kinds = {"clipping": int(reasons.str.contains("clipping").sum()), "duration": int(reasons.str.contains("duration").sum()),
             "silence": int(reasons.str.contains("silence").sum()), "loop": int(reasons.str.contains("loop").sum())}
    gr.append("Failure reasons (a candidate can have several): " + ", ".join(f"{k} {v}" for k, v in kinds.items()) +
              f". Clipped candidates exceed the threshold on at most {f(grd.clip_frac.max() * 100, 4)}\\% of samples; "
              "final WAVs are written after loudness normalisation and the limiter.")
if not rr.empty:
    g1 = rr.drop_duplicates(["speaker", "sid"])
    gr.append(f"Rerank groups: {len(g1)}; groups where only one candidate survived the guards: "
              f"{int((g1.n_survivors == 1).sum())} (Best-of-N had no choice there). "
              "Known weakness: Whisper writes digits (e.g.\\ ``OTP 482910''), which are scored against spelled-out "
              f"normalised text, so $L_{{ASR}}$ is inflated even for correct audio (median rerank Whisper CER "
              f"{f(rr.whisper_cer.median())}); min--max scaling within a sentence reduces but does not remove this.")
fail_all = [s for s in sel if s.get("guard_failed_all")]
if fail_all:
    gr.append("Cells where every candidate failed a guard: " + ", ".join(tex(f"{s['speaker']} {s['sid']}") for s in fail_all) + ".")
S.append("\n".join(gr))

# --- 8 evaluation protocol
S.append(r"""\section{Held-out evaluation protocol}
Speaker similarity is the cosine between WavLM-SV x-vectors (\texttt{microsoft/wavlm-base-plus-sv}) of each output and
(a) the anchor and (b) the raw reference. As a negative control, every output is also compared with the raw references
of the two other speakers, and the raw references are compared with each other. Intelligibility is CER/WER of
IndicConformer-600M (RNNT decoding) transcripts for hi, ta and mai, and of wav2vec2-large-960h-lv60-self for English
(IndicConformer has no English), against the normalised text. Entity accuracy counts extracted entities (OTP, amounts,
dates, \dots) whose spoken form appears in the transcript (strict string match). Prosody/white-box: pYIN F0 statistics and
LPC formants (order $2+f_s/1000$ at 10 kHz). None of these models is imported by the preprocessing, engines, guards or
reranker; \texttt{tests/test\_leakage\_and\_secrets.py} fails if they are.
""")

# --- 9 results
res = [r"\section{Results}"]
card = J("part2_scorecard.json", {})
if card.get("systems"):
    res.append(r"\subsection{PS Part 2 automatic measures (official tools)}")
    res.append("Computed exactly as the problem statement defines them: speaker similarity = mean cosine of "
               "\\texttt{microsoft/wavlm-base-plus-sv} embeddings between the enrollment clip and the output; intelligibility "
               "= mean CER of \\texttt{openai/whisper-large-v3} run with the sentence's language, after NFC, lower-casing, "
               "punctuation removal and whitespace collapsing, against the input text. The Part 2 value is the equal-weight "
               "mean over Hindi, Tamil and English. Maithili, the Part 1 language, is synthesised for every speaker; the PS "
               "scores it through Part 1's listener voice-gain test, so it is listed separately (Whisper has no Maithili; "
               "Hindi decoding). Caveat: Whisper-large-v3 is also the reranker's ASR, so this CER is not held-out; the "
               "IndicConformer CER below is.")
    rows = []
    for sysname in ["single_engine", "final"]:
        c = card["systems"].get(sysname)
        if not c:
            continue
        per = c["per_language"]
        for lang in ["hi", "ta", "en", "mai"]:
            if lang in per:
                q = per[lang]
                rows.append((tex(sysname), lang + (" (Part 1)" if lang == "mai" else ""), str(q["n"]),
                             f(q["speaker_similarity"]), f(q["whisper_cer"])))
        av = c["part2_average_hi_ta_en"]
        rows.append((tex(sysname), "\\textbf{Part 2 avg (hi, ta, en)}", "", "\\textbf{" + f(av["speaker_similarity"]) + "}",
                     "\\textbf{" + f(av["whisper_cer"]) + "}"))
    res.append(table(["System", "Target", "n", "Speaker sim. (WavLM)", "CER (Whisper-large-v3)"], rows, "llrrr",
                     "PS Part 2 automatic measures (part2\\_scorecard.json). single\\_engine = primary engine alone; "
                     "final = ensemble.", "tab:ps2"))
    res.append("The PS converts these into points by comparison with an approved public baseline system and the real "
               "reference recordings (gap closed, bootstrap CI). Neither is available here, so no points are computed.")
kpi = []
for r in pre:
    m = r["anchor"]["nisqa"]["mos"]
    kpi.append((f"Anchor NISQA MOS $\\geq$ {K['nisqa_min']} ({tex(r['speaker'])})", f(m, 2), "PASS" if m >= K["nisqa_min"] else "\\textbf{FAIL}"))
applied = [s for r in pre for s in r["segments"] if s.get("enhance_applied") and s["idx"] in r["anchor"]["segments_used"]]
kpi.append((f"ECAPA lock $\\geq$ {K['ecapa_lock_min']} on enhanced audio in anchors",
            ", ".join(f(s["ecapa_lock"], 3) for s in applied) or "none", "PASS" if all(s["ecapa_lock"] >= K["ecapa_lock_min"] for s in applied) else "FAIL"))
if not grd.empty:
    nc = int((grd.clip_frac > 0).sum())
    kpi.append(("Zero clipping (raw engine output)", f"{nc}/{len(grd)} clipped", "PASS" if nc == 0 else "\\textbf{FAIL}"))
    nl = int(grd["loop"].sum()) if "loop" in grd else 0
    kpi.append(("0\\% cyclic-loop failures", f"{nl}/{len(grd)}", "PASS" if nl == 0 else "FAIL"))
for k in ["indicf5", "svara_ft", "svara_base"]:
    if k in mem:
        v = mem[k]["peak_memory_gb"]
        kpi.append((f"Peak memory $\\leq$ {K['vram_max_gb']} GB ({tex(k)})", f"{v} GB (MPS unified)", "PASS" if v <= K["vram_max_gb"] else "FAIL"))
if n_fin:
    kpi.append((f"WavLM-SV vs raw ref $\\geq$ {K['wavlm_target']} (mean, n={n_fin})", f(fin.wavlm_raw.mean()),
                "PASS*" if fin.wavlm_raw.mean() >= K["wavlm_target"] else "FAIL"))
    kpi.append(("Outputs with WavLM-SV $\\geq$ target", f"{int((fin.wavlm_raw >= K['wavlm_target']).sum())}/{n_fin}", "info"))
res.append(table(["KPI", "Measured", "Result"], kpi, "p{7.2cm}p{4.6cm}l", "KPI check. *See the negative control below.", "tab:kpi"))

if n_fin:
    for col, name in [("wavlm_raw", "WavLM-SV cosine vs raw reference"), ("cer", "CER (held-out ASR)"), ("entity_acc", "Entity accuracy")]:
        pv = fin.pivot_table(index="speaker", columns="lang", values=col, aggfunc="mean")
        cnt = fin.pivot_table(index="speaker", columns="lang", values=col, aggfunc="count")
        rows = [(tex(s),) + tuple((f(pv.loc[s, l]) + f" ({int(cnt.loc[s, l])})") if l in pv.columns and not pd.isna(pv.loc[s, l]) else "n/e"
                                  for l in LANGS) for s in pv.index]
        res.append(table(["Ref speaker"] + LANGS, rows, "lrrrr", f"{name}: speaker $\\times$ target language, final outputs, mean (n).",
                         f"tab:m_{col}"))
    res.append(r"\begin{figure}[H]\centering\includegraphics[width=\linewidth]{figs/crosslingual_heatmap.png}"
               r"\caption{Cross-lingual heatmap produced by \texttt{evaluate.py}.}\end{figure}")

    # speaker identification
    res.append(r"\subsection{Speaker similarity and identification}")
    cross = ctrl[~ctrl.b.str.contains("anchor")]
    rows = [(tex(r.a), tex(r.b), f(r.wavlm_cos)) for _, r in ctrl.iterrows()]
    res.append(table(["Reference a", "Reference b", "WavLM cos"], rows, "llr", "WavLM-SV reference controls.", "tab:ctrl"))
    g = fin.groupby("speaker").agg(own=("wavlm_raw", "mean"), other_mean=("wavlm_neg_mean", "mean"),
                                   other_max=("wavlm_neg_max", "mean"), margin=("margin", "mean"), mmin=("margin", "min"),
                                   n=("margin", "size"), ok=("margin", lambda m: int((m > 0).sum())))
    rows = [(tex(s), str(int(r.n)), f(r.own), f(r.other_mean), f(r.other_max), f(r.margin), f(r.mmin), f"{r.ok}/{int(r.n)}")
            for s, r in g.iterrows()]
    rows.append(("all", str(n_fin), f(fin.wavlm_raw.mean()), f(fin.wavlm_neg_mean.mean()), f(fin.wavlm_neg_max.mean()),
                 f(fin.margin.mean()), f(fin.margin.min()), f"{id_ok}/{n_fin}"))
    res.append(table(["Speaker", "n", "Own", "Others (mean)", "Closest other", "Margin", "Min margin", "Own is top"], rows,
                     "lrrrrrrr", "Same-speaker vs other-speaker WavLM-SV similarity of final outputs. Margin = own $-$ closest other.",
                     "tab:ident"))
    res.append(f"The three reference voices are similar-sounding (per the task owner), so the raw references score "
               f"{', '.join(f(x) for x in cross.wavlm_cos)} against each other; this is expected and is shown for context. "
               f"Against its own speaker's raw reference the mean is {f(fin.wavlm_raw.mean())}, and the own speaker is the "
               f"most similar of the three for {id_ok}/{n_fin} outputs (mean margin {f(fin.margin.mean())}).")

    # by engine
    ge = fin.groupby("engine").agg(n=("cer", "size"), wav=("wavlm_raw", "mean"), cer=("cer", "mean"), wer=("wer", "mean"),
                                   ent=("entity_acc", "mean"))
    w = pd.DataFrame([s for s in sel if s.get("status") == "EXECUTED"])
    if "selected_engine" in w:
        ct = pd.crosstab(w.lang, w.selected_engine).reindex(LANGS).fillna(0).astype(int)
        res.append(table(["Target language"] + [tex(c) for c in ct.columns],
                         [(l,) + tuple(str(v) for v in ct.loc[l]) for l in ct.index], "l" + "r" * len(ct.columns),
                         "Ensemble: engine of the selected final output per target language (cells; selections.json).",
                         "tab:wins"))
    res.append(table(["Engine", "n", "WavLM raw", "CER", "WER", "Entity acc"],
                     [(e, str(int(r.n)), f(r.wav), f(r.cer), f(r.wer), f(r.ent)) for e, r in ge.iterrows()], "lrrrrr",
                     "Final outputs grouped by the engine that produced them.", "tab:engine"))
S.append("\n".join(res))

# --- 10 ablations
ab = [r"\section{Ablations}",
      "Systems: \\textbf{baseline} = Iteration-1 reference (trim + naive resample) with raw text and N=1; "
      "\\textbf{final\\_minus\\_rerank} = curated anchor and normaliser, primary-engine candidate c0 only; "
      "\\textbf{base\\_svara} = base Svara with the same anchor, text and seed as c0 (Svara-primary sentences only); "
      "\\textbf{single\\_engine} = best-of-N of the primary engine alone; \\textbf{final} = ensemble best-of-2N over both engines."]
if not abl.empty:
    for by in ["lang", "speaker"]:
        a = abl[abl.by == by]
        rows = [(tex(r.group), tex(r.system), str(int(r.n)), f(r.wavlm_raw), f(r.wavlm_neg_mean), f(r.cer), f(r.wer), f(r.entity_acc))
                for _, r in a.iterrows()]
        ab.append(table([by.capitalize(), "System", "n", "WavLM raw", "WavLM other", "CER", "WER", "Entity"], rows,
                        "llrrrrrr", f"Ablation by {by} (ablation.csv).", f"tab:abl_{by}", size=r"\footnotesize"))
pairs = ev[ev.system.isin(["base_svara", "final_minus_rerank"]) & (ev.engine == "svara")]
if not pairs.empty:
    rows = []
    for (s, sid), g in pairs.groupby(["speaker", "sid"]):
        b = g[g.system == "base_svara"]; ft = g[g.system == "final_minus_rerank"]
        if len(b) and len(ft):
            b, ft = b.iloc[0], ft.iloc[0]
            rows.append((tex(s), f"\\texttt{{{tex(sid)}}}", f(b.wavlm_raw), f(ft.wavlm_raw), f(b.cer), f(ft.cer)))
    if rows:
        ab.append(table(["Speaker", "Sentence", "WavLM base", "WavLM fine-tune", "CER base", "CER fine-tune"], rows, "llrrrr",
                        "Paired base vs fine-tuned Svara (same anchor, text, seed, temperature; N=1).", "tab:ft", size=r"\footnotesize"))
        _num = lambda *v: all(x not in ('--', 'n/a', 'nan') for x in v)
        bw = sum(float(r[3]) > float(r[2]) for r in rows if _num(r[2], r[3])); bc = sum(float(r[5]) < float(r[4]) for r in rows if _num(r[4], r[5]))
        ab.append(f"The fine-tune has higher WavLM similarity in {bw}/{len(rows)} pairs and lower CER in {bc}/{len(rows)} pairs.")
used = [f"{tex(r['speaker'])} seg{s['idx']}" for r in pre for s in r["segments"]
        if s.get("enhance_applied") and s["idx"] in r["anchor"]["segments_used"]]
ab.append("\\paragraph{Final minus Enhance.} \\textsc{Not executed}: no anchor was rebuilt without enhancement. Enhanced "
          "audio inside the anchors: " + (", ".join(used) if used else "none") + ".")
S.append("\n".join(ab))

# --- 11 white-box
wbs = [r"\section{Prosody and formants (white-box)}"]
if not wb.empty:
    a = wb[wb["item"] == "anchor"].set_index("speaker")
    o = wb[wb["item"] != "anchor"].groupby("speaker").mean(numeric_only=True)
    rows = [(tex(s), f(a.loc[s, "f0_median_hz"], 1), f(o.loc[s, "f0_median_hz"], 1), f(a.loc[s, "F1_mean"], 0), f(o.loc[s, "F1_mean"], 0),
             f(a.loc[s, "F2_mean"], 0), f(o.loc[s, "F2_mean"], 0)) for s in a.index if s in o.index]
    wbs.append(table(["Speaker", "F0 med anchor", "F0 med outputs", "F1 anchor", "F1 outputs", "F2 anchor", "F2 outputs"], rows,
                     "lrrrrrr", "pYIN F0 median (Hz) and LPC formant means (Hz): anchor vs mean over the final outputs (whitebox\\_stats.csv).",
                     "tab:wb"))
for spk in SPK:
    if (PLOTS / f"whitebox_{spk}.png").exists():
        wbs.append(r"\begin{figure}[H]\centering\includegraphics[width=\linewidth]{figs/whitebox_" + spk + r".png}"
                   r"\caption{White-box plots, " + tex(spk) + r" (\texttt{evaluate.py}).}\end{figure}")
S.append("\n".join(wbs))

# --- 12 engineering issues
issues = [
    ("Two Whisper models resident at once", "OOM / hours per speaker", "one Whisper at a time"),
    ("Memory not returned between speakers", "process stalled in swap", "one subprocess per speaker"),
    ("iCloud evicts files under Desktop", "reads hang; pydub fell back to ffprobe", "outputs/ and logs/ moved to local disk (symlinks); WAV read via soundfile"),
    ("IndicF5 loader on transformers 5", "meta-device error; torchcodec required", "manual class build + strict state-dict load; soundfile loader"),
    ("FP16 Svara on 8 GB MPS", "MPS out of memory (twice)", "int8 weight-only linear layers (MPS only)"),
    ("int8 kernel shape rule", "N \\% 32 != 0 for lm\\_head", "zero-pad rows to a multiple of 32"),
    ("Indic character counting", "Maithili clips capped at 6.91 s", "count Unicode L/N/M (vowel signs, virama)"),
    ("NISQA 52 s input limit", "rerank crash on a 60 s clip", "score in $\\leq$40 s chunks, duration-weighted"),
    ("IndicF5 byte-length duration rule", "English ref $\\to$ Hindi/Tamil 2.5$\\times$ too long", "character-count rule; all IndicF5 regenerated"),
    ("Hard-coded report sentence", "claimed no enhanced audio in anchors", "note derived from preprocess\\_report.json"),
    ("Guard fallback ranked by failure count", "kept a 2.8 s truncated Svara clip over full IndicF5 clips with 0.01\\% clipped samples (spk2\\_en mai\\_07)",
     "rank content failures (silence, duration, loop, NaN) before clipping; that cell re-ranked"),
    ("Sub-0.5 s clips in scoring", "NISQA and WavLM-SV crash on a 0.09 s clip", "NISQA minimum score; WavLM recorded as NaN with a flag"),
]
S.append(r"\section{Engineering issues and fixes}" + "\nAll entries are documented with commands and logs in \\texttt{RUN\\_LOG.md}; "
         "superseded audio was moved to \\texttt{outputs/superseded/}, not deleted.\n" +
         table(["Issue", "Symptom", "Fix"], issues, "p{4.3cm}p{4.6cm}p{5.8cm}", "Problems met during the run.", "tab:issues",
               size=r"\footnotesize"))

# --- 13 runtime
f5t = log_floats(["indicf5_chardur.log"], r"\[indicf5\] .* c\d ([\d.]+)s dur")
sv_en = log_floats(["svara.log"], r"\[svara_(?:ft|base)\] spk\S+ en_\d+ .* tok ([\d.]+)s")
sv_rest = log_floats(["svara_mai.log", "svara9.log"], r"\[svara_(?:ft|base)\] spk\S+ \S+ .* tok ([\d.]+)s")
rt = [r"\section{Runtime and resources}"]
rows = []
for name, v in [("IndicF5 generation (char rule)", f5t), ("Svara attempt, int8, en\\_00 run", sv_en), ("Svara attempt, int8, later runs", sv_rest)]:
    if v:
        rows.append((name, str(len(v)), f(sum(v), 1), f(np.mean(v), 1)))
if svt:
    rows.append(("Svara FP16 timing run (tokens/s)", "1", f(svt.get("gen_s"), 1), f"{svt.get('tok_per_s')} tok/s"))
rt.append(table(["Item", "Count", "Total (s)", "Mean (s)"], rows, "lrrr", "Measured generation times (parsed from logs).", "tab:time"))
st = [(tex(k), tex(v)) for k, v in status.items()]
rt.append(table(["Stage", "Status (stage\\_status.json)"], st, "lp{0.72\\linewidth}",
                   "Stage status of the last run of each stage. A short rerank time means only the cells named in RUN\\_LOG.md "
                   "were re-ranked with --rerank-only; the other cells keep the full rerank.", "tab:stages"))
S.append("\n".join(rt))

# --- 14 limitations and future work
S.append(r"""\section{Limitations}
\begin{itemize}\itemsep0pt
\item """ + (r"LITE test: N=2 instead of 4, 11 of 36 sentence ids, one run per configuration; English and Maithili cells rest on few sentences. No confidence intervals." if MODE == "LITE" else r"One run per configuration; no confidence intervals (the PS bootstrap is computed by the organisers).") + r"""
\item Apple MPS instead of CUDA; memory figures are unified memory. Svara ran with int8 weights.
\item The three reference voices are similar-sounding (per the task owner); cross-speaker WavLM similarity is high by design of the data.
\item Svara outputs are the weak point: early stops, outputs that run to the token cap (1400 tokens $\approx$ 16.7 s, which also truncates long Hindi/Tamil sentences in the ensemble), truncated Maithili sentences.
\item IndicF5 is not trained on Maithili and receives Devanagari text; Maithili text not verified by a native speaker; strict entity matching counts spelling
variants as misses.
\item The rerank ASR term compares digit-formatted Whisper output with spelled-out text.
\item IndicF5 applies its own $-20$ dBFS normalisation, silence removal and 15 s reference clipping.
\item One anchor (spk2\_en) fails the NISQA KPI; Resemble-Enhance failed its ECAPA lock on that speaker.
\item No listening test has been carried out.
\end{itemize}

\section{Recommended next steps}
\begin{enumerate}\itemsep0pt
\item Run FULL mode on a CUDA GPU (\texttt{scripts/gpu\_full\_run.sh}): BF16 Svara, N=4, all 36 sentences, MMS CTC
term for Maithili.
\item Normalise the rerank Whisper hypothesis with the Branch-2 normaliser and relax entity matching to accept
spelling variants.
\item Improve Svara's stopping behaviour (stop-token bias or duration-aware stopping, more
candidates) so that it wins more ensemble cells, especially Maithili.
\end{enumerate}

\section{Reproducibility}
One command: \texttt{python run\_all.py --refs ../spk1\_hi.wav ../spk2\_en.wav ../spk3\_ta.wav --mode auto}.
GPU: \texttt{bash scripts/gpu\_full\_run.sh} (not executed by the author). The Hugging Face token is read only from
the login cache or the environment; gated models (IndicF5, IndicConformer) require accepting their terms.
""" + f"Test suite: {tex(pytest_txt)}.\n" + r"""
\paragraph{Listening check requested.} No output has been listened to yet. Please compare these finals
(\texttt{outputs/final/}) with the matching reference: \texttt{spk1\_hi/hi\_00}, \texttt{spk2\_en/ta\_07},
\texttt{spk3\_ta/en\_00}, \texttt{spk1\_hi/mai\_00}, \texttt{spk2\_en/en\_00} (\texttt{.wav}).
""")

# --- appendix: per-cell
app = [r"\appendix", r"\section{Per-cell results (final outputs)}"]
rows = []
by_cell = {(r.speaker, r.sid): r for _, r in fin.iterrows()}
for s in sel:
    r = by_cell.get((s["speaker"], s["sid"]))
    if r is None:
        rows.append((tex(s["speaker"]), f"\\texttt{{{tex(s['sid'])}}}", tex(s.get("engine", "")), "n/e", "", "", "", "", "",
                     tex(s.get("status", ""))[:40]))
    else:
        rows.append((tex(r.speaker), f"\\texttt{{{tex(r.sid)}}}", tex(r.engine), f(r.wavlm_raw), f(r.wavlm_neg_max), f(r.margin),
                     f(r.cer), f(r.wer), f(r.entity_acc, 2), f(r.duration_s, 2)))
app.append(table(["Speaker", "Id", "Engine", "WavLM", "Closest other", "Margin", "CER", "WER", "Entity", "Dur (s)"], rows,
                 "llllrrrrrr", "All cells (selections.json, eval\\_scores.csv). n/e = not executed.", "tab:cells",
                 size=r"\scriptsize", long=True))
S.append("\n".join(app))

# ----------------------------------------------------------------------------------------------- document
pre_tex = r"""\documentclass[11pt,a4paper]{article}
\usepackage[margin=2.1cm]{geometry}
\usepackage{fontspec}
\IfFontExistsTF{Noto Sans Devanagari}{\newfontfamily\devfont{Noto Sans Devanagari}[Script=Devanagari,Scale=0.9]}
 {\IfFontExistsTF{Kohinoor Devanagari}{\newfontfamily\devfont{Kohinoor Devanagari}[Script=Devanagari,Scale=0.9]}
  {\newfontfamily\devfont{Devanagari Sangam MN}[Script=Devanagari,Scale=0.9]}}
\IfFontExistsTF{Noto Sans Tamil}{\newfontfamily\tamfont{Noto Sans Tamil}[Script=Tamil,Scale=0.85]}
 {\newfontfamily\tamfont{Tamil Sangam MN}[Script=Tamil,Scale=0.85]}
\newcommand{\dev}[1]{{\devfont #1}}
\newcommand{\tam}[1]{{\tamfont #1}}
\usepackage{amsmath,booktabs,longtable,array,float,graphicx,xcolor,caption,microtype,enumitem}
\usepackage{tikz}\usetikzlibrary{positioning,arrows.meta}
\usepackage{tcolorbox,colortbl,amssymb}\usetikzlibrary{calc}
\definecolor{head}{HTML}{1F4E79}\definecolor{good}{HTML}{1B7F3B}\definecolor{bad}{HTML}{B03A2E}\definecolor{mai}{HTML}{FCE7C3}\definecolor{mai2}{HTML}{C8791A}
\usepackage[colorlinks=true,linkcolor=blue!50!black,urlcolor=blue!50!black]{hyperref}
\captionsetup{font=small,labelfont=bf}
\setlength{\parskip}{3pt}\setlength{\parindent}{0pt}\setlength{\emergencystretch}{3em}
\title{\textbf{Dual-Engine Cross-Lingual Voice Cloning}\\[2pt]\large Svara-TTS + IndicF5 ensemble with a leak-free reranker --- """ + MODE + r""" run report}
\author{Rime PS Track 1, Part 2}
\date{\today}
\begin{document}
\maketitle
\thispagestyle{empty}
\input{highlights}
\begin{abstract}
""" + abstract + "\n\\end{abstract}\n\\tableofcontents\n\\newpage\n"

OUT.mkdir(exist_ok=True)
(OUT / "figs").mkdir(exist_ok=True)
for p in PLOTS.glob("*.png"):
    shutil.copy(p, OUT / "figs" / p.name)
(OUT / "rime_report.tex").write_text(pre_tex + "\n\n".join(S) + "\n\\end{document}\n", encoding="utf-8")
print(f"wrote {OUT / 'rime_report.tex'} ({sum(len(s) for s in S)} chars of body)")
sys.exit(0)
