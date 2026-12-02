"""Fill rerank's CPU cache (pYIN F0 stats, NISQA) for every existing final/final_alt candidate, reproducing exactly the
audio run_rerank will score (guards.check normalisation -> 16 kHz resample). Run while an engine uses the GPU."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import audio_utils as au  # noqa: E402
import guards  # noqa: E402
import rerank  # noqa: E402

CFG = au.CFG
texts = {d["id"]: d for d in json.loads((ROOT / CFG["paths"]["reports"] / "normalized_text.json").read_text())}
ids = set(CFG["lite"]["subset"])
n = 0
for mp in sorted((ROOT / CFG["paths"]["candidates"]).glob("*/*/*.json")):
    m = json.loads(mp.read_text())
    if m.get("variant") not in ("final", "final_alt") or m["sid"] not in ids or not mp.with_suffix(".wav").exists():
        continue
    y, sr = au.load_mono(mp.with_suffix(".wav"))
    _, y_norm = guards.check(y, sr, texts[m["sid"]]["normalized"], m.get("snac_codes"))
    rerank._cached("nisqa24", y_norm, lambda v: au.nisqa(v, 24000))
    rerank._cached("f0", au.resample(y_norm, 24000, 16000), rerank.f0_logstats)
    n += 1
for spk in sorted(p.name for p in (ROOT / CFG["paths"]["anchors"]).iterdir() if p.is_dir()):
    a16, _ = au.load_mono(ROOT / CFG["paths"]["anchors"] / spk / "anchor_16k.wav")
    rerank._cached("f0", a16, rerank.f0_logstats)
print("cached", n, "candidates")
