import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = re.compile(r"wavlm|WavLM|indic-conformer|indic_conformer|IndicConformer|indicconformer", re.I)


def test_no_heldout_models_upstream():
    for f in ["rerank.py", "preprocess_pipeline.py", "audio_utils.py", "guards.py", "engines.py"]:
        p = ROOT / f
        if p.exists():
            code = "\n".join(l for l in p.read_text().splitlines() if not l.strip().startswith("#"))
            # docstrings may mention the rule; forbid any import / call / model id
            hits = [m.group(0) for m in FORBIDDEN.finditer(code)
                    if not re.search(r"Held-out evaluators|held-out|NOT", code[max(0, m.start() - 80):m.start()])]
            assert not hits, f"{f} references held-out evaluator: {hits}"


def test_no_hf_token_strings():
    pat = re.compile(r"hf_[A-Za-z0-9]{30,}")
    for p in ROOT.rglob("*"):
        if p.is_file() and ".cache" not in p.parts and p.suffix in {".py", ".md", ".yaml", ".json", ".txt", ".csv", ".ipynb", ".sh", ""}:
            try:
                assert not pat.search(p.read_text(errors="ignore")), p
            except IsADirectoryError:
                pass
