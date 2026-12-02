import subprocess
import sys
from pathlib import Path

import pytest

import preprocess_pipeline as pp

ROOT = Path(__file__).resolve().parents[1]


def test_ref_language_resolution():
    assert pp.ref_language(Path("anyone.wav"), "ta") == "ta"
    assert pp.ref_language(Path("spk2_en.wav")) == "en"
    assert pp.ref_language(Path("asha_hi.wav")) == "hi"
    with pytest.raises(ValueError):
        pp.ref_language(Path("john.wav"))           # no silent Hindi default any more


def test_custom_sentences_and_out_dir(tmp_path):
    csv = tmp_path / "sentences.csv"
    csv.write_text("sentence_id,text\nm1,नमस्कार अहाँ केहन छी\nm2,आइ बहुत गर्मी अछि\n", encoding="utf-8")
    out = tmp_path / "run"
    ref = tmp_path / "voice_en.wav"
    ref.write_bytes(b"")                              # only existence is checked by the text stage
    r = subprocess.run([sys.executable, str(ROOT / "run_all.py"), "--refs", str(ref), "--mode", "OFFLINE",
                        "--sentences-file", str(csv), "--text-lang", "mai", "--out", str(out), "--stages", "text"],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    import json
    norm = json.loads((out / "reports" / "normalized_text.json").read_text())
    assert [d["id"] for d in norm] == ["m1", "m2"] and all(d["language"] == "mai" for d in norm)
    assert not (ROOT / "outputs" / "reports" / "m1").exists()
