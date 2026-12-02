import json
import sys
from pathlib import Path

import numpy as np
import torch

import engines
import run_all as ra


def test_midterm_baseline_jobs_cover_every_cell_independent_of_router():
    texts = {"a": {"language": "hi"}, "b": {"language": "en"}}
    old_subset = ra.CFG["lite"]["subset"]
    try:
        ra.CFG["lite"]["subset"] = ["a", "b"]
        assert ra.midterm_baseline_jobs("FULL", texts, ["speaker_1", "speaker_2"]) == [
            ("speaker_1", "a"), ("speaker_1", "b"), ("speaker_2", "a"), ("speaker_2", "b")]
    finally:
        ra.CFG["lite"]["subset"] = old_subset


def test_midterm_baseline_uses_light_reference_raw_text_and_resumes(tmp_path, monkeypatch):
    speaker = "voice_en"
    anchors = tmp_path / "anchors" / speaker
    anchors.mkdir(parents=True)
    (anchors / "baseline_ref_text.txt").write_text("hello there", encoding="utf-8")
    (anchors / "ref_text.txt").write_text("hello there", encoding="utf-8")
    for name in ("anchor_24k.wav", "anchor_16k.wav", "raw_16k.wav"):
        (anchors / name).write_bytes(b"unused")
    torch.save({"svara_prompt_tokens": [1, 2, 3]}, anchors / "anchor_snac.pt")
    (anchors / "baseline_24k.wav").write_bytes(b"light-reference")
    torch.save({"svara_prompt_tokens": [1, 2, 3]}, anchors / "baseline_snac.pt")

    monkeypatch.setattr(ra, "REP", tmp_path / "reports")
    monkeypatch.setitem(ra.CFG["paths"], "anchors", str(tmp_path / "anchors"))
    monkeypatch.setitem(ra.CFG["paths"], "candidates", str(tmp_path / "candidates"))
    monkeypatch.setitem(ra.CFG["paths"], "midterm_baseline", str(tmp_path / "midterm_baseline"))
    monkeypatch.setitem(ra.CFG["lite"], "subset", ["en_item"])
    monkeypatch.setattr(ra.au, "peak_memory_gb", lambda: 0.0)
    monkeypatch.setattr(ra.au, "free_memory", lambda: None)

    calls = []

    class FakeSvara:
        def __init__(self, repo):
            self.repo = repo
        def generate(self, text, ref_tokens, ref_text, **kwargs):
            calls.append((text, ref_text, ref_tokens, kwargs["seed"]))
            return np.full(24000, 0.1, dtype=np.float32), [1, 2], {
                "hit_eos": True, "new_tokens": 7, "gen_s": 0.1, "non_audio_tokens": 1,
                "max_new_tokens": 30, "weights": "mock", "chunks": 1,
            }
        def close(self):
            pass

    monkeypatch.setattr(engines, "SvaraEngine", FakeSvara)
    texts = {"en_item": {"language": "en", "raw": "Hello there.", "normalized": "HELLO THERE"}}
    result = ra.run_midterm_baseline("FULL", texts, [speaker])
    wav = tmp_path / "midterm_baseline" / speaker / "en_item.wav"
    meta = json.loads(wav.with_suffix(".json").read_text())
    assert wav.is_file() and result["generated"] == 1
    assert calls[0][0] == "Hello there." and calls[0][1] == "hello there"
    assert meta["system"] == "midterm_svara4k" and meta["reference_kind"] == "baseline"
    assert meta["text_used"] == "Hello there." and meta["complete_eos"] is True
    result2 = ra.run_midterm_baseline("FULL", texts, [speaker])
    assert result2["generated"] == 0 and result2["reused"] == 1 and len(calls) == 1


def test_pair_score_calculation_keeps_system_and_baseline_separate(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import score_part2_pair as scoring

    audio = {
        "ref": (np.ones(16000, dtype=np.float32), 16000),
        "system": (np.ones(16000, dtype=np.float32), 16000),
        "baseline": (-np.ones(16000, dtype=np.float32), 16000),
    }
    def loader(path):
        return audio[path]
    loader.resample = lambda y, sr_in, sr_out: y
    row = {"item_id": "TEAM/item_01", "language": "en", "speaker_id": "spk_1", "text": "hello",
           "reference_wav": "ref", "output_wav": "system", "baseline_wav": "baseline"}
    scores = scoring.score_rows([row], audio_loader=loader,
        embed_fn=lambda y: np.array([float(y[0]), 0.0]),
        transcribe_fn=lambda y, lang: "hello", cosine_fn=lambda a, b: float(np.dot(a, b)),
        cer_fn=lambda ref, hyp: 0.0)
    assert scores[0]["ensemble_wavlm_similarity"] == 1.0
    assert scores[0]["midterm_svara4k_wavlm_similarity"] == -1.0
    assert scores[0]["wavlm_delta_ensemble_minus_baseline"] == 2.0
    assert scores[0]["ensemble_whisper_cer"] == scores[0]["midterm_svara4k_whisper_cer"] == 0.0


def test_pair_score_cache_reuses_only_identical_audio_and_evaluator_inputs(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import score_part2_pair as scoring

    files = {}
    audio = {}
    for name, values in (("ref", [1.0] * 16000), ("system", [1.0] * 16000), ("baseline", [-1.0] * 16000)):
        path = tmp_path / f"{name}.wav"
        path.write_bytes(name.encode())  # file digest keys the cache; loader is a mocked audio reader
        files[name] = str(path)
        audio[str(path)] = (np.asarray(values, dtype=np.float32), 16000)
    def loader(path):
        return audio[path]
    loader.resample = lambda y, sr_in, sr_out: y
    row = {"item_id": "TEAM/item_01", "language": "en", "speaker_id": "spk_1", "text": "hello",
           "reference_wav": files["ref"], "output_wav": files["system"], "baseline_wav": files["baseline"]}
    kwargs = dict(audio_loader=loader, embed_fn=lambda y: np.array([float(y[0]), 0.0]),
                  transcribe_fn=lambda y, lang: "hello", cosine_fn=lambda a, b: float(np.dot(a, b)),
                  cer_fn=lambda ref, hyp: 0.0, cache_dir=tmp_path / "cache", cache_identity={"asr": "pinned"})
    first = scoring.score_rows([row], **kwargs)
    second = scoring.score_rows([row], **{**kwargs, "embed_fn": lambda _: (_ for _ in ()).throw(AssertionError("cache miss")),
                                             "transcribe_fn": lambda *_: (_ for _ in ()).throw(AssertionError("cache miss"))})
    assert first == second


def test_output_lock_archive_is_complete_and_immutable(tmp_path):
    import csv
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import package_part2_outputs as packager

    rows = []
    for lang in ("hi", "ta", "en"):
        for i in range(25):
            item = f"TEAM/{lang}_{i:02d}"
            sys_wav = tmp_path / "audio" / "system" / f"{lang}_{i:02d}.wav"
            base_wav = tmp_path / "audio" / "baseline" / f"{lang}_{i:02d}.wav"
            sys_wav.parent.mkdir(parents=True, exist_ok=True)
            base_wav.parent.mkdir(parents=True, exist_ok=True)
            sys_wav.write_bytes(b"system audio")
            base_wav.write_bytes(b"baseline audio")
            rows.append({"item_id": item, "language": lang, "system_status": "EXECUTED",
                         "baseline_status": "EXECUTED", "output_wav": str(sys_wav), "baseline_wav": str(base_wav)})
    manifest = tmp_path / "outputs_manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    reports = tmp_path / "lock" / "reports"
    reports.mkdir(parents=True)
    (reports / "part2_pair_score_status.json").write_text(json.dumps({"status": "EXECUTED", "items": 75}))

    archive, hash_file, digest = packager.create_archive(manifest, tmp_path / "lock")
    import zipfile
    with zipfile.ZipFile(archive) as zf:
        names = zf.namelist()
        assert len(names) == 150
        assert "system/TEAM/hi_00.wav" in names
        assert "midterm_svara4k/TEAM/hi_00.wav" in names
    assert hash_file.read_text().startswith(digest)
    import pytest
    with pytest.raises(FileExistsError):
        packager.create_archive(manifest, tmp_path / "lock")


def test_input_catalog_refuses_answers_and_external_references(tmp_path):
    import csv
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_part2_selected as adapter

    inputs = tmp_path / "inputs"
    answers = tmp_path / "answers"
    inputs.mkdir(); answers.mkdir()
    answer_wav = answers / "speaker.wav"
    answer_wav.write_bytes(b"not an input")
    catalog = tmp_path / "catalog.csv"
    with catalog.open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(adapter.FIELDS)); wr.writeheader()
        wr.writerow({"item_id": "TEAM/item_1", "language": "hi", "speaker_id": "spk1",
                     "reference_wav": str(answer_wav), "ref_lang": "hi", "text": "नमस्ते"})
    import pytest
    with pytest.raises(ValueError, match="answers/"):
        adapter.read_catalog(catalog, inputs)


def test_frozen_checkpoint_verifier_hashes_local_files_without_download(tmp_path, monkeypatch):
    import hashlib
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import verify_frozen_checkpoints as verifier

    monkeypatch.setattr(verifier, "ROOT", tmp_path)
    monkeypatch.setattr(verifier, "REQUIRED", {"dummy/model"})
    (tmp_path / "config.yaml").write_text("model_revisions:\n  dummy/model: abc123\n", encoding="utf-8")
    snap = tmp_path / "snapshot"; snap.mkdir()
    weights = snap / "weights.safetensors"; weights.write_bytes(b"frozen model bytes")
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    manifest = tmp_path / "hashes.json"
    manifest.write_text(json.dumps({"files": [{"repo_id": "dummy/model", "revision": "abc123",
        "relative_path": "weights.safetensors", "size_bytes": weights.stat().st_size,
        "sha256": digest, "status": "HASHED"}]}), encoding="utf-8")
    calls = []
    monkeypatch.setattr(verifier, "snapshot_download", lambda **kw: calls.append(kw) or snap)
    result = verifier.verify(manifest)
    assert result["status"] == "EXECUTED" and result["download_performed"] is False
    assert result["models"]["dummy/model"]["files"][0]["status"] == "MATCH"
    assert calls == [{"repo_id": "dummy/model", "revision": "abc123", "local_files_only": True}]
    weights.write_bytes(b"different")
    assert verifier.verify(manifest)["status"].startswith("NOT EXECUTED")
