#!/usr/bin/env python3
"""Verify required local HF checkpoint files against the frozen SHA-256 manifest; never downloads models."""
from __future__ import annotations

import argparse
import hashlib
import importlib.resources
import json
from pathlib import Path

import yaml
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = {
    "InterIIT-RIME/svara_4ksamples_finetuned", "hubertsiuzdak/snac_24khz", "ai4bharat/IndicF5",
    "SWivid/F5-TTS",
    "charactr/vocos-mel-24khz", "ResembleAI/resemble-enhance", "speechbrain/spkrec-ecapa-voxceleb",
    "openai/whisper-large-v3", "openai/whisper-medium", "microsoft/wavlm-base-plus-sv",
}
EXTERNAL_REQUIRED = {"torchmetrics:NISQA-DIM", "silero-vad"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(manifest_path: Path) -> dict:
    frozen = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = frozen.get("files", [])
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    model_revisions = cfg.get("model_revisions", {})
    report = {"status": "EXECUTED", "download_performed": False, "manifest": str(manifest_path), "models": {}}
    failures = []
    for repo in sorted(REQUIRED):
        revision = model_revisions.get(repo)
        expected = [r for r in rows if r.get("repo_id") == repo and r.get("revision") == revision
                    and r.get("status") == "HASHED"]
        if not revision or not expected:
            failures.append(f"{repo}: frozen manifest has no HASHED files for pinned revision {revision!r}")
            continue
        try:
            snapshot = Path(snapshot_download(repo_id=repo, revision=revision, local_files_only=True))
        except Exception as exc:
            failures.append(f"{repo}@{revision}: exact snapshot is not cached ({type(exc).__name__})")
            report["models"][repo] = {"revision": revision, "status": "NOT CACHED"}
            continue
        checked = []
        for item in expected:
            path = snapshot / item["relative_path"]
            if not path.is_file():
                failures.append(f"{repo}@{revision}/{item['relative_path']}: missing")
                checked.append({"file": item["relative_path"], "status": "MISSING"})
                continue
            actual_size = path.stat().st_size
            actual_sha = sha256(path)
            if actual_size != item["size_bytes"] or actual_sha != item["sha256"]:
                failures.append(f"{repo}@{revision}/{item['relative_path']}: SHA-256/size differs from freeze")
                status = "MISMATCH"
            else:
                status = "MATCH"
            checked.append({"file": item["relative_path"], "size_bytes": actual_size,
                            "sha256": actual_sha, "status": status})
        report["models"][repo] = {"revision": revision, "snapshot": str(snapshot), "files": checked,
                                  "status": "MATCH" if all(x["status"] == "MATCH" for x in checked) else "FAIL"}
    # These checkpoints are not stored in Hugging Face snapshots. Verify them from
    # the pinned Python packages/runtime cache without fetching or changing files.
    for asset_id in sorted(EXTERNAL_REQUIRED):
        expected = [r for r in rows if r.get("repo_id") == asset_id and r.get("status") == "HASHED"]
        if not expected:
            failures.append(f"{asset_id}: frozen manifest has no HASHED local checkpoint")
            continue
        checked = []
        for item in expected:
            if asset_id == "silero-vad":
                path = Path(str(importlib.resources.files("silero_vad.data").joinpath("silero_vad.jit")))
            else:
                path = Path(item["relative_path"]).expanduser()
            if not path.is_file():
                failures.append(f"{asset_id}/{item['relative_path']}: missing")
                checked.append({"file": item["relative_path"], "status": "MISSING"})
                continue
            actual_size, actual_sha = path.stat().st_size, sha256(path)
            status = "MATCH" if (actual_size == item["size_bytes"] and actual_sha == item["sha256"]) else "MISMATCH"
            if status != "MATCH":
                failures.append(f"{asset_id}/{item['relative_path']}: SHA-256/size differs from freeze")
            checked.append({"file": item["relative_path"], "size_bytes": actual_size,
                            "sha256": actual_sha, "status": status})
        report["models"][asset_id] = {"files": checked,
                                      "status": "MATCH" if all(x["status"] == "MATCH" for x in checked) else "FAIL"}
    if failures:
        report["status"] = "NOT EXECUTED - frozen checkpoint verification failed"
        report["failures"] = failures
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=ROOT / "checkpoint_hashes_a4000.json")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/reports/frozen_checkpoint_verification.json")
    args = ap.parse_args()
    result = verify(args.manifest.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Frozen checkpoint verification: {result['status']} (download_performed=false); report: {args.out}")
    if result["status"] != "EXECUTED":
        for failure in result["failures"]:
            print(f"FAIL: {failure}")
        raise SystemExit(2)


if __name__ == "__main__":
    main()
