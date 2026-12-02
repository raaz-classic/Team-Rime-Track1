#!/usr/bin/env python3
"""Create immutable outputs.zip and outputs_hash.txt from a completed Part 2 manifest."""
from __future__ import annotations

import argparse
import csv
import hashlib
import re
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

LANGS = ("hi", "ta", "en")
REQUIRED = {"item_id", "language", "system_status", "baseline_status", "output_wav", "baseline_wav"}


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        rd = csv.DictReader(f)
        missing = REQUIRED - set(rd.fieldnames or ())
        if missing:
            raise ValueError(f"manifest missing columns: {', '.join(sorted(missing))}")
        rows = list(rd)
    if len(rows) != 75:
        raise ValueError(f"expected 75 selected Part 2 items, found {len(rows)}")
    counts = {lang: sum(r["language"] == lang for r in rows) for lang in LANGS}
    if counts != {lang: 25 for lang in LANGS}:
        raise ValueError(f"expected 25 items per language, got {counts}")
    seen = set()
    for row in rows:
        item_id = row["item_id"]
        if not re.fullmatch(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+", item_id, flags=re.ASCII):
            raise ValueError(f"invalid pooled item ID for safe archive naming: {item_id!r}")
        if item_id in seen:
            raise ValueError(f"duplicate pooled item ID: {item_id}")
        seen.add(item_id)
        for key in ("system_status", "baseline_status"):
            if not row.get(key, "").startswith("EXECUTED"):
                raise ValueError(f"{row['item_id']}: {key} is not EXECUTED")
        for key in ("output_wav", "baseline_wav"):
            if not Path(row[key]).is_file():
                raise FileNotFoundError(f"{row['item_id']}: missing {key}: {row[key]}")
    return rows


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def create_archive(manifest: Path, output_root: Path) -> tuple[Path, Path, str]:
    rows = read_rows(manifest)
    score_status_path = output_root / "reports" / "part2_pair_score_status.json"
    if not score_status_path.is_file():
        raise FileNotFoundError(f"paired score status is missing: {score_status_path}")
    import json
    score_status = json.loads(score_status_path.read_text(encoding="utf-8"))
    if score_status.get("status") != "EXECUTED" or score_status.get("items") != 75:
        raise ValueError(f"paired scoring is not complete for all 75 items: {score_status}")
    output_root.mkdir(parents=True, exist_ok=True)
    archive = output_root / "outputs.zip"
    hash_file = output_root / "outputs_hash.txt"
    if archive.exists() or hash_file.exists():
        raise FileExistsError(f"output lock already exists under {output_root}; never overwrite it; choose a new output root")
    fd, temp_name = tempfile.mkstemp(prefix=".outputs-", suffix=".zip.tmp", dir=output_root)
    import os
    os.close(fd)
    temp = Path(temp_name)
    try:
        with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True) as zf:
            for row in sorted(rows, key=lambda r: r["item_id"].encode("utf-8")):
                item_path = PurePosixPath(row["item_id"] + ".wav")
                zf.write(row["output_wav"], str(PurePosixPath("system") / item_path))
                zf.write(row["baseline_wav"], str(PurePosixPath("midterm_svara4k") / item_path))
        with zipfile.ZipFile(temp, "r") as zf:
            bad = zf.testzip()
            if bad:
                raise IOError(f"ZIP integrity check failed at {bad}")
            if len(zf.namelist()) != 150:
                raise IOError(f"expected 150 WAV entries, got {len(zf.namelist())}")
        digest = sha256_file(temp)
        # Hard links make publication atomic and fail if another process locked the output concurrently.
        os.link(temp, archive)
        hash_tmp = output_root / ".outputs_hash.txt.tmp"
        hash_tmp.write_text(f"{digest}  outputs.zip\n", encoding="ascii")
        try:
            os.link(hash_tmp, hash_file)
        except Exception:
            archive.unlink(missing_ok=True)
            raise
        hash_tmp.unlink(missing_ok=True)
        return archive, hash_file, digest
    finally:
        temp.unlink(missing_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="output-lock root")
    args = ap.parse_args()
    archive, hash_file, digest = create_archive(args.manifest.resolve(), args.out.resolve())
    print(f"Created {archive} ({digest}) and {hash_file}; archive contains one ensemble and one mid-term baseline WAV per item.")


if __name__ == "__main__":
    main()
