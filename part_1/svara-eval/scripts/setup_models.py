#!/usr/bin/env python3
"""Download (or copy) the model weights into models/ and verify them.

The weights are not in git. They are shared in a Google Drive folder that
contains the same files listed in scripts/models.sha256:

    indiclid/indiclid-ftn/model_baseline_roman.bin
    indiclid/indiclid-ftr/model_baseline_roman.bin
    indiclid/indiclid-bert/basline_nn_simple.pt
    indicconformer_stt_mai_hybrid_rnnt_large.nemo
    svara_checkpoints/after_004000/{config.json, model.safetensors, ...}

With --with-compare, also the two checkpoints used by compare_two_models.py
(scripts/models_compare.sha256):

    svara_checkpoints/merged_model/
    svara_checkpoints/merged_model_small/

Usage (from part_1/svara-eval, with the tts env active):
    python scripts/setup_models.py                      # download from Google Drive
    python scripts/setup_models.py --with-compare       # + the two comparison checkpoints
    python scripts/setup_models.py --from-dir ~/Downloads/models   # use a local copy
    python scripts/setup_models.py --verify-only        # just check what is in models/

Files are matched by their path ending (e.g. ".../indiclid-ftn/model_baseline_roman.bin"),
so the Drive folder may wrap them in an extra "models/" folder or not.
Only the files that are missing or corrupt are downloaded. Every file is checked
against its SHA-256, so the script can be re-run after an interrupted download.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import os
import shutil
import sys
import time
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[1]
MANIFEST = REPO_DIR / "scripts" / "models.sha256"
COMPARE_MANIFEST = REPO_DIR / "scripts" / "models_compare.sha256"
DEFAULT_MODELS_DIR = REPO_DIR / "models"
DEFAULT_DRIVE_FOLDER = "https://drive.google.com/drive/folders/1QLnVL4EwniT6B8TQ2Ngea8hhpLMR8bKf"
INDICLID_LINK = REPO_DIR / "third_party" / "IndicLID" / "Inference" / "models"


def read_manifest(path: Path) -> dict[str, str]:
    entries = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, relative = line.split(maxsplit=1)
            entries[relative.strip()] = digest
    return entries


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def is_valid(path: Path, expected: str, verify: bool) -> bool:
    if not path.is_file():
        return False
    return sha256(path) == expected if verify else True


def match_suffix(candidates: list, parts_of, relative: str, where: str):
    """Pick the candidate whose path ends with the longest part of `relative`."""
    parts = Path(relative).parts
    candidates = [item for item in candidates if parts_of(item)[-1:] == parts[-1:]]
    for keep in range(len(parts), 0, -1):
        suffix = parts[-keep:]
        matches = [item for item in candidates if parts_of(item)[-keep:] == suffix]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            if keep == len(parts):
                raise SystemExit(f"Ambiguous: several files in {where} match {'/'.join(suffix)}")
            return None  # only a shorter suffix matches several files: the wanted one is not there
    return None


def find_source(source_root: Path, relative: str) -> Path | None:
    """Find `relative` under source_root (the folder may add an extra wrapper like models/)."""
    candidates = [path for path in source_root.rglob(Path(relative).name) if path.is_file()]
    return match_suffix(candidates, lambda path: path.parts, relative, str(source_root))


def place(source: Path, target: Path, mode: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or target.is_symlink():
        target.unlink()
    if mode == "move":
        shutil.move(str(source), str(target))
    elif mode == "symlink":
        target.symlink_to(source.resolve())
    else:
        shutil.copy2(source, target)


def force_ipv4() -> None:
    """Make requests/urllib3 resolve hosts to IPv4 only.

    Google's download hosts often resolve to IPv6 first; on networks without a
    working IPv6 route that fails with "[Errno 101] Network is unreachable".
    """
    import socket

    import urllib3.util.connection

    urllib3.util.connection.allowed_gai_family = lambda: socket.AF_INET


def download_from_drive(folder: str, staging: Path, wanted: list[str], ipv4_only: bool) -> list[str]:
    """Download only the `wanted` manifest paths from the Drive folder into staging.

    Returns the wanted paths that are not in the Drive folder.
    """
    try:
        import gdown
    except ImportError:
        raise SystemExit("gdown is not installed in this environment: pip install gdown")
    if ipv4_only:
        force_ipv4()
    staging.mkdir(parents=True, exist_ok=True)
    source = {"url": folder} if folder.startswith("http") else {"id": folder}
    retries = {"retries": 5} if "retries" in inspect.signature(gdown.download).parameters else {}
    try:
        print(f"[DRIVE] Listing {folder} ...")
        for attempt in range(1, 6):  # gdown does not retry the folder listing itself
            try:
                listing = gdown.download_folder(**source, output=str(staging) + os.sep, quiet=True,
                                                skip_download=True)
                break
            except Exception as exc:  # noqa: BLE001
                if attempt == 5:
                    raise
                print(f"[DRIVE] Listing failed ({type(exc).__name__}), retrying ({attempt}/4) ...")
                time.sleep(5 * attempt)
        if not listing:
            raise RuntimeError("the folder listing is empty")
        not_on_drive = []
        for relative in wanted:
            entry = match_suffix(listing, lambda item: Path(item.path).parts, relative, "the Drive folder")
            if entry is None:
                not_on_drive.append(relative)
                continue
            target = staging / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            print(f"[DRIVE] {relative}")
            if gdown.download(id=entry.id, output=str(target), quiet=False, resume=True, **retries) is None:
                raise RuntimeError(f"download of {relative} returned nothing")
    except Exception as exc:  # noqa: BLE001 - gdown raises several unrelated types
        raise SystemExit(
            f"\n[DRIVE] Download failed: {exc}\n\n"
            "Common causes:\n"
            "  - A network interruption: just re-run the same command, it resumes.\n"
            "  - The folder is not shared as 'Anyone with the link' (HTTP 401/403).\n"
            "  - Google's daily download quota for a large file was hit "
            "('Too many users have viewed or downloaded this file').\n"
            "Fallback: download the folder in a browser, unzip it, then run\n"
            "  python scripts/setup_models.py --from-dir <unzipped folder>\n"
            "Re-running this command resumes a partial download."
        )
    return not_on_drive


def link_indiclid_models(models_dir: Path) -> None:
    if not INDICLID_LINK.parent.is_dir():
        print(f"[LINK] Skipped: {INDICLID_LINK.parent} missing (run scripts/setup_third_party.sh first).")
        return
    target = os.path.relpath(models_dir / "indiclid", INDICLID_LINK.parent)
    if INDICLID_LINK.is_symlink() or not INDICLID_LINK.exists():
        if INDICLID_LINK.is_symlink():
            INDICLID_LINK.unlink()
        INDICLID_LINK.symlink_to(target)
        print(f"[LINK] {INDICLID_LINK.relative_to(REPO_DIR)} -> {target}")
    else:
        print(f"[LINK] Skipped: {INDICLID_LINK} exists and is not a symlink.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Set up svara-eval model weights.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--drive-folder", default=DEFAULT_DRIVE_FOLDER,
                        help="Google Drive folder URL or ID (default: team folder).")
    source.add_argument("--from-dir", type=Path, help="Use an already downloaded/local copy instead.")
    source.add_argument("--verify-only", action="store_true", help="Only check models/; change nothing.")
    parser.add_argument("--with-compare", action="store_true",
                        help="Also set up merged_model and merged_model_small (for compare_two_models.py, +13 GB).")
    parser.add_argument("--mode", choices=("copy", "move", "symlink"), default="copy",
                        help="How to place files from --from-dir (default: copy).")
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--skip-verify", action="store_true",
                        help="Check that files exist but skip SHA-256 (faster, less safe).")
    parser.add_argument("--allow-ipv6", action="store_true",
                        help="Let Drive downloads use IPv6 (default: IPv4 only, see force_ipv4).")
    parser.add_argument("--keep-download", action="store_true",
                        help="Keep the Drive staging folder after placing files.")
    args = parser.parse_args()

    manifest = read_manifest(MANIFEST)
    if args.with_compare:
        manifest.update(read_manifest(COMPARE_MANIFEST))
    models_dir = args.models_dir.resolve()
    verify = not args.skip_verify

    print(f"[CHECK] Checking {len(manifest)} files in {models_dir} ...")
    missing = [rel for rel, digest in manifest.items() if not is_valid(models_dir / rel, digest, verify)]
    for rel in manifest:
        print(f"  [{'MISSING' if rel in missing else 'OK'}] {rel}")

    if args.verify_only:
        print("All model files present and verified." if not missing else f"{len(missing)} file(s) missing or corrupt.")
        return 1 if missing else 0

    if missing:
        if args.from_dir:
            source_root, mode, staging = args.from_dir.expanduser().resolve(), args.mode, None
        else:
            staging = models_dir / ".download"
            not_on_drive = download_from_drive(args.drive_folder, staging, missing, ipv4_only=not args.allow_ipv6)
            source_root, mode = staging, "move"

        failed = []
        if not args.from_dir:
            failed += [f"{rel}: not in the Drive folder (yet)" for rel in not_on_drive]
            missing = [rel for rel in missing if rel not in not_on_drive]
        for rel in missing:
            source_path = find_source(source_root, rel)
            if source_path is None:
                failed.append(f"{rel}: not found under {source_root}")
                continue
            if verify and sha256(source_path) != manifest[rel]:
                failed.append(f"{rel}: checksum mismatch for {source_path} (incomplete or different file)")
                continue
            place(source_path, models_dir / rel, mode)
            print(f"  [PLACED:{mode}] {rel}")

        if staging is not None and not args.keep_download and not failed:
            shutil.rmtree(staging, ignore_errors=True)
        if failed:
            print("\n[ERROR] Some files could not be set up:\n  " + "\n  ".join(failed))
            return 1

    link_indiclid_models(models_dir)
    print("\nAll model files are in place" + (" and verified." if verify else " (checksums skipped)."))
    return 0


if __name__ == "__main__":
    sys.exit(main())
