#!/usr/bin/env python3
"""Create a SHA-256 inventory for checkpoint files in one or more directories."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

WEIGHT_SUFFIXES = {".safetensors", ".pt", ".pth", ".bin", ".ckpt", ".onnx"}


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk_size):
            h.update(block)
    return h.hexdigest()


def inventory(roots: list[Path], *, allow_missing: bool = False) -> list[dict]:
    files: dict[Path, set[str]] = {}
    missing = []
    for root in roots:
        if not root.exists():
            if not allow_missing:
                raise FileNotFoundError(root)
            missing.append({"path": str(root), "status": "MISSING_ROOT"})
            continue
        if root.is_file():
            resolved = root.resolve()
            files.setdefault(resolved, set()).add(str(root))
        else:
            for p in root.rglob("*"):
                if p.is_file() and p.suffix.lower() in WEIGHT_SUFFIXES:
                    resolved = p.resolve()
                    files.setdefault(resolved, set()).add(str(p))
    rows = list(missing)
    for path, aliases in sorted(files.items(), key=lambda item: str(item[0])):
        if path.suffix.lower() not in WEIGHT_SUFFIXES:
            continue
        rows.append({"path": str(path), "snapshot_paths": sorted(aliases), "file_name": path.name,
                     "size_bytes": path.stat().st_size,
                     "sha256": sha256_file(path)})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("roots", nargs="+", type=Path, help="checkpoint files or model snapshot directories")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--allow-missing", action="store_true", help="record absent optional snapshots instead of failing")
    args = ap.parse_args()
    result = {"algorithm": "sha256", "files": inventory(args.roots, allow_missing=args.allow_missing)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    hashed = sum(row.get("sha256") is not None for row in result["files"])
    print(f"Hashed {hashed} checkpoint files; {len(result['files']) - hashed} missing/optional entries -> {args.output}")


if __name__ == "__main__":
    main()
