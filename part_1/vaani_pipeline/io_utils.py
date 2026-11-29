"""Small file helpers."""

from __future__ import annotations

import hashlib
import os


def atomic_to_csv(df, path, **to_csv_kwargs):
    """Write a DataFrame to ``path`` through a temporary file and ``os.replace``."""
    temp_path = path + ".tmp"
    df.to_csv(temp_path, **to_csv_kwargs)
    os.replace(temp_path, path)


def file_sha256(path):
    """SHA-256 of a file, as written to freeze.txt."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()
