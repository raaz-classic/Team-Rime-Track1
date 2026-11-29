#!/usr/bin/env python3
"""Normalize one TTS text request using the indic_tn environment.

The parent Svara process communicates with this script through JSON lines on
stdin/stdout so the two Python environments remain isolated.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_config import INDIC_TN_REPO as REPOSITORY_ROOT  # noqa: E402
if REPOSITORY_ROOT not in sys.path:
    sys.path.insert(0, REPOSITORY_ROOT)

from indic_text_normalization import Normalizer


LANGUAGE_CODES = {
    "Hindi": "hi",
    "Bengali": "bn",
    "Marathi": "mr",
    "Telugu": "te",
    "Kannada": "kn",
    "Bhojpuri": "bho",
    "Magahi": "mag",
    "Chhattisgarhi": "hne",
    "Maithili": "mai",
    "Assamese": "as",
    "Bodo": "brx",
    "Dogri": "doi",
    "Gujarati": "gu",
    "Malayalam": "ml",
    "Punjabi": "pa",
    "Tamil": "ta",
    "English": "en",
    "Nepali": "ne",
    "Sanskrit": "sa",
}


def normalize_request(request: dict[str, str]) -> str:
    text = request.get("text", "")
    language = request.get("language", "")
    if not text:
        raise ValueError("Request field 'text' must not be empty")
    language_code = LANGUAGE_CODES.get(language, language)
    if language_code not in set(LANGUAGE_CODES.values()):
        raise ValueError(f"Unsupported normalization language: {language}")
    normalizer = Normalizer(input_case="cased", lang=language_code)
    return normalizer.normalize(text)


def main() -> int:
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            request = json.loads(line)
            normalized = normalize_request(request)
            print(json.dumps({"text": normalized}, ensure_ascii=False), flush=True)
        except Exception as exc:
            print(json.dumps({"error": str(exc)}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
