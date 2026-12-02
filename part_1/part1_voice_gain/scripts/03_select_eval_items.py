#!/usr/bin/env python3
"""Appendix A deterministic SHA-256 sampler for Part 1 Voice Gain."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from appendix_a import (
    canonical_pooled_id,
    sha256_uint,
    validate_local_id,
    validate_pooled_id,
)


LANGUAGE_ALIASES = {"mai": "maithili"}


def canonical_language(value: str) -> str:
    normalized = value.strip().casefold()
    return LANGUAGE_ALIASES.get(normalized, normalized)


def select_appendix_a(
    seed: int,
    selection_name: str,
    candidate_ids: list[str],
    m: int,
) -> list[str]:
    if seed < 0:
        raise ValueError("seed must be a non-negative integer.")
    if m < 1:
        raise ValueError("the selection size must be at least 1.")

    seen: set[str] = set()
    scored = []
    for item_id in candidate_ids:
        validate_pooled_id(item_id)
        if item_id in seen:
            raise ValueError(f"Duplicate candidate ID: {item_id!r}.")
        seen.add(item_id)
        payload = f"{seed}|{selection_name}|{item_id}"
        scored.append((sha256_uint(payload), item_id.encode("utf-8"), item_id))
    scored.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in scored[:m]]


def read_rows(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, list) or not all(isinstance(row, dict) for row in data):
            raise ValueError(f"{path} must contain a JSON array of candidate objects.")
        return data
    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames:
                raise ValueError(f"{path} has no CSV header.")
            return list(reader)
    raise ValueError(f"Unsupported candidate file {path}; use CSV or JSON.")


def candidate_id(
    row: dict[str, Any],
    id_columns: tuple[str, ...],
    path: Path,
    row_number: int,
) -> tuple[str, str]:
    id_column = next((name for name in id_columns if name in row), None)
    if id_column is None:
        columns = " or ".join(repr(name) for name in id_columns)
        raise ValueError(f"{path} row {row_number} must include {columns}.")

    raw_id = row[id_column]
    if raw_id is None or not str(raw_id):
        raise ValueError(f"{path} row {row_number} has an empty {id_column}.")
    local_id = str(raw_id)
    raw_team_id = row.get("team_id")
    team_id = str(raw_team_id) if raw_team_id not in (None, "") else None
    pooled_id = canonical_pooled_id(local_id, team_id)
    return pooled_id, id_column


def load_candidates(
    path: Path,
    *,
    value_column: str,
    id_columns: tuple[str, ...],
    language: str | None = None,
) -> dict[str, dict[str, str]]:
    """Load pooled CSV/JSON candidates and normalize their IDs to team_id/item_id."""
    items: dict[str, dict[str, str]] = {}
    seen_ids: set[str] = set()
    requested_language = canonical_language(language) if language else None

    for row_number, raw_row in enumerate(read_rows(path), start=2):
        row = {str(key): value for key, value in raw_row.items()}
        pooled_id, id_column = candidate_id(row, id_columns, path, row_number)

        if value_column not in row or row[value_column] in (None, ""):
            raise ValueError(
                f"{path} row {row_number} must include a non-empty {value_column!r}."
            )
        if pooled_id in seen_ids:
            raise ValueError(f"{path} contains duplicate pooled ID {pooled_id!r}.")
        seen_ids.add(pooled_id)

        if requested_language and "language" in row:
            row_language = row["language"]
            if row_language in (None, ""):
                raise ValueError(f"{path} row {row_number} has an empty language.")
            if canonical_language(str(row_language)) != requested_language:
                continue

        row["item_id"] = pooled_id
        row["local_item_id"] = str(row[id_column])
        row["team_id"] = pooled_id.split("/", 1)[0]
        row[value_column] = str(row[value_column])
        items[pooled_id] = row

    if not items:
        language_message = f" for language {language!r}" if language else ""
        raise ValueError(f"No valid candidates found in {path}{language_message}.")
    return items


def load_speaker_candidates(path: Path) -> dict[str, dict[str, str]]:
    """Load a pooled speaker CSV/JSON with speaker IDs and accessible audio paths."""
    items = load_candidates(
        path,
        value_column="audio_path",
        id_columns=("speaker_id", "item_id"),
    )
    for item_id, row in items.items():
        audio_path = Path(row["audio_path"])
        if not audio_path.is_absolute():
            audio_path = path.resolve().parent / audio_path
        row["audio_path"] = str(audio_path.resolve())
    return items


def is_own_team(item_id: str, row: dict[str, str], own_team_id: str) -> bool:
    return row["team_id"] == own_team_id or item_id.startswith(f"{own_team_id}/")


def main() -> int:
    part1_vg_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Appendix A deterministic item selection.")
    parser.add_argument("--seed", type=int, required=True, help="Official non-negative Appendix A seed.")
    parser.add_argument("--team-id", default="3962", help="Own team ID to exclude; default: 3962.")
    parser.add_argument("--language", default="Maithili", help="Part 1 language to select; default: Maithili.")
    parser.add_argument("--sentences-pool", type=Path, required=True, help="Pooled sentence CSV/JSON.")
    parser.add_argument("--speakers-pool", type=Path, required=True, help="Pooled speaker CSV/JSON.")
    parser.add_argument("--num-sentences", type=int, default=30, help="Number of sentences; default: 30.")
    parser.add_argument("--output-dir", type=Path, default=part1_vg_root / "selection")
    args = parser.parse_args()

    try:
        validate_local_id(args.team_id, "team_id")
        sentence_items = load_candidates(
            args.sentences_pool,
            value_column="text",
            id_columns=("item_id", "sentence_id"),
            language=args.language,
        )
        eligible_sentences = [
            item_id for item_id, row in sentence_items.items()
            if not is_own_team(item_id, row, args.team_id)
        ]
        if not eligible_sentences:
            raise ValueError("No eligible sentence candidates remain after language/team filtering.")
        selected_sentence_ids = select_appendix_a(
            args.seed, "part1_sentences", eligible_sentences, args.num_sentences
        )

        speaker_items = load_speaker_candidates(args.speakers_pool)
        eligible_speakers = [
            item_id for item_id, row in speaker_items.items()
            if not is_own_team(item_id, row, args.team_id)
        ]
        if not eligible_speakers:
            raise ValueError("No eligible speakers remain after excluding your team.")
        for item_id in eligible_speakers:
            audio_path = Path(speaker_items[item_id]["audio_path"])
            if not audio_path.is_file():
                raise ValueError(
                    f"Speaker {item_id!r} audio file does not exist: {audio_path}"
                )
        selected_speaker_id = select_appendix_a(
            args.seed, "part1_speaker", eligible_speakers, 1
        )[0]
        speaker_audio_path = speaker_items[selected_speaker_id]["audio_path"]

        args.output_dir.mkdir(parents=True, exist_ok=True)
        sentences_txt_path = args.output_dir / "selected_sentences.txt"
        selected_sentences_data = []
        with sentences_txt_path.open("w", encoding="utf-8", newline="\n") as txt_file:
            for item_id in selected_sentence_ids:
                text = sentence_items[item_id]["text"]
                txt_file.write(text.replace("\r", " ").replace("\n", " ").strip() + "\n")
                selected_sentences_data.append({"item_id": item_id, "text": text})

        manifest = {
            "seed": args.seed,
            "team_id": args.team_id,
            "language": args.language,
            "selected_speaker": {
                "item_id": selected_speaker_id,
                "audio_path": speaker_audio_path,
            },
            "selected_sentences": selected_sentences_data,
        }
        manifest_path = args.output_dir / "selected_items.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        verification_csv = args.output_dir / "selection_verification.csv"
        with verification_csv.open("w", encoding="utf-8", newline="") as csv_file:
            writer = csv.DictWriter(
                csv_file,
                fieldnames=["selection", "rank", "item_id", "sha256_hex", "value"],
            )
            writer.writeheader()
            for rank, item_id in enumerate(selected_sentence_ids, start=1):
                digest = f"{sha256_uint(f'{args.seed}|part1_sentences|{item_id}'):064x}"
                writer.writerow({
                    "selection": "part1_sentences",
                    "rank": rank,
                    "item_id": item_id,
                    "sha256_hex": digest,
                    "value": sentence_items[item_id]["text"],
                })
            speaker_digest = f"{sha256_uint(f'{args.seed}|part1_speaker|{selected_speaker_id}'):064x}"
            writer.writerow({
                "selection": "part1_speaker",
                "rank": 1,
                "item_id": selected_speaker_id,
                "sha256_hex": speaker_digest,
                "value": speaker_audio_path,
            })

    except ValueError as exc:
        parser.error(str(exc))

    print(f"Selected {len(selected_sentence_ids)} sentences and 1 speaker ({selected_speaker_id}).")
    print(f"Manifest: {manifest_path}")
    print(f"Text file: {sentences_txt_path}")
    print(f"Verification CSV: {verification_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
