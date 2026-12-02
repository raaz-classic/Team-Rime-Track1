#!/usr/bin/env python3
"""Appendix A deterministic UTF-8 SHA-256 sampler for Part 1 Voice Gain.

Selects 30 held-out sentences (selection='part1_sentences') and 1 pooled
enrollment speaker (selection='part1_speaker'), excluding items from own team_id.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


def select_appendix_a(
    seed: int,
    selection_name: str,
    candidate_ids: list[str],
    m: int,
) -> list[str]:
    scored = []
    for item_id in candidate_ids:
        payload = f"{seed}|{selection_name}|{item_id}".encode("utf-8")
        digest_int = int(hashlib.sha256(payload).hexdigest(), 16)
        scored.append((digest_int, item_id.encode("utf-8"), item_id))
    scored.sort(key=lambda x: (x[0], x[1]))
    return [item[2] for item in scored[:m]]


def load_candidates(path: Path, text_col: str = "text") -> dict[str, dict[str, str]]:
    """Load pooled candidates from CSV, JSON, or plain-text (for local testing).

    CSV pools may identify rows with either `item_id` or `sentence_id`.
    """
    suffix = path.suffix.lower()
    items: dict[str, dict[str, str]] = {}
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        for row in data:
            item_id = str(row["item_id"])
            items[item_id] = {k: str(v) for k, v in row.items()}
    elif suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            id_col = next(
                (
                    column
                    for column in ("item_id", "sentence_id")
                    if column in (reader.fieldnames or [])
                ),
                None,
            )
            if id_col is None:
                raise ValueError(
                    f"{path} must have an 'item_id' or 'sentence_id' column."
                )
            if text_col not in (reader.fieldnames or []):
                raise ValueError(f"{path} must have a '{text_col}' column.")
            for row in reader:
                item_id = str(row[id_col])
                items[item_id] = {
                    **{k: str(v) for k, v in row.items()},
                    "item_id": item_id,
                }
    else:
        # Plain text fallback (e.g. maithili.txt for dry-run testing)
        with path.open("r", encoding="utf-8-sig") as handle:
            idx = 0
            for line in handle:
                s = line.strip()
                if not s:
                    continue
                if s.startswith('"') and s.endswith('"'):
                    s = next(csv.reader([s]))[0].strip()
                idx += 1
                item_id = f"pooled/{idx:04d}"
                items[item_id] = {"item_id": item_id, "team_id": "pooled", text_col: s}
    return items


def load_speaker_candidates(path: Path) -> dict[str, dict[str, str]]:
    """Load pooled speaker candidates from CSV/JSON or a directory of WAVs."""
    if path.is_dir():
        items: dict[str, dict[str, str]] = {}
        for wav in sorted(path.glob("*.wav")):
            item_id = f"pooled/{wav.stem}"
            items[item_id] = {
                "item_id": item_id,
                "team_id": "pooled",
                "audio_path": str(wav.resolve()),
            }
        return items
    return load_candidates(path, text_col="audio_path")


def is_own_team(item_id: str, row: dict[str, str], own_team_id: str) -> bool:
    team_field = row.get("team_id", "")
    return team_field == own_team_id or item_id.startswith(f"{own_team_id}/")


def main() -> int:
    part1_vg_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Appendix A deterministic item selection.")
    parser.add_argument("--seed", type=int, required=True, help="Official Appendix A seed.")
    parser.add_argument("--team-id", default="3962", help="Own team ID to exclude; default: 3962.")
    parser.add_argument("--sentences-pool", type=Path, required=True, help="Pooled sentences CSV/JSON or text file.")
    parser.add_argument("--speakers-pool", type=Path, required=True, help="Pooled speakers CSV/JSON or directory of WAVs.")
    parser.add_argument("--num-sentences", type=int, default=30, help="Number of sentences to select; default: 30.")
    parser.add_argument("--output-dir", type=Path, default=part1_vg_root / "selection")
    args = parser.parse_args()

    sentence_items = load_candidates(args.sentences_pool, text_col="text")
    eligible_sentences = [
        item_id for item_id, row in sentence_items.items()
        if not is_own_team(item_id, row, args.team_id)
    ]
    selected_sentence_ids = select_appendix_a(
        args.seed, "part1_sentences", eligible_sentences, args.num_sentences
    )

    speaker_items = load_speaker_candidates(args.speakers_pool)
    eligible_speakers = [
        item_id for item_id, row in speaker_items.items()
        if not is_own_team(item_id, row, args.team_id)
    ]
    selected_speaker_ids = select_appendix_a(
        args.seed, "part1_speaker", eligible_speakers, 1
    )
    if not selected_speaker_ids:
        raise SystemExit("No eligible speaker candidates found after excluding own team.")
    selected_speaker_id = selected_speaker_ids[0]
    speaker_audio_path = speaker_items[selected_speaker_id]["audio_path"]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    sentences_txt_path = args.output_dir / "selected_sentences.txt"
    selected_sentences_data = []
    with sentences_txt_path.open("w", encoding="utf-8") as txt_file:
        for item_id in selected_sentence_ids:
            text = sentence_items[item_id]["text"]
            txt_file.write(text.replace("\n", " ").strip() + "\n")
            selected_sentences_data.append({"item_id": item_id, "text": text})

    manifest = {
        "seed": args.seed,
        "team_id": args.team_id,
        "selected_speaker": {
            "item_id": selected_speaker_id,
            "audio_path": speaker_audio_path,
        },
        "selected_sentences": selected_sentences_data,
    }
    manifest_path = args.output_dir / "selected_items.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    verification_csv = args.output_dir / "selection_verification.csv"
    with verification_csv.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=["selection", "rank", "item_id", "sha256_hex", "value"])
        writer.writeheader()
        for rank, item_id in enumerate(selected_sentence_ids, start=1):
            digest = hashlib.sha256(f"{args.seed}|part1_sentences|{item_id}".encode("utf-8")).hexdigest()
            writer.writerow({
                "selection": "part1_sentences",
                "rank": rank,
                "item_id": item_id,
                "sha256_hex": digest,
                "value": sentence_items[item_id]["text"],
            })
        spk_digest = hashlib.sha256(f"{args.seed}|part1_speaker|{selected_speaker_id}".encode("utf-8")).hexdigest()
        writer.writerow({
            "selection": "part1_speaker",
            "rank": 1,
            "item_id": selected_speaker_id,
            "sha256_hex": spk_digest,
            "value": speaker_audio_path,
        })

    print(f"Selected {len(selected_sentence_ids)} sentences and 1 speaker ({selected_speaker_id}).")
    print(f"Manifest: {manifest_path}")
    print(f"Text file: {sentences_txt_path}")
    print(f"Verification CSV: {verification_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
