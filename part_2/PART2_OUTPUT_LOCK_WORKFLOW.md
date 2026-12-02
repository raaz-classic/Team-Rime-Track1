# Part 2 organizer-input and output-lock workflow

Use this checklist when the organizers release the pooled Part 2 `inputs/` and selection seed. The exact organizer
archive schema is not specified in the PS, so first map only its `inputs/` files into the normalized catalog schema
below. Do not use `answers/` to generate speech.

## What Appendix A selects

Each Part 2 item is a target sentence paired with one pooled speaker. Appendix A selection names are
`part2_items_hi`, `part2_items_ta`, and `part2_items_en`; each selects the first 25 eligible items after sorting by
the SHA-256 selection key and excludes the team's own items. That is up to 25 items per language. This is separate
from the TTS candidate seeds in `config.yaml`.

## Normalize the organizer inputs

Create a CSV from the organizer's input files with these exact columns:

```csv
item_id,language,speaker_id,reference_wav,ref_lang,text
TEAM_X/item_001,hi,speaker_17,inputs/speakers/speaker_17.wav,ta,नमस्ते ...
```

- `item_id`: the organizer's pooled ID, exactly `team_id/local_item_id`.
- `language`: target language `hi`, `ta`, or `en`.
- `speaker_id`: organizer's stable speaker key.
- `reference_wav`: that speaker's enrollment audio from `inputs/` (not the target-sentence recording in `answers/`).
- `ref_lang`: enrollment language `hi`, `ta`, or `en`.
- `text`: the target sentence from the input metadata.

Do not infer missing fields. If the organizer does not provide the enrollment clips or target text in `inputs/`, ask
the team lead/organizers for the intended mapping before generation.

## Select, inspect, and generate

First do a dry run. It writes the deterministic selected item list and per-speaker command plan, but generates no
audio:

```bash
python scripts/run_part2_selected.py \
  --catalog inputs/part2_catalog.csv \
  --input-root inputs \
  --seed ORGANIZER_RELEASED_INTEGER \
  --team-id OFFICIAL_TEAM_ID \
  --out outputs_lock
```

Check that `outputs_lock/part2_work/selected_items.csv` has the intended IDs and no item from your team. It should
contain up to 25 rows for each of `hi`, `ta`, and `en`. Check `command_plan.json` to confirm each item is grouped
with its own enrollment speaker. The adapter runs one speaker group at a time and invokes the existing full pipeline
with both engines enabled, four candidates per engine, guards, and the fixed reranker.

After reviewing that plan, execute the frozen run on the A4000:

```bash
python scripts/run_part2_selected.py \
  --catalog inputs/part2_catalog.csv \
  --input-root inputs \
  --seed ORGANIZER_RELEASED_INTEGER \
  --team-id OFFICIAL_TEAM_ID \
  --out outputs_lock \
  --mode FULL --n 4 --execute
```

It writes `outputs_manifest.csv`, mapping each original `item_id` to exactly one selected final WAV. Use this mapping
when preparing the output package. Keep the selected item list, command plan, logs, config, and environment manifest
with the evaluation evidence.

## Baseline, output lock, and answers

Run the judge-approved scored baseline on the identical selected items, with the same enrollment inputs and frozen
seed/settings required for that baseline. The team reports that a Part 2 baseline was submitted at mid-term, but this repository does not yet link or invoke its
source/checkpoint. Add its exact model/checkpoint, revision/hash, inference command and required settings, then run it
on these same selected item/reference/text pairs. Do not substitute the internal Iteration-1 preprocessing ablation.

Package one final system WAV and one scored-baseline WAV for each selected item using the organizer's requested
filenames/layout. Create `outputs.zip`, calculate its SHA-256, and submit it with `outputs_hash.txt` at the output lock.
Record that hash and retain the exact archive. After the organizers release answers/ratings, score the already-locked
audio and add evaluation evidence to the End-Term package. **Do not replace or edit `outputs.zip` after the lock**;
the final End-Term submission must include the same archive whose hash was locked. Listener ratings are run by the
organizers; they are evaluation results, not audio to append to `outputs.zip`.

## Appendix A bootstrap after scores

For each official Part 2 measure, prepare paired rows for the same selected items:
`item_id,language,system_value,baseline_value`. Run the CLI separately for `speaker_similarity`, `intelligibility`,
`naturalness`, and `pronunciation`. It performs the exact 1,000 SHA-256 replicates, resamples each language
separately, averages the three languages equally, and uses sorted CI positions 24 and 974. Use organizer listener
item ratings for naturalness/pronunciation when provided; do not substitute model-predicted ratings.

Example:

```bash
python scripts/appendix_a_part2.py bootstrap \
  --scores evaluation/part2_speaker_similarity_paired.csv \
  --seed ORGANIZER_RELEASED_INTEGER \
  --measure speaker_similarity \
  --output evaluation/part2_speaker_similarity_bootstrap.json
```

The system uses `openai/whisper-large-v3` and `microsoft/wavlm-base-plus-sv` for the PS automatic Part 2 metrics.
IndicConformer and wav2vec2 are auxiliary evaluation paths in this codebase; they do not replace the PS's official
Whisper CER or WavLM-SV score.
