# Part 2 organizer-input and output-lock workflow

Use this checklist when the organizers release the pooled Part 2 `inputs/` and selection seed. The exact organizer
archive schema is not specified in the PS, so first map only its `inputs/` files into the normalized catalog schema
below. Do not use `answers/` to generate speech.

## What Appendix A selects

Each Part 2 item is a target sentence paired with one pooled speaker. Appendix A selection names are
`part2_items_hi`, `part2_items_ta`, and `part2_items_en`; each selects the first 25 eligible items after sorting by
the SHA-256 selection key and excludes the team's own items. This run requires exactly 25 items per language. This is separate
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
contain exactly 25 rows for each of `hi`, `ta`, and `en`. Check `command_plan.json` to confirm each item is grouped
with its own enrollment speaker. The adapter runs one speaker group at a time and invokes the existing full pipeline
with both engines enabled, four candidates per engine, guards, and the fixed reranker. It skips the unrelated
Iteration-1 ablation so that run is not confused with the submitted mid-term baseline.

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

It then runs the separately configured mid-term baseline: the same pinned 4k fine-tuned Svara checkpoint, one take
per item, lightly trimmed/resampled `baseline_24k.wav` and its matching reference transcript, raw target text, and no
IndicF5, ensemble, text normalizer, or reranking. Long-text splitting and EOS retries are retained as completeness
fixes; all baseline parameters are in `config.yaml`. This is an operational reconstruction from the team's mid-term
description; compare it with the actual mid-term setup record before submission.

The adapter writes `outputs_manifest.csv`, mapping each original `item_id` to its ensemble WAV and mid-term baseline
WAV. It validates completion/status per speaker and resumes from per-output checkpoints. Finally it runs
`scripts/score_part2_pair.py` with the organizer selection seed. That script writes per-item WavLM-SV and official
Whisper-large-v3 CER values, paired CSVs, equal-language summaries, and Appendix A paired 1,000-replicate intervals
for similarity and intelligibility. Score-cache keys include audio hashes, text, and evaluator revisions so an
interrupted scoring run can resume without using stale values. Keep the selected list, command plan, output manifest,
score CSV/JSON, logs, config, and environment manifest with the evaluation evidence.

## Baseline, output lock, and answers

The mid-term baseline described by the team is implemented as above. Verify its seed, preprocessing, prompt, and
decoder settings against the actual mid-term run record; its historical source/command were not present locally.
Do not substitute the internal Iteration-1 preprocessing ablation.

After paired scores pass, the adapter creates immutable `outputs.zip` and `outputs_hash.txt`. The archive contains
150 WAVs: `system/<pooled-item-id>.wav` and `midterm_svara4k/<pooled-item-id>.wav` for each of the 75 items. It
verifies ZIP integrity and refuses to overwrite an existing lock. Use the organizers' exact filename/layout if the
released submission template specifies a different one. Submit the archive and hash at the output lock and retain
those exact bytes. After answers/ratings are released, add evaluation evidence to the End-Term package. **Do not
replace or edit `outputs.zip` after the lock**; the final End-Term submission must include the same archive whose hash
was locked. Listener ratings are run by the organizers; they are evaluation results, not audio to append to the ZIP.

## Appendix A bootstrap after scores

The automatic paired CSVs for speaker similarity and intelligibility are generated by `score_part2_pair.py`. For
organizer listener measures, prepare paired rows for the same selected items:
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
