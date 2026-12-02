# Rime PS Track 1 Part 2 — Language-Routed Voice Cloning Ensemble

Implements the architecture in `CFB5_2-3.pdf`: reference and text branches, candidate TTS engines, guards, a leak-free
reranker, and held-out evaluation over 3 speakers × 4 languages (hi, en, ta, mai). Svara supports the current target
set. IndicF5 supplies supported Indic targets such as Hindi and Tamil. English uses Svara plus English F5-TTS because
IndicF5 is not an English synthesizer. Maithili currently has Svara only.

The reproducibility record and per-file model checkpoint hashes are in `freeze.txt`; pinned model IDs, Hub links,
source-code links and available license notes are in `models.yaml`. This README distinguishes the development smoke
run from the official Appendix A item run. The official catalog, team ID and selection seed must come from the
organizer release; none is fabricated or checked into this repository.

> **Before treating the freeze as final:** the End-Term guideline requires hashes of both complete Part 1 manifests.
> Those two CSVs are absent from this checkout and the Part 1 freeze records them as `NOT_PRESENT`; retrieve the exact
> submitted files, include them unchanged in the final `code.zip`, and add their SHA-256 values to `freeze.txt`. Also obtain organizer clarification on the guideline's
> “Do not edit outputs or pick between several generations” clause: the fixed Part 2 architecture generates candidates
> from parallel engines and reranks them. This implementation keeps that architecture, but compliance is unconfirmed.

## System at a glance

```mermaid
flowchart LR
  A[Enrollment audio, <=30 s] --> B[Preprocess, enhance, transcript, SNAC]
  C[Target sentence + language] --> D[Normalize and route]
  B --> E[Svara fine-tune]
  B --> F[IndicF5: hi and ta]
  B --> K[English F5-TTS: en]
  D --> E
  D --> F
  E --> G[Candidate guards]
  F --> G
  K --> G
  G --> H[Fixed acoustic reranker]
  H --> I[One selected final WAV per input]
  I --> J[Held-out evaluation]
```

The candidate pair is chosen by language: Svara + IndicF5 for Hindi/Tamil, Svara + English F5-TTS for English, and
Svara alone for Maithili. Candidate counts and seeds are in `config.yaml`; the reranker selects one final. WavLM-SV
and IndicConformer remain held out in `evaluate.py`. English F5-TTS is licensed CC BY-NC 4.0; check the terms before
non-academic or commercial use.

## Development run (local test references)

```bash
python run_all.py --refs ../spk1_hi.wav ../spk2_en.wav ../spk3_ta.wav --mode auto
```

This command reproduces the built-in development benchmark, not the organizer's selected-item output lock. The run executes these stages:

1. `probe`: environment check, then picks `FULL`, `LITE` or `OFFLINE` and writes `outputs/reports/env.json`.
2. `text`: test sentences and normalized text.
3. `preprocess`: reference audio to anchors.
4. `svara_ft`, `svara_base`: Svara engines.
5. `indicf5`: IndicF5 engine.
6. `english_f5`: English F5-TTS candidates.
7. `rerank`: guards and reranking, producing the finals.
8. `evaluate`: held-out evaluation, plots and ablation.
9. `report`: writes `AUTO_RESULTS.md`.

Options:

* `--stages ...` runs only some stages.
* `--n K` overrides the number of candidates.
* `--subset hi_00 en_04 ...` overrides the sentence ids.
* Finished candidates are checkpointed (`outputs/candidates/**.json`), so a re-run skips them.

| mode | when | candidates | scope |
|---|---|---|---|
| FULL | CUDA ≥ 12 GB and HF logged in | N=4 | all 36 sentences × 3 speakers |
| LITE | otherwise, with internet | N=2 | 3 mandatory sentences + 2 per language (11 ids); Svara subset is configured in `config.yaml` |
| OFFLINE | no internet | 0 | text and DSP only |

### FULL run on an NVIDIA GPU (e.g. RTX A4000, 16 GB)

```bash
huggingface-cli login                       # yourself; the token is never stored in this repo
bash scripts/gpu_full_run.sh                # FULL: N=4 per supported engine, all 36 built-in sentences, BF16 Svara
```

Results go to `outputs_full/`. The historical A4000 development run is not an official output lock. A post-run cache
hash inventory is recorded, but it is not proof of which exact bytes that historical generation process loaded. The
official adapter captures the clean source commit and verifies local checkpoint hashes before generation.

### English-specific measures (2026-11-29)

* Svara generates sentences expected to last more than 8 s clause by clause and joins them
  (`engines.svara.split_above_s`). This avoids the 1400-token cap, which truncated long English sentences.
* English digit runs are read in groups (`text.digit_group_langs`).
* IndicF5 does not synthesize English. English candidates come from Svara and English F5-TTS; repeated-word loops receive an ASR-side rerank penalty.

### Clone a new voice / your own sentences

```bash
# enrollment clips (<= 30 s, one language each) + their languages, your sentences, a separate output folder
python run_all.py --refs asha.wav ravi.wav --ref-lang hi ta \
                  --sentences-file inputs/sentences.csv --text-lang mai --out outputs_newvoice --mode auto
# or a few sentences inline
python run_all.py --refs asha_hi.wav --text "आज मौसम बहुत अच्छा है" --text-lang hi --out outputs_demo --mode auto
```

* `--sentences-file`: CSV with columns `sentence_id,text[,language]` (the PS `inputs/sentences.csv` format).
* The reference language comes from `--ref-lang`, or else from a `_hi`/`_en`/`_ta` filename suffix. Otherwise the run
  stops and asks for it (no silent Hindi default).
* Every sentence goes through the Branch-2 normaliser; candidate engines are selected by language support and the reranker picks the final.
* Target languages: hi, en, ta, mai (the normaliser's languages).

### PS Part 2 score card

`outputs*/reports/part2_scorecard.json` gives the problem statement's automatic Part 2 measures, computed with the
fixed tools:

* WavLM-SV similarity, enrollment clip vs output.
* Whisper-large-v3 CER with the PS text normalisation.

Both are given per target language and as the hi/ta/en equal-weight mean, for the ensemble (`final`) and for the
primary engine alone (`single_engine`). Maithili is listed separately; it is scored through Part 1's listener test.

The output writer emits one final WAV per input under `outputs_full/final/`. Intermediate candidates remain separate
for auditability and are not the submitted final-output set.

### Official End-Term Part 2 run

Use only after organizers release the pooled inputs and selection seed. Build `inputs/part2_catalog.csv` from
`inputs/` with columns `item_id,language,speaker_id,reference_wav,ref_lang,text`. Keep IDs in the organizer's
`team_id/local_item_id` form. References must be the mapped enrollment clips under `inputs/`, never target recordings
or `answers/`.

First create and inspect the deterministic dry-run plan:

```bash
python scripts/run_part2_selected.py --catalog inputs/part2_catalog.csv --input-root inputs --seed "$ORGANIZER_SEED" --team-id "$TEAM_ID" --out outputs_lock
```

Confirm `selected_items.csv` contains 25 eligible items per language and inspect the enrollment mapping in
`command_plan.json`. Then generate the system and scored mid-term baseline, evaluate paired scores, run the Appendix A
bootstrap and create the immutable output archive/hash with this **single command**:

```bash
python scripts/run_part2_selected.py --catalog inputs/part2_catalog.csv --input-root inputs --seed "$ORGANIZER_SEED" --team-id "$TEAM_ID" --out outputs_lock --mode FULL --n 4 --execute
```

Beforehand, set `ORGANIZER_SEED` to the organizer's released canonical nonnegative decimal seed and `TEAM_ID` to the
registered team code. This yields 75 selected items (25 each hi/ta/en), one system and one scored baseline WAV per
item, WavLM-SV/Whisper-CER paired scores, 1,000-replicate paired intervals, `outputs_lock/outputs.zip` and
`outputs_lock/outputs_hash.txt`. Keep the archive byte-for-byte unchanged after output lock. When organizer
answers/ratings are released, attach the evaluation evidence; never regenerate or replace locked audio.

The ensemble command uses four candidates per enabled engine (seeds `[11,23,37,53]`; diffusion `NFE=32`) followed by
the fixed reranker. The baseline uses the pinned Svara 4k fine-tune, one output per item, the lightly processed
baseline reference, raw text, seed `11`, temperature `0.7`, top-p `0.95`, and configured EOS retries/long-text split.
These baseline settings reconstruct the team's mid-term description; compare them with the actual submitted run
record before claiming bit-for-bit equivalence.

**Guideline interpretation risk:** the uploaded End-Term guideline says “Do not edit outputs or pick between several
generations.” This fixed architecture generates candidates from parallel engines and the reranker selects one. The
output archive contains one final WAV per selected item, but that does not resolve whether candidate selection is
allowed. Obtain organizer clarification before claiming compliance; the code architecture is documented as requested.

## Install (Python 3.11)

Use the platform-specific Torch pin. The recorded A4000 used the CUDA 12.6 wheels; other CUDA drivers must use a
compatible PyTorch build and must be recorded as a different environment. Do not mix these lock files.

### NVIDIA RTX A4000 / CUDA 12.6

```bash
python3.11 -m venv .venv && source .venv/bin/activate
python -m ensurepip --upgrade
python -m pip install --upgrade pip
python -m pip install -r requirements-a4000-cu126.txt
DS_BUILD_OPS=0 python -m pip install --no-deps deepspeed==0.20.0 resemble-enhance==0.0.1
python scripts/patch_resemble_enhance.py        # NumPy-2 fix for resemble-enhance (idempotent)
python -m pip install --no-deps "git+https://github.com/ai4bharat/IndicF5.git@13f7c4d627cc10111aea8fe9c0039462cacacdc7" cached_path==1.8.10
python -m pip install --no-deps "git+https://github.com/SWivid/F5-TTS.git@e37d1844d5f9d0aa3e8f83bdea4ca84728afe3ac"
hf auth login                                   # run interactively; credentials are not stored in this repo
python scripts/env_manifest.py --output outputs/reports/environment_manifest.json
python -m pytest -q tests
bash scripts/gpu_full_run.sh
```

### macOS development environment

```bash
python3.11 -m venv .venv && source .venv/bin/activate
python -m ensurepip --upgrade
python -m pip install -r requirements-macos.txt
DS_BUILD_OPS=0 python -m pip install --no-deps deepspeed==0.20.0 resemble-enhance==0.0.1
python scripts/patch_resemble_enhance.py
python -m pip install --no-deps "git+https://github.com/ai4bharat/IndicF5.git@13f7c4d627cc10111aea8fe9c0039462cacacdc7" cached_path==1.8.10
python -m pip install --no-deps "git+https://github.com/SWivid/F5-TTS.git@e37d1844d5f9d0aa3e8f83bdea4ca84728afe3ac"
hf auth login
python -m pytest -q tests
```

* **Gated models.** `ai4bharat/IndicF5` and `ai4bharat/indic-conformer-600m-multilingual` are gated. Accept their terms on
  the Hub with the same account you logged in with. Until you do, the IndicF5 stage and the IndicConformer evaluation are
  reported as `NOT EXECUTED`.
* **Base Svara.** On an 8 GB Mac the base Svara model was converted to FP16 with `scripts/convert_fp16.py` (stored in
  `~/.cache/rime/models/svara-tts-v1-fp16`). Without that copy, `kenpath/svara-tts-v1` is pulled from the Hub.
* **iCloud.** Do not put the venv, model caches or `outputs/` under an iCloud-synced folder (e.g. `~/Desktop`). macOS
  evicts files to "dataless" within minutes, and reads then hang or fail (see `RUN_LOG.md`). In the local run,
  `outputs/` and `logs/` are symlinks to `~/rime_work/`.

### Model and source links

`models.yaml` lists each model's pinned revision, source URL, role, license note and hash status. Core links: [Svara
4k fine-tune](https://huggingface.co/InterIIT-RIME/svara_4ksamples_finetuned), [SNAC 24 kHz](https://huggingface.co/hubertsiuzdak/snac_24khz),
[IndicF5](https://huggingface.co/ai4bharat/IndicF5), [IndicF5 Vocos](https://huggingface.co/charactr/vocos-mel-24khz),
[English F5-TTS](https://huggingface.co/SWivid/F5-TTS), [ECAPA](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb),
[Whisper large-v3](https://huggingface.co/openai/whisper-large-v3), and [WavLM-SV](https://huggingface.co/microsoft/wavlm-base-plus-sv).
The preprocessing models are [Silero VAD](https://github.com/snakers4/silero-vad) and
[NISQA](https://github.com/gabrielmittag/NISQA) (loaded by pinned TorchMetrics).
Auxiliary Resemble-Enhance, Whisper-medium, IndicConformer, and wav2vec2 weights/source links are also in
`models.yaml` and `freeze.txt`. Install upstream IndicF5 and F5-TTS code at the exact Git commits shown there; model
licenses are separate from source-code licenses. Accept gated-model terms using the same HF account as the runner,
log in interactively (`hf auth login`), never put tokens in files, and do not redistribute private/gated weights.

### Checkpoint hashes and run manifest

After downloading the models at their pinned revisions, hash every actual weight file (including every shard):

```bash
python scripts/hash_checkpoints.py "$HF_HOME/hub/models--InterIIT-RIME--svara_4ksamples_finetuned/snapshots/1291e61afe3e61e9c084aab20f4f65e391210c23" \
  "$HF_HOME/hub/models--ai4bharat--IndicF5/snapshots/fb652a96e508091045890dae5bb99fe511facbcf" \
  --output outputs/reports/checkpoint_hashes.json
```

The exact snapshot paths vary by Hugging Face cache location. Hash `models.yaml` entries actually used by the run,
plus any local converted checkpoint directory. Do not substitute an LFS pointer or partial download. The inventory
script hashes the bytes present; it does not establish upstream provenance by itself.

## Layout

| file | role |
|---|---|
| `config.yaml` | every threshold and model id |
| `env_probe.py` | hardware / auth probe; picks the mode |
| `sentences.py` | 36 test sentences (9 per language, incl. the 3 mandatory anchors) |
| `text_pipeline.py` | Branch 2: Unicode LID, deterministic normalizer (numbers, currency, dates, times, OTP/PIN), Tamil transliteration, entity check, router |
| `preprocess_pipeline.py` | Branch 1: curated anchor pipeline plus a separate light-trim/resample enrollment export for the mid-term Svara baseline |
| `engines.py` | Svara (Orpheus-style SNAC LM) and IndicF5 wrappers; one model is resident at a time |
| `guards.py` | duration, clipping, silence, NaN, SNAC range, token-loop and envelope-ACF loop guards |
| `rerank.py` | 0.40 ECAPA + 0.30 ASR + 0.20 NISQA + 0.10 prosody (no held-out model imported) |
| `evaluate.py` | held-out WavLM-SV (vs anchor, vs raw, negative control), IndicConformer / wav2vec2 CER/WER, entity accuracy, LPC/pYIN plots, ablation, 3×4 heatmap |
| `report.py` | builds `outputs/reports/AUTO_RESULTS.md` from the produced CSV/JSON files |
| `tests/` | DSP, text, guards/rerank, leakage (held-out models never upstream) and secret scan |
| `RUN_LOG.md` | every failed command and its fix |
| `models.yaml` | model roles, immutable revisions and explicit license/hash status |
| `freeze.txt` | Part 2 model/configuration record and checkpoint file hashes; release-dependent fields are explicit |
| `data_provenance.csv` | provenance template requiring completion from the team's source records |
| `scripts/hash_checkpoints.py` | SHA-256 inventory of checkpoint shards under supplied paths |
| `scripts/env_manifest.py` | non-secret environment capture |
| `reproducibility.py` | Appendix A SHA-256 selection/bootstrap implementation |
| `scripts/run_part2_selected.py` | Select 25/language, run ensemble plus the separate mid-term Svara baseline, score each pair |
| `scripts/score_part2_pair.py` | Per-item WavLM-SV and official Whisper CER; paired Appendix A intervals |
| `scripts/verify_frozen_checkpoints.py` | Local-cache-only SHA-256 verification against the freeze; refuses model downloads |
| `scripts/package_part2_outputs.py` | Validates both systems' 75-item outputs and creates immutable ZIP + SHA-256 lock |

Outputs go to:

* `outputs/anchors/<spk>/`
* `outputs/candidates/<spk>/<lang>/`
* `outputs/final/<spk>/<sid>.wav`
* `outputs/plots/`
* `outputs/reports/`

## Leakage rule

WavLM-SV and IndicConformer are used **only** in `evaluate.py`. `tests/test_leakage_and_secrets.py` fails if either name
appears in `preprocess_pipeline.py`, `audio_utils.py`, `guards.py`, `rerank.py` or `engines.py`.
# Appendix A selection and paired bootstrap (Track 1)

## The mid-term Svara baseline

The baseline run is separate from the ensemble and does not enter its reranker. For every selected item, it uses the
pinned `InterIIT-RIME/svara_4ksamples_finetuned` checkpoint, one Svara take, the light `baseline_24k.wav` reference
and matching reference transcript, and the raw target text. It does not run IndicF5, the text normalizer, the curated
anchor path, or the ensemble reranker. The current safe long-text split/EOS retry protects completeness. These
settings are in `config.yaml`; the invocation and source reference are recorded in each baseline sidecar JSON.

This is the reproducible operational interpretation of the team's mid-term description. Compare it against the
actual submitted mid-term run record if that record used a different seed, prompt, decoder, or light preprocessing.

The selection adapter runs this baseline after the ensemble and creates one baseline WAV per selected item. It then
scores both systems with WavLM-SV against the mapped enrollment WAV and Whisper-large-v3 CER against the raw target
text. Example after the organizer release:

```bash
python scripts/run_part2_selected.py \
  --catalog inputs/part2_catalog.csv --input-root inputs \
  --seed ORGANIZER_RELEASED_INTEGER --team-id YOUR_OFFICIAL_TEAM_ID \
  --out outputs_lock --mode FULL --n 4 --execute
```

This produces `outputs_lock/part2_work/outputs_manifest.csv`, per-item values in
`outputs_lock/reports/part2_item_scores.csv`, paired score CSVs, a language-wise summary, and exact Appendix A
1,000-replicate intervals for speaker similarity and intelligibility. It also records the clean Git commit, frozen
config/model files, non-secret environment, and checkpoint verification result. Checkpoint verification is strictly
local-cache-only and compares required weight files against the freeze before synthesis; it never downloads. After
scores pass, it creates `outputs_lock/outputs.zip` with exactly 150 WAVs: one ensemble and one midterm baseline WAV
per item under `system/<team_id>/<item_id>.wav` and `midterm_svara4k/<team_id>/<item_id>.wav`, plus
`outputs_lock/outputs_hash.txt`. Existing lock files are never overwritten; use a new output root for a new lock.
The score cache is keyed by all audio hashes, target text, and evaluator revisions, so an interrupted run safely
reuses only identical inputs. The pipeline reads only `inputs/`, never organizer `answers/`.

The project now includes `reproducibility.py` and
`scripts/appendix_a_part2.py` for the End-Term Appendix A procedure. This is
separate from TTS generation seeds and from the acoustic reranker. It runs only
after the organizers publish the seed and pooled Part 2 item manifest.

For selection, provide the pooled manifest CSV with `item_id` formatted as
`team_id/item_id` and a `language` column, plus your official team ID. The
script excludes your own team, hashes each remaining candidate using the exact
UTF-8 bytes `seed|part2_items_<language>|item_id`, sorts by unsigned SHA-256
then ID, and writes up to 25 items each for `hi`, `ta`, and `en`:

```bash
python scripts/appendix_a_part2.py select \
  --manifest /path/to/organizer_part2_manifest.csv \
  --seed ORGANIZER_RELEASED_INTEGER \
  --team-id YOUR_OFFICIAL_TEAM_ID \
  --output outputs/part2_selected_items.csv
```

For paired system-minus-baseline confidence intervals, supply one row per
selected item in a CSV with columns `item_id,language,system_value,baseline_value`.
Run once per measure; the `--measure` value determines the exact Appendix A
key. The result JSON includes all 1,000 sorted differences and the 95% CI at
zero-based positions 24 and 974:

```bash
python scripts/appendix_a_part2.py bootstrap \
  --scores /path/to/part2_speaker_similarity_scores.csv \
  --seed ORGANIZER_RELEASED_INTEGER \
  --measure speaker_similarity \
  --output outputs/part2_speaker_similarity_bootstrap.json
```

Supported measure names are `speaker_similarity`, `intelligibility`,
`naturalness`, and `pronunciation`; the implementation maps them to the exact
keys `part2_speaker_similarity/<language>`,
`part2_intelligibility/<language>`, `part2_naturalness/<language>`, and
`part2_pronunciation/<language>`. It resamples each language independently,
uses identical draws for the paired system and baseline, and averages language
differences equally. It requires data for all three Part 2 languages and
rejects a non-1,000 replicate count. Do not use the current private test
sentences as a substitute for the organizer's pooled items.

**Current availability:** generation seeds are already in `config.yaml` and
passed to both engines. The organizer selection seed and pooled item manifest
are not present in this checkout; therefore official item selection and
official bootstrap intervals have not been run. Listener-based naturalness
and pronunciation also require the organizers' scores. The local WavLM/CER
benchmarks are not the End-Term pooled-item score card.

## Freeze and official-submission state

The team has advised that the submission window was extended to 2–6 December. Confirm the exact current portal
instructions and retain the portal receipt; this checkout does not contain that receipt or a historical frozen Git
SHA. The freeze file records the reproducibility facts and clearly marks release-dependent fields that must be filled
from the official release.

The language-routed architecture uses Svara + IndicF5 for Hindi/Tamil, Svara + English F5-TTS for English, and Svara
for Maithili. The configured candidate generation and reranker settings are recorded in `config.yaml`; the system writes one selected final WAV per input, while intermediate
candidates are stored separately for internal audit. This codebase does not claim that development scores are
organizer pooled-item scores.

The team confirms a Part 2 baseline was submitted at mid-term; the baseline generator is now connected to the
selected-item run. Its historical source/command record was not in this checkout, so the configured interpretation
must be compared with the team's submitted mid-term settings. The internal Iteration-1 reference preprocessing
ablation is not the mid-term baseline. Organizer seed/pooled-item manifest, enrollment consent/source, and fine-tune
corpus provenance must also be completed from team records.

For the release-day workflow, normalized organizer catalog columns, speaker-safe grouping, deterministic item
selection, dry-run inspection, and the immutable output-lock steps, see
[`PART2_OUTPUT_LOCK_WORKFLOW.md`](PART2_OUTPUT_LOCK_WORKFLOW.md). The adapter is
[`scripts/run_part2_selected.py`](scripts/run_part2_selected.py); it uses only `inputs/` and never reads `answers/`.
