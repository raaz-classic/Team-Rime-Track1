# Rime Part 4: Judge without a jury

Two automatic evaluators for Hindi and Tamil TTS. Both use the same command-line contract from the PS:

* **Input:** `manifest.csv` with columns `clip_id, audio_path, language, text, reference_audio_path, target_word, contrast`.
  Columns a criterion doesn't need may be empty. Relative paths are resolved from the manifest's folder.
* **Output:** `scores.csv` with one row per clip and criterion: `clip_id, criterion, score, predicted_word`.
  * `criterion` is `naturalness`, `pronunciation` or `speaker_similarity`.
  * A higher `score` is better. The PS scores only rank order, so the scale is free.
  * Baseline: each tool's native scale (UTMOS MOS, Whisper character accuracy, WavLM cosine; cosine is mathematically
    in [-1, 1], not forced to [0, 1]).
  * IndicJudge: 3 + a weighted average of frozen per-language z-scores (each feature clipped to [-6, 6]); it is not
    restricted to the listener MOS range of 1–5.
  * `predicted_word` is the `target_word`, the `contrast` word or `unclear` on minimal-pair clips, and empty otherwise.

| `--evaluator` | What it is |
|---|---|
| `baseline` | **Scored baseline:** one existing public evaluator per criterion, its raw output reported as-is |
| `indicjudge` | **Our system:** the same public evaluators plus Indic-specific enhancements |

The scored baseline received judge approval on Discord (as confirmed by the team on 2026-12-02). The
system and baseline both emit the Part 4 output contract. Baselines are reported alongside system results; they do not
replace listener-based evaluation.

## What each evaluator measures

| Criterion | Baseline (one public evaluator, raw output) | IndicJudge |
|---|---|---|
| Naturalness | UTMOS22-strong (SpeechMOS) predicted MOS | UTMOSv2 (5 folds × 3 crops) + 0.5 × F0 range in semitones (flat, read-style prosody cue) |
| Pronunciation | Character accuracy max(0, 1 − CER) of Whisper-large-v3 (PS fixed tool, language set, PS normalisation) | **Contrastive phonological probing:** LM-free CTC likelihood of the intended text vs generated single-sound foils (aspiration, voicing, retroflex/dental, vowel length, nasalisation, gemination, ல/ள/ழ, ர/ற, ண/ன/ந), from MMS-1B and Vakyansh. LM-free CER of MMS, Vakyansh and Whisper is kept at 0.25 weight. |
| Speaker similarity | Raw cosine of WavLM-base-plus-SV x-vectors of the clip and whole reference (PS fixed tool; cosine range −1 to 1) | WavLM-SV + ECAPA + WeSpeaker ResNet-293 + ResNet-221, each against the centroid of 4 s reference windows, z-scored and averaged |
| Minimal pair → `predicted_word` | The target or contrast, whichever sentence Whisper-large-v3 finds more likely for the audio (raw margin, no prior, no calibration) | Adds MMS. Removes Whisper's word-frequency prior (its margin on silence × 0.5). Thresholds calibrated per pair on MMS-TTS renders of both words. Listener context prior of 0.25 toward the target. `unclear` when the LM-free CER is above 0.6. |

All models are public checkpoints pinned to exact revisions in `part4/models.py`. Nothing is trained. The configs fix the
weights and per-language normalisation constants (`configs/*.json`), so a clip's score never depends on the other clips.

## Setup (once)

Every package is pinned to the exact version used for the validated runs (`requirements.txt`, with
per-OS markers). The setup scripts make a private environment in `./env`, so nothing else on the machine is touched.

| System | Command |
|---|---|
| Linux / macOS | `bash setup.sh --test` |
| Windows (PowerShell) | `powershell -ExecutionPolicy Bypass -File setup.ps1 -Test` |
| Docker (any OS) | `docker build -t rime-part4 .` (see the top of `Dockerfile` for the run command) |

* **Validated platforms:** Linux with CUDA and macOS CPU. Windows setup is included but has not been validated end to end.
  Needs Python 3.10 or 3.11 and git. If no usable Python is found but conda is, `setup.sh` makes one in `./py310`.
* **`--test`** runs both evaluators on the 4 clips in `examples/` and compares the output with `examples/expected/`
  (PASS = same `predicted_word` and scores within 0.1).
* **`python scripts/check_setup.py`** re-checks the environment at any time: Python, every pinned version, GPU, disk.
* **Hardware:** a CUDA GPU with about 8 GB is recommended. CPU inference is supported in fp32 but substantially slower;
  runtime depends on the machine and clip count. Apple Silicon Macs use CPU. Windows and Intel macOS are unverified.
* **Weights:** the first run downloads about 14 GB of public weights at pinned revisions into `~/.cache/huggingface`
  and `~/.cache/torch`. Set `HF_HOME` to put them elsewhere.
* **Audio:** wav, flac and ogg need nothing extra; mp3, m4a and aac need `ffmpeg` on the PATH.
  Inputs are decoded as mono and resampled to 16 kHz; clips shorter than 0.5 seconds are padded. References are capped
  at 120 seconds. Long input clips are processed in full, so keep them to the duration supplied by the task.

## Run

After `setup.sh`, use `env/bin/python` (Windows: `env\Scripts\python.exe`) in place of `python` below.
`run_part4.sh` picks `./env` up by itself.

Our system:

```bash
python evaluate.py --manifest /path/to/inputs/manifest.csv --out results/scores_indicjudge.csv --evaluator indicjudge
```

The baseline:

```bash
python evaluate.py --manifest /path/to/inputs/manifest.csv --out results/scores_baseline.csv --evaluator baseline
```

Both, sharing one feature cache. With an answers folder it also scores them like the PS does:

```bash
bash run_part4.sh /path/to/inputs results [/path/to/answers [seed [our_team_id]]]
```

**Inputs can be any of these layouts** (`scripts/prepare_inputs.py`):

| Layout | Example |
|---|---|
| A manifest file | `.../manifest.csv` |
| One set | `<dir>/manifest.csv` or `<dir>/inputs/manifest.csv` |
| Pooled, one folder per team | `<dir>/[part4/]<team_id>/[inputs/]manifest.csv` |

* **Pooled folders** are merged into `results/pooled_manifest.csv` with `team_id/item_id` clip IDs. The models then
  load once for all teams.
* **Per-team copies** of both score files are written to `results/per_team/<team_id>/`, with the original clip IDs.
* **Answers** can be one folder, or one per team (`<team>/` or `<team>/answers/`).

**Long runs:**
* Each model runs in chunks of 300 clips, and every chunk is cached by the exact clip IDs it contains.
* After a crash or restart, run the same command again: finished chunks are reused. Cache identity includes the input
  audio bytes, Part 4 Python source and key package versions. Use the same device and chunk size when reproducing a run.
* Progress lines show elapsed hours.
* IndicJudge takes about 14 s per clip on an RTX A4000 (about 3.8 h per 1,000 clips). The baseline adds about 1 s per
  clip, because it reuses IndicJudge's Whisper and WavLM results.

**What a run writes:**

* `scores_*.csv`: the PS output.
* `scores_*.csv.report.json`: every input problem (missing or unreadable audio, missing reference, unknown language),
  every per-clip model error, any failed stage, and any criterion that had no evidence for a clip.
* `features_*.csv` (optional): the raw per-model numbers behind each score.
* `explanations.csv` (IndicJudge): for each clip, the word and sound contrast the audio most resembles instead of the
  intended form, e.g. मीठा heard as मीथा, retroflex→dental.

**Exit codes:**

| Code | Meaning |
|---|---|
| 0 | Every clip has its 3 rows and a valid `predicted_word`, and every model ran |
| 2 | The output was written, but the report lists problems |
| 1 | The manifest is unusable (no `clip_id` or `audio_path` column, empty or duplicate `clip_id`) |

## Robustness

**A clip is never dropped:**

* A clip with no audible speech (missing, unreadable, empty or silent file) gets the lowest possible score on every
  criterion and `predicted_word = unclear`, as a listener would rate it. The report flags it.
* Clips under 0.5 s are zero-padded.
* Any audio format `soundfile` or `librosa` can read is accepted. Audio is resampled to 16 kHz mono.
* If one clip makes one model fail, only that model's feature is missing for that clip. The remaining models in the
  criterion carry the score, with weights renormalised.
* Each model runs in its own process, so GPU memory is released between models. A crashed stage is retried once.
* A criterion with no usable evidence for a clip gets the neutral 3.0, for example `speaker_similarity` when no
  reference audio was given. This is listed in the report.
* A tiny deterministic tie-breaker keeps scores distinct, because the PS counts a predicted tie as wrong.
* The output is validated against the manifest before the run reports success: 3 rows per clip, finite scores, and a
  valid `predicted_word`.

## Reproducing the Part 4 result (code.zip requirements)

**Headline result, one command.** It runs both evaluators on the released inputs, then scores them against the answers
with the released seed:

```bash
bash run_part4.sh <released inputs> outputs/part4 <released answers> <released seed> <our team_id>
```

**Model weights.** Everything is public and downloaded automatically on the first run. Each link below goes to the pinned
revision. `python scripts/make_freeze.py` writes the SHA-256 of every file the evaluators load to
`freeze/checkpoints.sha256`, for comparison with `freeze.txt`.

| Weights | Revision |
|---|---|
| [facebook/mms-1b-all](https://huggingface.co/facebook/mms-1b-all/tree/3d33597edbdaaba14a8e858e2c8caa76e3cec0cd) | `3d33597edbda` |
| [Harveenchadha/vakyansh-wav2vec2-hindi-him-4200](https://huggingface.co/Harveenchadha/vakyansh-wav2vec2-hindi-him-4200/tree/e2568c3f7868d8aa3aaabcf28fa100d10d54c170) | `e2568c3f7868` |
| [Harveenchadha/vakyansh-wav2vec2-tamil-tam-250](https://huggingface.co/Harveenchadha/vakyansh-wav2vec2-tamil-tam-250/tree/0bd7c7d87da18a71b246ce3e543244bdba983e36) | `0bd7c7d87da1` |
| [openai/whisper-large-v3](https://huggingface.co/openai/whisper-large-v3/tree/06f233fe06e710322aca913c1bc4249a0d71fce1) | `06f233fe06e7` |
| [microsoft/wavlm-base-plus-sv](https://huggingface.co/microsoft/wavlm-base-plus-sv/tree/feb593a6c23c1cc3d9510425c29b0a14d2b07b1e) | `feb593a6c23c` |
| [speechbrain/spkrec-ecapa-voxceleb](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb/tree/0f99f2d0ebe89ac095bcc5903c4dd8f72b367286) | `0f99f2d0ebe8` |
| [Wespeaker/wespeaker-voxceleb-resnet293-LM](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet293-LM/tree/6e6bffe5bf3d772a1f143dc6dbfea58a0799ea83) | `6e6bffe5bf3d` |
| [Wespeaker/wespeaker-voxceleb-resnet221-LM](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet221-LM/tree/26732f43821f238bfb258c5ef54924a798e62118) | `26732f43821f` |
| [sarulab-speech/UTMOSv2](https://huggingface.co/sarulab-speech/UTMOSv2/tree/506474f2b33dc77c234d668cc419be1861899cad) | `506474f2b33d` |
| [facebook/mms-tts-hin](https://huggingface.co/facebook/mms-tts-hin/tree/1d83b223ec78e30b944f7d96bd117eb3d7023303) | `1d83b223ec78` |
| [facebook/mms-tts-tam](https://huggingface.co/facebook/mms-tts-tam/tree/e9cf59dae34f0f51e3b1842876a658e4516f9fe4) | `e9cf59dae34f` |
| [facebook/wav2vec2-base](https://huggingface.co/facebook/wav2vec2-base/tree/0b5b8e868dd84f03fd87d01f9c4ff0f080fecfe8) | `0b5b8e868dd8` |
| [UTMOS22-strong / SpeechMOS](https://github.com/tarepan/SpeechMOS/tree/ed25eacbfa42b99156c36ebec67a733b5dbb9b79) | `ed25eacbfa42b99156c36ebec67a733b5dbb9b79` (v1.2.0) |
| UTMOSv2 fold weights | Hugging Face revision above; each file hash is in `freeze/checkpoints.sha256` |

UTMOSv2 upstream asks timm for a floating EfficientNet initializer even though the entire pinned fold checkpoint
replaces those weights. This implementation disables that initializer download and strictly loads the full pinned
checkpoint, so this extra model repository is not a runtime dependency.

**Seeds, batch size and data order:**

| What | Setting |
|---|---|
| Model processes | python, numpy and torch seed 0 in each model process; cudnn deterministic; `CUBLAS_WORKSPACE_CONFIG=:4096:8` |
| UTMOSv2 | seed 42, 5 folds × 3 crops |
| MMS-TTS anchor renders | seeds 11 and 12 |
| Phonological-foil subsampling | SHA-256 of the clip ID |
| Whisper | greedy decoding |
| Batch size | 1 clip (a clip's foils are scored together in one batch) |
| Data order | manifest order, in chunks of 300 clips |
| Released seed | does not affect the scores; it is used only by the Appendix A bootstrap in `scripts/score_part4.py` |

**Freeze record.** `python scripts/make_freeze.py`, run after committing on the machine that holds the weights, writes
`freeze.txt` at the root of `part_4/`. It contains:
* the commit, the tree hash and the hash of each code file
* the hashes of both configs and `requirements.txt`
* the exact system, baseline and scoring commands
* every seed and model revision
* the SHA-256 of every checkpoint

It refuses to run if the work tree has uncommitted changes.

**Tests:** `python tests/test_score_part4.py` (scorer and Appendix A) and `python tests/test_prepare_inputs.py` (release
layouts).

## Check against listener answers

If you have an `answers/` folder (`ratings.csv`, `heard_words.csv`, `clip_metadata.csv`) for a set:

```bash
python scripts/score_part4.py --seed 0 --system results/scores_indicjudge.csv --baseline results/scores_baseline.csv \
    --manifest inputs/manifest.csv --set myset=answers --out results/results.json
```

This computes the three PS measures for both evaluators on the same clips, with the Appendix A bootstrap CI of
system − baseline:

* agreement with listeners, with its listener ceiling
* word identification
* pairwise ranking

* **Pooled scoring:** pass one `--set team_id=answers_dir` per contributed set, and `--exclude-team <our team_id>`. The
  PS scores an evaluator only on other teams' sets.
* **Local checks only:** `--min-clips` / `--min-items` lower the PS coverage thresholds (30 clips, 10 items). The output
  then notes that these are not PS results.

**Appendix A, exactly:**
* Every random choice is SHA-256 of `seed|bootstrap|<measure>|r|j`, with no random-number library (`part4/appendix_a.py`).
* 1,000 paired replicates. The CI of system − baseline is taken at zero-based positions 24 and 974.
* Measure keys: `part4_agreement/<team>/<lang>/<criterion>`, `part4_word_identification`,
  `part4_pairwise_ranking/<criterion>`.
* Part 4 has no `seed|selection|item_id` sampling step, because every eligible clip is scored.

**`results.json` also has:**
* end-term points (weight × share; agreement share = system ÷ listener ceiling)
* the PS level rule
* the PS fallbacks for measures with no qualifying data
* a check that both outputs cover every input item

`python tests/test_score_part4.py` checks all of this against known answers, including the Appendix A worked example.

## Tests run on this code

* **Equivalence:** on 8 reference clips, every feature matches the earlier validated pipeline exactly. The only
  exception is the Whisper minimal-pair margins, which differ by under 0.04 nats because of batching.
* **Baseline:** it has nothing to calibrate (`configs/baseline.json` is frozen). A clip with no audible speech gets each
  tool's lowest value (MOS 1, accuracy 0, cosine −1) and `unclear`.
* **Development set:** both evaluators were run on our 240 contributed clips (120 Hindi, 120 Tamil): 0 input issues,
  0 model errors, 0 failed stages. Each evaluator ranked the human recording above TTS of the same sentence this often:

  | Criterion | IndicJudge (Hindi / Tamil) | Baseline (Hindi / Tamil) |
  |---|---|---|
  | Naturalness | 0.70 / 1.00 | 0.13 / 0.86 |
  | Speaker | 0.96 / 0.74 | 0.87 / 0.70 |

* **Robustness:** `scripts/make_robustness_set.py` adds 15 broken rows: missing, corrupt, empty, 0.1 s and silent audio;
  stereo 44.1 kHz FLAC; a relative path; no or unreadable reference; an odd or unknown language; empty text; a
  half-filled minimal pair; a target missing from the text. Every clip got 3 valid rows, and every problem was named
  in the report.
* **Scorer:** `scripts/score_part4.py` was run end to end on simulated answers.

## Re-calibrating (development only, before the freeze)

```bash
python scripts/calibrate.py --recipe configs/recipe_indicjudge.json --features dev/features_indicjudge.csv --out configs/indicjudge.json
```
