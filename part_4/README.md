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

## Operating systems and setup

The supported environment is 64-bit Python 3.10 or 3.11; the freeze machine used Python 3.10.22. Packages are
version-pinned in `requirements.txt` with OS markers. Setup creates a project-local `env/` and does not install into
the system Python. Allow at least 20 GB free disk space and internet access for the first model download.

| Operating system | Setup and support status |
|---|---|
| Ubuntu 22.04 x86_64 + NVIDIA GPU | **Validated.** Install `python3.10`, `python3.10-venv`, `git`, and `libsndfile1`; then run `bash setup.sh --test`. CUDA 12.1 PyTorch wheels are installed from the pinned requirements. The host needs a compatible NVIDIA driver; a separate CUDA toolkit is not required. |
| Linux x86_64, CPU only | Run the same `bash setup.sh --test`, then invoke `--device cpu` if needed. CPU inference is supported but much slower; full pooled-scale CPU runtime has not been benchmarked. Other distributions were not separately validated; install their Python 3.10/3.11, Git, and libsndfile equivalents. |
| macOS (Intel or Apple Silicon) | Use `brew install python@3.10 git libsndfile`, then `bash setup.sh --test`. A CPU smoke test passed on macOS; individual Mac hardware generations are not all separately validated. This code selects CUDA or CPU; it does not use Apple MPS. Install `ffmpeg` only if using MP3/M4A/AAC input. |
| Windows 10/11 x64, native PowerShell | A setup script is provided but **native Windows has not been validated end to end**. Install Python 3.10/3.11 and Git, then run `powershell -ExecutionPolicy Bypass -File setup.ps1 -Test`. For a more consistent Linux-like environment, use WSL2 with Ubuntu 22.04 and follow the Linux instructions. CUDA in WSL2 additionally requires a correctly configured NVIDIA WSL driver; otherwise run on CPU. |
| Docker | The Dockerfile is for Linux x86_64. Linux NVIDIA GPU execution requires NVIDIA Container Toolkit and `--gpus all`; omit that flag for CPU. Docker Desktop on macOS/Windows and ARM containers are **not validated**. |

Useful host setup commands:

```bash
# Ubuntu 22.04
sudo apt-get update
sudo apt-get install -y python3.10 python3.10-venv git libsndfile1
bash setup.sh --test
```

```bash
# macOS with Homebrew
brew install python@3.10 git libsndfile
bash setup.sh --test
```

```powershell
# Windows PowerShell (best-effort native setup; WSL2 Ubuntu is preferred)
winget install Python.Python.3.10
winget install Git.Git
powershell -ExecutionPolicy Bypass -File setup.ps1 -Test
```

`--test` runs both evaluators on the four bundled synthetic examples and checks their outputs against
`examples/expected/` (same predicted words; score tolerance 0.1). The setup script installs the pinned requirements;
`python scripts/check_setup.py` can be run later to check Python, packages, device, disk and `ffmpeg`.

**Compute:** CUDA GPU with at least 8 GB VRAM is recommended; the reference freeze run used an RTX A4000 with 15.7 GB.
CPU inference uses fp32 and can be several times slower. Runtime varies with hardware, audio duration and clip count.
**Model cache:** first use downloads roughly 14 GB of public model files. Set `HF_HOME` before setup/run to change the
Hugging Face cache directory. No API key is needed for the listed public checkpoints; if a provider requires you to
accept a model's terms, do that on its model page before running. **Audio:** WAV, FLAC and OGG are supported directly;
MP3, M4A and AAC need `ffmpeg` on `PATH`. Audio is decoded as mono and resampled to 16 kHz; clips under 0.5 s are
padded and reference audio is capped at 120 s.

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

Both, sharing one feature cache. Add the answers directory and actual released seed only after organizers publish them;
the script refuses to score answers if the seed argument is missing:

```bash
bash run_part4.sh /path/to/inputs results /path/to/answers <released_seed> [our_team_id]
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

**Outputs lock (before answers are released):** generate one system CSV and one scored-baseline CSV from the released
manifest and audio. The released bootstrap seed is not needed to generate these CSVs.

```bash
bash run_part4.sh <released inputs> outputs/part4
```

This writes `outputs/part4/scores_indicjudge.csv` and `outputs/part4/scores_baseline.csv`; include both in the team's
`outputs.zip`. Do not wait for listener answers to create or alter these files. After the organizers release the
answers, score the already locked CSVs with their seed (this produces metrics/points JSON and does not regenerate the
CSVs):

```bash
python scripts/score_part4.py --seed <released_seed> \
  --system outputs/part4/scores_indicjudge.csv \
  --baseline outputs/part4/scores_baseline.csv \
  --manifest <released_manifest.csv> \
  --set <team_id>=<answers_directory> --exclude-team <our_team_id> \
  --out outputs/part4/results.json
```

The answers directory contains `ratings.csv`, `heard_words.csv` and `clip_metadata.csv`. The manifest and audio paths
are inputs; listener labels and grouping metadata are scoring-only answers. Use the actual released seed; the example
seed `0` in a local test is not the evaluation seed. To lock the output archive after it is assembled, run
`shasum -a 256 outputs.zip > outputs_hash.txt` (macOS/Linux) or
`Get-FileHash outputs.zip -Algorithm SHA256` (PowerShell), and submit the hash required by the organizers.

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

### Direct model-weight downloads

The inference code downloads weights automatically at the immutable revisions above. These are direct file-download
links for manual acquisition; they are large files, so using the automated loader is usually easier. Verify each file
against its full SHA-256 entry in `freeze/checkpoints.sha256` / `freeze.txt`. The extra `facebook/wav2vec2-base` weight
is an indirect UTMOSv2 dependency and is pinned in `part4/models.py` too.

| Model/checkpoint | Direct download |
|---|---|
| MMS-1B shared CTC model | [model.safetensors](https://huggingface.co/facebook/mms-1b-all/resolve/3d33597edbdaaba14a8e858e2c8caa76e3cec0cd/model.safetensors?download=true) |
| MMS Hindi adapter | [adapter.hin.safetensors](https://huggingface.co/facebook/mms-1b-all/resolve/3d33597edbdaaba14a8e858e2c8caa76e3cec0cd/adapter.hin.safetensors?download=true) |
| MMS Tamil adapter | [adapter.tam.safetensors](https://huggingface.co/facebook/mms-1b-all/resolve/3d33597edbdaaba14a8e858e2c8caa76e3cec0cd/adapter.tam.safetensors?download=true) |
| Vakyansh Hindi CTC | [pytorch_model.bin](https://huggingface.co/Harveenchadha/vakyansh-wav2vec2-hindi-him-4200/resolve/e2568c3f7868d8aa3aaabcf28fa100d10d54c170/pytorch_model.bin?download=true) |
| Vakyansh Tamil CTC | [pytorch_model.bin](https://huggingface.co/Harveenchadha/vakyansh-wav2vec2-tamil-tam-250/resolve/0bd7c7d87da18a71b246ce3e543244bdba983e36/pytorch_model.bin?download=true) |
| Whisper large-v3 | [model.safetensors](https://huggingface.co/openai/whisper-large-v3/resolve/06f233fe06e710322aca913c1bc4249a0d71fce1/model.safetensors?download=true) |
| WavLM base-plus speaker verification | [pytorch_model.bin](https://huggingface.co/microsoft/wavlm-base-plus-sv/resolve/feb593a6c23c1cc3d9510425c29b0a14d2b07b1e/pytorch_model.bin?download=true) |
| ECAPA-TDNN speaker model | [embedding_model.ckpt](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb/resolve/0f99f2d0ebe89ac095bcc5903c4dd8f72b367286/embedding_model.ckpt?download=true), [classifier.ckpt](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb/resolve/0f99f2d0ebe89ac095bcc5903c4dd8f72b367286/classifier.ckpt?download=true), [mean_var_norm_emb.ckpt](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb/resolve/0f99f2d0ebe89ac095bcc5903c4dd8f72b367286/mean_var_norm_emb.ckpt?download=true), [label_encoder.txt](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb/resolve/0f99f2d0ebe89ac095bcc5903c4dd8f72b367286/label_encoder.txt?download=true) |
| WeSpeaker ResNet-293 | [ONNX checkpoint](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet293-LM/resolve/6e6bffe5bf3d772a1f143dc6dbfea58a0799ea83/voxceleb_resnet293_LM.onnx?download=true) |
| WeSpeaker ResNet-221 | [ONNX checkpoint](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet221-LM/resolve/26732f43821f238bfb258c5ef54924a798e62118/voxceleb_resnet221_LM.onnx?download=true) |
| UTMOSv2 indirect wav2vec2 base | [pytorch_model.bin](https://huggingface.co/facebook/wav2vec2-base/resolve/0b5b8e868dd84f03fd87d01f9c4ff0f080fecfe8/pytorch_model.bin?download=true) |
| UTMOSv2 fold 0–4 | [fold 0](https://huggingface.co/sarulab-speech/UTMOSv2/resolve/506474f2b33dc77c234d668cc419be1861899cad/fold0_s42_best_model.pth?download=true), [fold 1](https://huggingface.co/sarulab-speech/UTMOSv2/resolve/506474f2b33dc77c234d668cc419be1861899cad/fold1_s42_best_model.pth?download=true), [fold 2](https://huggingface.co/sarulab-speech/UTMOSv2/resolve/506474f2b33dc77c234d668cc419be1861899cad/fold2_s42_best_model.pth?download=true), [fold 3](https://huggingface.co/sarulab-speech/UTMOSv2/resolve/506474f2b33dc77c234d668cc419be1861899cad/fold3_s42_best_model.pth?download=true), [fold 4](https://huggingface.co/sarulab-speech/UTMOSv2/resolve/506474f2b33dc77c234d668cc419be1861899cad/fold4_s42_best_model.pth?download=true) |
| MMS-TTS Hindi anchor model | [model.safetensors](https://huggingface.co/facebook/mms-tts-hin/resolve/1d83b223ec78e30b944f7d96bd117eb3d7023303/model.safetensors?download=true), [PyTorch-format copy](https://huggingface.co/facebook/mms-tts-hin/resolve/1d83b223ec78e30b944f7d96bd117eb3d7023303/pytorch_model.bin?download=true) |
| MMS-TTS Tamil anchor model | [model.safetensors](https://huggingface.co/facebook/mms-tts-tam/resolve/e9cf59dae34f0f51e3b1842876a658e4516f9fe4/model.safetensors?download=true), [PyTorch-format copy](https://huggingface.co/facebook/mms-tts-tam/resolve/e9cf59dae34f0f51e3b1842876a658e4516f9fe4/pytorch_model.bin?download=true) |
| UTMOS22-strong (baseline) | [SpeechMOS v1.0.0 checkpoint download](https://github.com/tarepan/SpeechMOS/releases/download/v1.0.0/utmos22_strong_step7459_v1.pt) |

The repository contains code and links, not downloaded model weights. Model licences and terms are specific to each
upstream repository; check its pinned model card before redistribution or commercial use. In particular, the Meta MMS
ASR and MMS-TTS components are labelled CC-BY-NC 4.0 upstream.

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
python scripts/score_part4.py --seed <released_seed> --system results/scores_indicjudge.csv --baseline results/scores_baseline.csv \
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
* The Appendix A selection table has no Part 4 selection entry; Part 4 scores every released eligible clip. The released
  seed therefore does not select Part 4 clips or alter their score CSVs; it is used for these bootstrap measures after
  answers arrive. Bootstrap items are sorted by UTF-8 ID, system and baseline use paired draws, qualifying sets and
  averaging weights stay fixed, and constant correlations are 0 within a replicate. No replicate is dropped or redrawn.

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
