# Part 1: Maithili text–audio pipeline

Turns the Maithili pool of [Vaani](https://huggingface.co/datasets/ARTPARK-IISc/Vaani)
(revision `9e6ed4f94f7060e633cbc500480623ae7521522c`) into clean, aligned
text–audio pairs for TTS training, and writes them as `pipeline_manifest_final.csv`.

## Setup

You need:

- **Python 3.11.**
- **FFmpeg 4–8, as a shared build.** torchcodec decodes Vaani's audio through
  it. FFmpeg 9 does **not** work.
- **A Hugging Face account** with access to the dataset and the model (step 1).
- For the pilot and batch stages, ideally an **NVIDIA GPU** with 8 GB or more.
  They also run on CPU or Apple Silicon, much more slowly (see [Device](#device)).

`requirements.txt` pins every package, including the ones pulled in
indirectly, to the exact versions of the environment that produced the
reference run:

| | Reference environment |
|---|---|
| OS | Windows 11 |
| GPU | NVIDIA RTX 4060, CUDA build `torch 2.11.0+cu128` |
| Python | 3.11.9 |
| FFmpeg | 8.0.1, shared build |

Install exactly those versions; in particular torch, torchaudio and
torchcodec must match each other. Use Python 3.11: some pinned versions (for
example pandas 2.2.2) have no installers for newer Python versions.

Run every command from this directory (`part_1/`).

### 1. Hugging Face access (all systems)

1. Sign in at huggingface.co and accept the access terms on both pages:
   [ARTPARK-IISc/Vaani](https://huggingface.co/datasets/ARTPARK-IISc/Vaani) and
   [bodhan-ai/indic-transcribe-core](https://huggingface.co/bodhan-ai/indic-transcribe-core).
2. Create a **read** token under Settings → Access Tokens.
3. Set it in your terminal (shown per system below), or run `hf auth login`
   once after installing.

### 2a. Linux

```bash
sudo apt install ffmpeg python3.11 python3.11-venv   # Ubuntu/Debian; FFmpeg must be 4–8
ffmpeg -version | head -1                            # check the version

python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

If your distribution has no `python3.11` package (for example Ubuntu 24.04),
add it from the deadsnakes PPA (`sudo add-apt-repository ppa:deadsnakes/ppa`)
or use pyenv.

With an NVIDIA GPU, install the CUDA build of torch and torchaudio first.
Check the highest CUDA version your driver supports with `nvidia-smi`
("CUDA Version"), then pick the matching index: `cu130` (13.0+), `cu128`
(12.8+) or `cu126` (12.6+).

```bash
pip install torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu128
```

Then, with or without a GPU:

```bash
pip install -r requirements.txt
export HF_TOKEN=hf_...
```

If your distribution only offers FFmpeg 9 or newer, install FFmpeg 8 from
conda-forge (`conda install -c conda-forge "ffmpeg>=4,<9"`) and run the
pipeline from that conda environment.

### 2b. macOS

macOS has no CUDA; the model runs on the CPU or on Apple Silicon (`--device mps`).

```bash
brew install python@3.11 ffmpeg@8
export DYLD_FALLBACK_LIBRARY_PATH="$(brew --prefix ffmpeg@8)/lib"

python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
export HF_TOKEN=hf_...
```

Use `ffmpeg@8`, not `ffmpeg`: Homebrew's `ffmpeg` is version 9, which
torchcodec cannot use. `ffmpeg@8` is not linked into the system path, so
`DYLD_FALLBACK_LIBRARY_PATH` is required for torchcodec to find it. Set it in
the same terminal that runs Python; macOS drops `DYLD_*` variables when they
pass through system programs (for example a script started with `/usr/bin/env`
or `perl`).

### 2c. Windows (PowerShell)

1. Install Python 3.11 from python.org (the reference run used 3.11.9).
2. Download a **shared** FFmpeg 8 build, for example
   `ffmpeg-8.0.1-full_build-shared.7z` from gyan.dev (the reference build) or
   `ffmpeg-n8.0-latest-win64-gpl-shared.zip` from BtbN on GitHub. Unpack it
   anywhere outside this repository.

```powershell
$env:PATH = "C:\path\to\ffmpeg-8.0.1-full_build-shared\bin;$env:PATH"

py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1        # if blocked: Set-ExecutionPolicy -Scope Process Bypass
python -m pip install --upgrade pip
```

With an NVIDIA GPU, install the CUDA build of torch and torchaudio first (pick
`cu130`, `cu128` or `cu126` from `nvidia-smi` as on Linux; the reference run
used `cu128`):

```powershell
pip install torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu128
```

Then:

```powershell
pip install -r requirements.txt
$env:HF_TOKEN = "hf_..."
```

### Every new terminal

Activate the environment and set the variables again before running anything:

- Linux: `source .venv/bin/activate` and `export HF_TOKEN=...`
- macOS: the same, plus `export DYLD_FALLBACK_LIBRARY_PATH="$(brew --prefix ffmpeg@8)/lib"`
- Windows: `.venv\Scripts\Activate.ps1`, `$env:HF_TOKEN = "..."` and the
  FFmpeg `$env:PATH` line

### 3. Check the installation

```bash
python -c "import torch, torchaudio, torchcodec, transformers, sentencepiece, datasets; print('torch', torch.__version__, '| CUDA:', torch.cuda.is_available())"
python -m vaani_pipeline --help
```

On a GPU machine the first line should print `CUDA: True`.

The pilot and batch stages also check themselves before processing: they
decode one Vaani record and run the model once, and stop with an error
message if either fails (for example a missing or wrong FFmpeg version).

## Run

```bash
python -m vaani_pipeline run --data-dir data
```

This runs three stages in order. Each can also be run on its own:

| Stage | Command | Reads | Writes |
|---|---|---|---|
| Pilot | `pilot` | Vaani records 0–499 | `pilot_manifest.csv`, `pilot_audit.csv`, `audio/` |
| Batches | `batches` | Vaani records 500 onwards | `batches/batch_XXXX_manifest.csv`, `batches/batch_XXXX_audit.csv`, `batches/checkpoint.json`, `audio/` |
| Manifest | `manifest` | pilot and batch CSVs, Vaani metadata | `pipeline_manifest_expanded.csv`, `excluded_existing_transcripts.csv`, `pipeline_manifest_relative_paths.csv`, `pipeline_manifest_final.csv` |

The batch stage is resumable: after each batch of 500 records it saves the
batch files and `checkpoint.json`. If the run stops, run `batches` (or `run`)
again and it continues from the next unprocessed record.

The manifest stage prints the SHA-256 of `pipeline_manifest_final.csv`.

The baseline manifest is built separately (see below).

### Device

LID and ASR run on any device PyTorch supports. By default (`--device auto`)
the model library chooses: a CUDA GPU when one is available, otherwise the CPU.
To choose explicitly:

```bash
python -m vaani_pipeline run --data-dir data --device cpu    # or cuda, mps
```

Before processing starts, the pipeline runs the model once on a short test
tone and stops with an error if the model cannot run on the chosen device.

The model has 1.2B parameters. On CUDA it runs in bf16; on CPU and MPS it runs
in float32, which needs about 5 GB of memory for the weights alone. A GPU with
at least 8 GB of memory is recommended; on CPU the pipeline works but is much
slower.

Because CUDA uses bf16 and CPU/MPS use float32, results from a GPU and from a
CPU or Mac differ slightly more than results from two different GPUs.

### Stopping and resuming

Press Ctrl+C at any time. The pipeline stops within a second; completed
batches and `checkpoint.json` (or the baseline's progress file) are kept, and
running the same command again continues from there.

## What the pipeline does to each record

Checks run in this order; a record is rejected at the first one it fails.

1. Decode to mono float32.
2. Duration between 5 and 30 seconds.
3. Clipping ratio (samples with |x| ≥ 0.999) at most 0.0001.
4. Silence ratio (20 ms frames with RMS < 1e-4) at most 0.05.
5. Write the clip as WAV and hash it (SHA-256). Reject audio already seen.
6. Language identification with Indic Transcribe Core: the top prediction
   must be `mai` with confidence above 0.85.
7. ASR in native mode (ITN on, greedy, up to 512 new tokens). The mean
   per-token probability must be above 0.85 and the transcript non-empty.
8. The most frequent word may make up at most 50% of the transcript.

Accepted clips are saved as `audio/mai_<first 16 hex of hash>.wav`. Every
record, accepted or not, gets an audit row with its measurements and the
reason for rejection.

## Building the final manifest

1. Combine the pilot and batch manifests.
2. Find the records whose Vaani metadata has `isTranscriptionAvailable = yes`,
   and remove every accepted clip whose audio hash appears in the audits for
   those records.
3. Check that every audio file exists, and store `audio_path` relative to the
   data directory (`audio/<pair_id>.wav`).
4. Drop duplicate hashes and sort by `audio_sha256`.

Columns: `pair_id`, `transcript`, `audio_path`, `audio_sha256`.

## Baseline manifest

```bash
python -m vaani_pipeline baseline --data-dir data
```

Builds `data/baseline/baseline_pipeline_manifest.csv` from the pool's own
transcripts, following the problem statement's baseline rules. No model and
no GPU are used.

1. Start with every clip marked `isTranscriptionAvailable = yes` that has a
   non-empty transcript.
2. Drop clips whose transcript contains `[unintelligible]`, `[inaudible]` or
   `<UNKNOWN_SEGMENT>`, in any letter case.
3. Delete every other tag in angle or square brackets (`<pause>`,
   `</static_noise>`, `[breathing]`, …), keeping the words between paired tags.
4. Delete any text in curly braces.
5. Delete `--`, collapse whitespace and drop transcripts left empty.
6. Keep each remaining clip once (first occurrence of each audio hash), with
   its original audio.

The audio is saved exactly as stored in Vaani, as
`data/baseline/audio/<pair_id>.wav`, and hashed as stored. `pair_id` is `mai_`
plus the first 16 hex characters of the SHA-256; `audio_path` is relative to
`data/baseline/` (`audio/<pair_id>.wav`). Rows are sorted by `pair_id`. After
writing, every audio file is checked against its hash, and the manifest's
SHA-256 is printed.

The pass streams the whole pool and saves progress every 1,000 records, so a
stopped run continues where it left off when started again.

## Configuration

All thresholds, model settings and the dataset revision are in
[`vaani_pipeline/config.py`](vaani_pipeline/config.py). Changing any of them
changes the output.

## Reproducibility

The dataset revision and the model revision are pinned in `config.py`, and
every Python package is pinned in `requirements.txt` to the reference
environment (see [Setup](#setup)). With the same versions, the remaining
source of difference is the hardware: floating-point results can differ
slightly between GPU models, and more between a GPU (bf16) and a CPU or Mac
(float32). Most clips are unaffected, but a clip whose LID or token
confidence lies very close to the 0.85 thresholds can change decision, so the
manifest produced on different hardware may differ by a few rows.
