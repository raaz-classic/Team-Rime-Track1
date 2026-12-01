# Part 1: Maithili text–audio pipeline

Turns the Maithili pool of [Vaani](https://huggingface.co/datasets/ARTPARK-IISc/Vaani)
(revision `9e6ed4f94f7060e633cbc500480623ae7521522c`) into clean, aligned
text–audio pairs for TTS training, and writes them as `pipeline_manifest_final.csv`.

## Setup

`requirements.txt` pins every Python package, including the ones pulled in
indirectly, to the exact versions of the environment that produced the
reference run:

| | Reference environment |
|---|---|
| OS | Windows 11 |
| GPU | NVIDIA RTX 4060, CUDA build `torch 2.11.0+cu128` |
| Python | 3.11.9 |
| FFmpeg | 8.0.1, shared build |

The steps below install exactly that environment. Follow the section for your
system from top to bottom; every step is a command to run.

- **Python must be 3.11**: some pinned versions (for example pandas 2.2.2)
  have no installers for newer Python.
- **FFmpeg must be version 4–8, as a shared build.** torchcodec decodes Vaani's
  audio through it; FFmpeg 9 does not work.
- An **NVIDIA GPU** with 8 GB or more is recommended for the pilot and batch
  stages. They also run on CPU or Apple Silicon, much more slowly (see
  [Device](#device)).

### Before you start: Hugging Face access (all systems)

The dataset and the model are gated, so this part needs a browser:

1. Sign in at https://huggingface.co.
2. Open https://huggingface.co/datasets/ARTPARK-IISc/Vaani and accept the access terms.
3. Open https://huggingface.co/bodhan-ai/indic-transcribe-core and accept the access terms.
4. Create a **read** token at https://huggingface.co/settings/tokens and copy it.

You will log in with this token in the last install step.

---

### Windows 11 (PowerShell)

Open **PowerShell** (not Command Prompt) and run each block in order.

**1. Install Python 3.11.9 and Git**

```powershell
winget install -e --id Python.Python.3.11 --version 3.11.9
winget install -e --id Git.Git
```

Close PowerShell and open a new one, so the new programs are found.

**2. Allow PowerShell to activate virtual environments** (once per user)

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

**3. Install FFmpeg 8.0.1 (shared build)**

This downloads the reference build to `C:\ffmpeg` and adds it to your user
`PATH` permanently.

```powershell
Invoke-WebRequest -Uri "https://github.com/GyanD/codexffmpeg/releases/download/8.0.1/ffmpeg-8.0.1-full_build-shared.zip" -OutFile "$env:TEMP\ffmpeg.zip"
Expand-Archive -Path "$env:TEMP\ffmpeg.zip" -DestinationPath "C:\ffmpeg" -Force
$ffmpegBin = "C:\ffmpeg\ffmpeg-8.0.1-full_build-shared\bin"
[Environment]::SetEnvironmentVariable("Path", [Environment]::GetEnvironmentVariable("Path", "User") + ";$ffmpegBin", "User")
$env:Path += ";$ffmpegBin"
ffmpeg -version
```

The last line should start with `ffmpeg version 8.0.1`.

**4. Check the NVIDIA driver** (GPU machines only)

```powershell
nvidia-smi
```

Note the `CUDA Version` in the top right. It must be 12.8 or higher for the
`cu128` build below (12.6 → use `cu126`; 13.0 or higher → `cu128` is fine).
If the command is not found, install the latest driver from
https://www.nvidia.com/Download/index.aspx (NVIDIA provides no command-line
installer), then reopen PowerShell.

**5. Get the code**

```powershell
git clone https://github.com/purves930-wq/Team-Rime-Track1.git
cd Team-Rime-Track1\part_1
```

(If you received the code as a zip, unzip it and `cd` into its `part_1` folder instead.)

**6. Create the virtual environment**

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python --version
python -m pip install --upgrade pip
```

`python --version` should print `Python 3.11.9`.

**7. Install PyTorch with CUDA** (GPU machines only; skip on CPU-only machines)

```powershell
pip install torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu128
```

**8. Install everything else**

```powershell
pip install -r requirements.txt
pip check
```

`pip check` should print `No broken requirements found.`

**9. Log in to Hugging Face**

```powershell
hf auth login
```

Paste the token from "Before you start" when asked.

**10. Check the installation**

```powershell
python -c "import torch, torchaudio, torchcodec, transformers, sentencepiece, datasets; print('torch', torch.__version__, '| CUDA:', torch.cuda.is_available())"
python -m vaani_pipeline --help
```

On a GPU machine the first command prints `torch 2.11.0+cu128 | CUDA: True`.

**Every new PowerShell window:** `cd` into `part_1` and run `.venv\Scripts\Activate.ps1`.

---

### Linux (Ubuntu 22.04 / 24.04)

**1. Install Python 3.11, Git and FFmpeg**

```bash
sudo apt update
sudo apt install -y software-properties-common git ffmpeg
sudo add-apt-repository -y ppa:deadsnakes/ppa
sudo apt update
sudo apt install -y python3.11 python3.11-venv
python3.11 --version
ffmpeg -version | head -1
```

Ubuntu's FFmpeg is 4.4 (22.04) or 6.1 (24.04); both work. If
`ffmpeg -version` shows 9 or higher, see [FFmpeg 9 on Linux](#ffmpeg-9-on-linux) below.

**2. Install or check the NVIDIA driver** (GPU machines only)

```bash
nvidia-smi
```

If the command is not found:

```bash
sudo ubuntu-drivers install
sudo reboot
```

After the reboot, run `nvidia-smi` again and note the `CUDA Version`: 12.8 or
higher → `cu128` below; 12.6 → `cu126`.

**3. Get the code**

```bash
git clone https://github.com/purves930-wq/Team-Rime-Track1.git
cd Team-Rime-Track1/part_1
```

**4. Create the virtual environment**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python --version
python -m pip install --upgrade pip
```

**5. Install PyTorch with CUDA** (GPU machines only; skip on CPU-only machines)

```bash
pip install torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu128
```

**6. Install everything else**

```bash
pip install -r requirements.txt
pip check
```

**7. Log in to Hugging Face**

```bash
hf auth login
```

**8. Check the installation**

```bash
python -c "import torch, torchaudio, torchcodec, transformers, sentencepiece, datasets; print('torch', torch.__version__, '| CUDA:', torch.cuda.is_available())"
python -m vaani_pipeline --help
```

**Every new terminal:** `cd` into `part_1` and run `source .venv/bin/activate`.

#### FFmpeg 9 on Linux

Only if your distribution's FFmpeg is 9 or newer: install the reference
FFmpeg 8 build and point the library path at it.

```bash
curl -L -o /tmp/ffmpeg8.tar.xz "https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/autobuild-2026-02-28-12-59/ffmpeg-n8.0.1-66-g27b8d1a017-linux64-gpl-shared-8.0.tar.xz"
sudo mkdir -p /opt/ffmpeg8
sudo tar -xf /tmp/ffmpeg8.tar.xz -C /opt/ffmpeg8 --strip-components=1
echo 'export LD_LIBRARY_PATH=/opt/ffmpeg8/lib:$LD_LIBRARY_PATH' >> ~/.bashrc
source ~/.bashrc
```

---

### macOS (Apple Silicon or Intel)

macOS has no CUDA: the model runs on the CPU or, on Apple Silicon, with
`--device mps`.

**1. Install Homebrew** (skip if `brew --version` already works)

```bash
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
```

Follow the two `eval` lines Homebrew prints at the end, then open a new terminal.

**2. Install Python 3.11, Git and FFmpeg 8**

```bash
brew install python@3.11 git ffmpeg@8
```

Use `ffmpeg@8`, not `ffmpeg`: Homebrew's `ffmpeg` is version 9, which torchcodec cannot use.

**3. Point torchcodec at FFmpeg 8** (permanently, for zsh)

`ffmpeg@8` is not linked into the system path, so torchcodec needs to be told
where it is:

```bash
echo 'export DYLD_FALLBACK_LIBRARY_PATH="$(brew --prefix ffmpeg@8)/lib"' >> ~/.zshrc
source ~/.zshrc
echo $DYLD_FALLBACK_LIBRARY_PATH
```

The last line should print a path ending in `ffmpeg@8/lib`. Run the pipeline
from this terminal; macOS drops `DYLD_*` variables when they pass through
system programs (for example a script started via `/usr/bin/env` or `perl`).

**4. Get the code**

```bash
git clone https://github.com/purves930-wq/Team-Rime-Track1.git
cd Team-Rime-Track1/part_1
```

**5. Create the virtual environment**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python --version
python -m pip install --upgrade pip
```

**6. Install everything**

```bash
pip install -r requirements.txt
pip check
```

**7. Log in to Hugging Face**

```bash
hf auth login
```

**8. Check the installation**

```bash
python -c "import torch, torchaudio, torchcodec, transformers, sentencepiece, datasets; print('torch', torch.__version__, '| MPS:', torch.backends.mps.is_available())"
python -m vaani_pipeline --help
```

**Every new terminal:** `cd` into `part_1` and run `source .venv/bin/activate`.

---

### Self-checks when a stage starts

The pilot and batch stages check themselves before processing: they decode
one Vaani record and run the model once, and stop with an error message if
either fails (for example a missing or wrong FFmpeg version).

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
