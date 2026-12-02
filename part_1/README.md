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



# Track 1 – Part 1: Voice Gain 

End-to-end reproducible codebase for the **Part 1 Voice Gain** evaluation in **Maithili**, comparing:

| Role | Checkpoint | Inference Pipeline | Key Settings |
|---|---|---|---|
| **Final System** | `svara-eval/models/svara_checkpoints/after_004000` | `svara-eval/scripts/run_eval.sh` | `--language Maithili --max-retries 0 --seed 2026` (normalization off) |
| **Voice-Gain Baseline** | `svara-eval/models/svara_checkpoints/merged_model` | `svara-eval/scripts/run_compare.sh --only-model-a` (defaults to `pure`) | `--language Maithili --seed 2026` |

Both systems share the same base model (`kenpath/svara-tts-v1`), LoRA setup (`r=64`, `alpha=64`), and decoding hyperparameters (`temperature=0.7`, `top_p=0.95`, `seed=2026`). The `--only-model-a` baseline uses `pure` inference by default: it retains reference audio for voice cloning but skips reference transcription, text normalization, reference-audio preprocessing, the two-space target-text prefix, and six-second reference clipping. Thus, this is an inference ablation, not a matched-preprocessing comparison.

> **Model inventory and integrity reference:** [`part_1/svara-eval/models.freeze.txt`](svara-eval/models.freeze.txt) is the authoritative generated inventory for the models used by this Part 1 system and evaluation. It records model files, pinned Hugging Face revisions, and SHA-256 hashes, including supporting inference assets. Use it when checking which model assets and exact versions are required; it is distinct from `part1_voice_gain/freeze.txt`, which records the specific final-system and baseline checkpoint hashes and locked commands.
>
> From `part_1/svara-eval/`, verify that the generated inventory is current with `python scripts/write_models_freeze.py --check`. Regenerate it with `python scripts/write_models_freeze.py` when the source manifests or pinned model inventory change.

---

## Repository Layout

```text
part_1/
├── svara-eval/                        # Evaluation engine, pinned third-party repos & checkpoints
│   ├── envs/                          # Conda environment definitions (tts, asr_indicconformer, indic_tn)
│   ├── scripts/                       # Setup, model download, run_eval.sh, run_compare.sh
│   ├── src/svara_eval/                # TTS inference, Whisper/IndicConformer ASR, WavLM similarity
│   └── models.freeze.txt              # SHA-256 manifest of all models and pinned HF revisions
└── part1_voice_gain/
    ├── configs/
    │   ├── final_system.yaml          # Final System training & locked inference config
    │   └── voice_gain_baseline.yaml   # Voice-Gain Baseline training & locked inference config
    ├── scripts/
    │   ├── 01_train_matched.py        # Matched LoRA fine-tuning entrypoint (fixed seeds)
    │   ├── 02_verify_freeze.py        # Generates freeze.txt with SHA-256 hashes & CLI commands
    │   ├── 03_select_eval_items.py    # Appendix A deterministic UTF-8 SHA-256 sampler (30 sentences + 1 speaker)
    │   ├── 04_run_inference.py        # Generates 30+30 WAVs, validates mono WAVs, builds outputs.zip & outputs_hash.txt
    │   └── 05_bootstrap_score.py      # Appendix A 1,000-replicate bootstrap CI, gap closed g, Level & points
    ├── freeze.txt                     # Checkpoint A freeze manifest (generated by 02_verify_freeze.py)
    ├── reproduce_part1.sh             # Single-command end-to-end reproduction script
    └── README.md
```

---

## Step-by-Step Setup (From Scratch)

### Requirements
- **OS:** Linux (tested on Ubuntu, Python 3.10)
- **GPU:** NVIDIA GPU with $\ge 16\text{ GB}$ VRAM recommended (CPU works but is slow)
- **Disk:** ~38 GB (~25 GB base `svara-eval` + ~13 GB for `merged_model`)
- **Tools:** `git`, `conda` (Miniconda/Miniforge), `ffmpeg`

### Step 1: Clone the Repository with Submodules
```bash
git clone --recurse-submodules https://github.com/purves930-wq/Team-Rime-Track1.git
cd Team-Rime-Track1
git submodule update --init --recursive
cd part_1/svara-eval
```

### Step 2: Prepare Third-Party Repositories & Patches
```bash
bash scripts/setup_third_party.sh
```
This initializes `NeMo`, `IndicLID`, and `indic-text-normalization`, applies the local `IndicLID` patches, and links `IndicLID` to its model directory.

### Step 3: Create the Three Conda Environments
`svara-eval` uses three isolated conda environments because their dependencies conflict (you only activate `tts`; the scripts invoke `asr_indicconformer` and `indic_tn` automatically):
```bash
conda env create -f envs/tts.yml
conda env create -f envs/asr_indicconformer.full.yml
conda env create -f envs/indic_tn.full.yml
```
*(If `/tmp` runs out of space while unpacking wheels, prefix with `TMPDIR=/path/with/space`.)*

### Step 4: Download & Verify Model Weights
Download the default weights **and** the baseline comparison checkpoint (`merged_model`):
```bash
conda activate tts
python scripts/setup_models.py --with-compare
```
To verify checksums without re-downloading:
```bash
python scripts/setup_models.py --verify-only
```
Public Hugging Face models (`kenpath/svara-tts-v1`, `hubertsiuzdak/snac_24khz`, `openai/whisper-large-v3`, `microsoft/wavlm-base-plus-sv`, `ai4bharat/IndicBERTv2-MLM-only`) download automatically on first run at the exact commits pinned in `svara-eval/src/svara_eval/eval_config.py`.

#### Manual download (browser)

Team Google Drive folder:
https://drive.google.com/drive/folders/1QLnVL4EwniT6B8TQ2Ngea8hhpLMR8bKf?usp=sharing

It contains one `models/` folder with this layout:

| File in the Drive folder | Size | Needed for |
|---|---|---|
| `models/indicconformer_stt_mai_hybrid_rnnt_large.nemo` | 523 MB | Maithili ASR |
| `models/indiclid/indiclid-ftn/model_baseline_roman.bin` | 261 MB | language detection |
| `models/indiclid/indiclid-ftr/model_baseline_roman.bin` | 282 MB | language detection |
| `models/indiclid/indiclid-bert/basline_nn_simple.pt` | 1.1 GB | language detection |
| `models/svara_checkpoints/after_004000/` (6 files) | 6.6 GB | default Svara model |
| `models/svara_checkpoints/merged_model/` (6 files) | 6.6 GB | only `compare_two_models.py` |
| `models/svara_checkpoints/merged_model_small/` (6 files) | 6.6 GB | only `compare_two_models.py` |

Each `svara_checkpoints/<name>/` folder holds `config.json`, `generation_config.json`,
`chat_template.jinja`, `tokenizer.json`, `tokenizer_config.json` and
`model.safetensors`. Download all six.

**Option A (recommended): download, then let the script place and check the files**

1. Open the link, right-click the `models` folder and choose **Download**. Google zips
   the folder. Large folders arrive as several zip files (`models-…-001.zip`,
   `models-…-002.zip`, …); download all of them. To skip the comparison checkpoints,
   open `models/svara_checkpoints/` and download only what you need instead.
2. Unzip every part into the same folder, for example `~/Downloads/drive_models`.
   Where exactly the files end up inside it does not matter.
3. From `part_1/svara-eval`, with the `tts` env active:

   ```bash
   python scripts/setup_models.py --from-dir ~/Downloads/drive_models                 # default models
   python scripts/setup_models.py --from-dir ~/Downloads/drive_models --with-compare  # + comparison checkpoints
   ```

   The script finds each file by its folder path, checks its SHA-256, copies it to the
   right place in `models/`, and links IndicLID to it. Add `--mode move` to move the
   files instead of copying them (saves disk space).

**Option B: place the files yourself**

1. Download the files one by one (open the file, then the download button). For large
   files Google shows "can't scan this file for viruses"; click **Download anyway**.
2. Put them under `part_1/svara-eval/models/` with exactly the same subfolders as in
   the Drive folder, without the top-level `models/` prefix. For example, Drive
   `models/svara_checkpoints/after_004000/model.safetensors` goes to
   `models/svara_checkpoints/after_004000/model.safetensors`. The full target layout is
   shown below.
3. Link IndicLID to its models (Step 2 already does this; running it again is harmless):

   ```bash
   bash scripts/setup_third_party.sh
   ```

4. Check that every file is complete and correct:

   ```bash
   python scripts/setup_models.py --verify-only
   python scripts/setup_models.py --verify-only --with-compare   # if you downloaded the comparison checkpoints
   ```

   Every line must read `[OK]`. A `[MISSING]` file is absent, in the wrong folder, or
   an incomplete download; download it again.

Resulting layout:

```
models/
├── indiclid/indiclid-ftn/model_baseline_roman.bin
├── indiclid/indiclid-ftr/model_baseline_roman.bin
├── indiclid/indiclid-bert/basline_nn_simple.pt
├── indicconformer_stt_mai_hybrid_rnnt_large.nemo
└── svara_checkpoints/
    ├── after_004000/                      fine-tuned Svara model (default)
    ├── merged_model/                      only with --with-compare
    └── merged_model_small/                only with --with-compare
```

The remaining models (`kenpath/svara-tts-v1`, `hubertsiuzdak/snac_24khz`,
`openai/whisper-large-v3`, `microsoft/wavlm-base-plus-sv`,
`ai4bharat/IndicBERTv2-MLM-only`) download automatically from Hugging Face on the
first run (~10 GB, cached in `~/.cache/huggingface`). They are loaded at fixed
commits, not the latest version (see [Model versions](#model-versions)).

### Step 5: Verify the Environment
```bash
conda activate tts
python scripts/check_setup.py --model-path models/svara_checkpoints/after_004000
python scripts/check_setup.py --model-path models/svara_checkpoints/merged_model
```
Both commands should finish with `All required checks passed.`

---

## Deliverables Workflow (Checkpoints A, B, and C)

Run all commands below from `part_1/part1_voice_gain/` with `conda activate tts`.

### Training (Optional — Only if Re-Training from Manifests)
`01_train_matched.py` runs identical LoRA fine-tuning (`r=64`, `alpha=64`, `lr=2e-4`, `bf16`, `seed=2026`) on tokenized datasets from either manifest:
```bash
python scripts/01_train_matched.py --config configs/final_system.yaml
python scripts/01_train_matched.py --config configs/voice_gain_baseline.yaml
```

---

### Checkpoint A: System Freeze (Before Seed Release)
Compute SHA-256 hashes for the frozen Final System (`after_004000`) and Voice-Gain Baseline (`merged_model`) checkpoints, manifests, git commit, and locked CLI commands:
```bash
python scripts/02_verify_freeze.py
```
**Deliverable produced:** `freeze.txt` (containing `[part1_voice_gain_final_system]` and `[part1_voice_gain_baseline]` with exact SHA-256 hashes, generation commands, and seeds).

---

### Checkpoint B: Deterministic Selection & Outputs Lock (After Seed Release)

1. **Deterministic Appendix A Selection (`03_select_eval_items.py`)**  
   Uses exact UTF-8 SHA-256 sorting (`SHA-256(f"{seed}|{selection}|{item_id}")`, tie-broken by UTF-8 byte order), excluding Team `3962`, to select **30 sentences** (`part1_sentences`) and **1 enrollment speaker** (`part1_speaker`):
   ```bash
   python scripts/03_select_eval_items.py \
     --seed <OFFICIAL_SEED> \
     --team-id 3962 \
     --sentences-pool <POOLED_SENTENCES_CSV_OR_JSON> \
     --speakers-pool <POOLED_SPEAKERS_CSV_OR_JSON>
   ```
   Outputs written to `selection/`:
   - `selected_sentences.txt` — 30 selected sentences in rank order
   - `selected_items.json` — selected speaker + sentence IDs and metadata
   - `selection_verification.csv` — SHA-256 digests and ranks for `evaluation.zip`

2. **Locked Inference, Completeness Check & Packaging (`04_run_inference.py`)**  
   Generates **exactly 1 WAV per sentence** for both models (no retries, `--max-retries 0`, normalization off), validates that all 30 + 30 files are non-empty mono WAVs matching the selected IDs, and packages them:
   ```bash
   python scripts/04_run_inference.py
   ```
   **Deliverables produced:**
   - `outputs.zip` (30 `final_system/*.wav` + 30 `baseline/*.wav`)
   - `outputs_hash.txt` (SHA-256 hash of `outputs.zip`)

   *(Do not cherry-pick across seeds, normalize, or edit WAVs after generation.)*

---

### Checkpoint C: Bootstrap Evaluation & End-Term Submission

1. **Appendix A 1,000-Replicate Bootstrap CI (`05_bootstrap_score.py`)**  
   Once blind listening test preference scores (`item_id,score` CSV or `{item_id: score}` JSON) are available, compute the observed preference $x$, gap closed $g = (x - 0.5)/0.5$, 95% CI (`diffs[24]`, `diffs[974]`), Level (0–4), and points:
   ```bash
   python scripts/05_bootstrap_score.py \
     --seed <OFFICIAL_SEED> \
     --scores-file <LISTENER_SCORES_CSV_OR_JSON>
   ```
   **Deliverable produced (for `evaluation.zip`):** `evaluation/bootstrap_results.json` and `evaluation/bootstrap_summary.csv` (alongside `selection/selection_verification.csv`).

2. **Single-Command Reproduction (`reproduce_part1.sh`)**  
   Reproduces freeze verification, Appendix A selection, locked inference (`outputs.zip` + `outputs_hash.txt`), and (optionally) bootstrap scoring in one command:
   ```bash
   bash reproduce_part1.sh \
     --seed <OFFICIAL_SEED> \
     --sentences-pool <POOLED_SENTENCES> \
     --speakers-pool <POOLED_SPEAKERS> \
     [--scores-file <LISTENER_SCORES>]
   ```

---
