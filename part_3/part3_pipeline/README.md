# Part 3 pipeline: Hinglish / Tanglish frontend

Turns a raw agent reply into the text the Svara voice reads:

```
reply ─► normalize_text          numbers, money, dates, times, IDs, emails → words
      ─► word tagger (MuRIL)     each word → ENGLISH / HINDI / NAME
      ─► render                  one script per reply:
                                   hi-en → Devanagari (Hindi words) + English read via G2P
                                   ta-en → Tamil script (Tamil words) + English read via G2P
```

There is no SLM in the default path. The pipeline needs no FFmpeg (unlike Part 1).

---

## Setup

### Reference environment

| | Reference environment |
|---|---|
| OS | Ubuntu 22.04 (Linux). Windows runs it through WSL2 with Ubuntu. macOS: see [macOS](#macos-not-tested-by-us-yet) |
| Python | **3.10** (required: fairseq 0.12.2 is pinned to it) |
| PyTorch | `torch 2.5.1` + `torchaudio 2.5.1` (same version and same index) |
| GPU | optional. CUDA 12.1 build (`cu121`) or CPU build (`cpu`) |
| Other key packages | `transformers 4.46.3`, `ai4bharat-transliteration 1.1.3`, `fairseq 0.12.2` |

**Tested here:** x86-64 Linux, Python 3.10.20, torch 2.5.1 and torchaudio 2.5.1 (from PyPI, because the PyTorch index was not reachable from the test machine). Installed with plain `pip 24.0` from `requirements.txt`, `pip check` clean, all imports working, normalizer tests passing, IndicXlit Hindi and Tamil transliteration working, `eval_testset.py --validate-only` passing. Not tested here: the cu121 GPU build, a full end-to-end run with the tagger model (its weights were not in the package), and the Hugging Face models (the test machine could not reach huggingface.co).

### Before you start

- **Internet on the first run.** IndicXlit downloads about 0.8 GB of model files from GitHub. The G2P model downloads from Hugging Face. Both are cached afterwards, inside `.venv`. A machine without internet needs these copied in beforehand.
- **Disk space.** Several GB free: the environment plus the downloaded models.
- **Git LFS.** The tagger model is in the repository through Git LFS. Install `git-lfs` before cloning (step 2). The default run (`--mode tagger`) needs the model.

### Which platform?

- **Linux (Ubuntu 22.04):** follow [Linux](#linux-ubuntu-2204).
- **Windows 10/11:** fairseq does not install on native Windows. Install Ubuntu through WSL2, then follow [Linux](#linux-ubuntu-2204) inside it. See [Windows](#windows-via-wsl2).
- **macOS:** follow [macOS](#macos-not-tested-by-us-yet). It has not been tested by us.

---

## Windows (via WSL2)

**1. Install Ubuntu in WSL2.** Open **PowerShell as administrator** and run:

```powershell
wsl --install -d Ubuntu-22.04
```

Restart when asked. Open the **Ubuntu 22.04** app from the Start menu and create a Linux user when it asks.

**2. Check the GPU (optional).** The NVIDIA driver is installed on Windows only, not inside WSL. Inside Ubuntu, run `nvidia-smi`. If it prints a table, the GPU is visible to WSL. If it does not, the pipeline still runs on the CPU.

**3. Keep the code inside Linux.** Clone the repository from inside Ubuntu (step 2 of the Linux section) into your Linux home folder (`~`), not into `/mnt/c/...`. It is much faster. If you were given a zip instead, copy it from Windows. First find your Windows user name (the folder names under `/mnt/c/Users/` are the Windows accounts):

```bash
ls /mnt/c/Users/
```

Then copy the zip, replacing `YourWindowsName` with one of the names listed (for example `shivn`). Type the name itself, without `<` `>`:

```bash
cp /mnt/c/Users/YourWindowsName/Downloads/part3_pipeline.zip ~/
```

If the zip is somewhere else, point the path at it. `ls /mnt/c/Users/YourWindowsName/Downloads/` shows what is there.

Then follow the [Linux](#linux-ubuntu-2204) steps from step 1, inside Ubuntu.

---

## Linux (Ubuntu 22.04)

Every command below is run in a terminal. Each command is one step.

### 1. System packages (once)

```bash
sudo apt update
sudo apt install -y python3.10 python3.10-venv python3.10-dev build-essential git unzip
python3.10 --version
```

The last line should print `Python 3.10.x`. `build-essential` and `python3.10-dev` are needed because fairseq compiles some code during install.

*Ubuntu 24.04 ships Python 3.12, which this pipeline does not support. Install 3.10 from the deadsnakes PPA first:*

```bash
sudo apt install -y software-properties-common
sudo add-apt-repository -y ppa:deadsnakes/ppa
sudo apt update
sudo apt install -y python3.10 python3.10-venv python3.10-dev
```

### 2. Get the code

The tagger model is stored in the repository with Git LFS, so cloning needs Git LFS installed first. Install it once:

```bash
sudo apt install -y git-lfs
git lfs install
```

Then clone the repository and go into the `part3_pipeline` folder:

```bash
git clone <repository-url>
cd <repository-folder>/part3_pipeline
git lfs pull
```

Replace `<repository-url>` with the GitHub address and `<repository-folder>` with the name the clone creates. `git lfs pull` downloads the model (a large file, so it takes a while). Without it you get a small text placeholder instead of the model, and step 7 will fail its checksum.

### 3. Create the virtual environment and set pip

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install "pip==24.0"
```

**Why pip 24.0?** pip 24.1 and later refuse `omegaconf==2.0.6`, a dependency of fairseq, because its metadata is malformed. With pip 24.0 the install works. This is the only reason for the downgrade.

### 4. Install PyTorch 2.5.1 with torchaudio

Choose one line.

**NVIDIA GPU** (CUDA 12.1 build):

```bash
python -m pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
```

**CPU only:**

```bash
python -m pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu
```

Both packages must come from the same index with the same version. Mixing them causes import errors (see [Troubleshooting](#troubleshooting)).

### 5. Install everything else

```bash
python -m pip install -r requirements.txt
python -m pip check
```

`pip check` should print `No broken requirements found.` The install builds fairseq from source, which takes a few minutes. A deprecation warning about `omegaconf` is expected and harmless.

### 6. Check the installation

```bash
python -c "import torch, torchaudio, fairseq, transformers; from ai4bharat.transliteration import XlitEngine; print('torch', torch.__version__, '| torchaudio', torchaudio.__version__, '| CUDA:', torch.cuda.is_available())"
python -X utf8 tests/test_normalizer.py
```

- With the GPU build, the first line prints `CUDA: True` and a `+cu121` version.
- With the CPU build, it prints `CUDA: False` and a `+cpu` version. Both are fine.
- The test script prints four lines, each starting with `PASS`.

### 7. Check the tagger model

The model is already in the repository (`tagger_model_round002/`), downloaded by `git lfs pull` in step 2. Check that it is the right file:

```bash
sha256sum tagger_model_round002/model.safetensors
```

The checksum must be:

```
02c0ee90f0e944c832659956aec49f5d8685300ed4b8ee42a0c04c485789bb22
```

A different checksum means a different checkpoint. Results will not match the reference.

### 8. Run the frontend

```bash
python -X utf8 usage.py --mode tagger --tagger tagger_model_round002 \
    --replies answers/answers/replies.csv --out outputs/E3_frontend.json
```

This writes three files into `outputs/`:

| File | Contents |
|---|---|
| `E3_frontend.json` | `{reply_id: text}`: the text for the voice |
| `E3_frontend.trace.json` | every word's label and the route it took |
| `E3_frontend.manifest.json` | SHA-256 of the code, the input and the model, plus timings |

The run stops with an error if any output is empty or still contains a digit.

### 9. Check against the test set

```bash
python -X utf8 tagger/eval_testset.py --source eval/homograph_testset_source.txt \
    --taggers tagger_model_round002 --out eval/testset_eval.json
```

Expected for this checkpoint:

- ambiguous words seen in training: about 95% correct (the untrained starting model gets about 85.5%)
- ambiguous words never seen in training: about 62%
- names labelled NAME: 0% (names are not trained yet)

Matching numbers mean the model and the code are wired correctly.

**Without the tagger model**, you can still check that the test set itself is valid. This needs no model at all:

```bash
python -X utf8 tagger/eval_testset.py --source eval/homograph_testset_source.txt --validate-only
```

It should report 141 replies, `annotation problems: none`.

**Every new terminal:** `cd part3_pipeline` and `source .venv/bin/activate`.

---

## macOS (not tested by us yet)

The steps are the same as Linux. macOS has no CUDA, so the pipeline runs on the CPU. We have not built this on macOS, so treat it as best effort. If fairseq fails to build, use the Linux or WSL route.

```bash
xcode-select --install                       # compiler tools, if not already installed
brew install python@3.10
cd part3_pipeline
$(brew --prefix python@3.10)/bin/python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install "pip==24.0"
python -m pip install torch==2.5.1 torchaudio==2.5.1      # macOS wheels come from PyPI; no --index-url
python -m pip install -r requirements.txt
python -m pip check
python -X utf8 tests/test_normalizer.py
```

Then do [step 7](#7-add-the-tagger-model) onwards from the Linux section.

---

## What each command does

| Command | What it does | Needs |
|---|---|---|
| `python -X utf8 tests/test_normalizer.py` | normalizer regression tests | nothing (pure Python) |
| `python -X utf8 usage.py --mode tagger ...` | the full frontend (default) | tagger folder, G2P model, IndicXlit |
| `python -X utf8 tagger/eval_testset.py ... --taggers ...` | scores the tagger on the test set | tagger folder |
| `python -X utf8 tagger/eval_testset.py ... --validate-only` | checks the test set's annotations | nothing |
| `python -X utf8 check_scripts.py --outputs outputs/E3_frontend.json --replies answers/answers/replies.csv` | checks every output is in one script (Devanagari for hi-en, Tamil for ta-en), with no Latin letters or digits. Exit code 0 = all pass | nothing (run after `usage.py`) |
| `python -X utf8 usage.py --mode lid ...` | comparison run E1 (pretrained LID instead of tagger) | Hugging Face LID model |

`-X utf8` is needed on Windows to print Hindi and Tamil correctly. It is harmless on Linux and macOS, so keep it.

From Python:

```python
from usage import Frontend
fe = Frontend(mode="tagger", tagger_dir="tagger_model_round002")
text, lang_pair, trace = fe.convert("Aarav ji, aapka ₹2.5 lakh ka loan approve ho gaya hai.", "hi-en")
```

Run `usage.py --help` for every option.

---

## Models and downloads

| Model or asset | Source | Used by | Downloaded |
|---|---|---|---|
| Word tagger (`tagger_model_round002`) | team zip, local folder | `--mode tagger` | you place it |
| IndicXlit Hindi and Tamil | GitHub release `IndicXlit v1.0` (via `ai4bharat-transliteration`) | all modes | first run, about 0.8 GB, inside `.venv` |
| G2P: `google/byt5-small` tokenizer, `charsiu/g2p_multilingual_byT5_tiny_16_layers_100` | Hugging Face | English words, all modes | first run |
| LID: `PhysicsWallahAI/muril-hinglish-lid` | Hugging Face | `--mode lid` only | first run |

Frontend Hugging Face model revisions are pinned in `pipeline.py` (`REVISIONS`). The Part 2 Svara voice and SNAC codec revisions are pinned in `inference.py` and exposed by the Part 3 run commands; synthesis manifests record both. Deleting `.venv` deletes the IndicXlit cache, and the next run downloads it again.

---

## Files

| File | What it does |
|---|---|
| `pipeline.py` | normalizer, tagger loading (`tag_words`), transliteration, G2P, IPA → script. All model revisions are pinned |
| `usage.py` | the frontend: `Frontend` class and command line |
| `reading_lexicon.py` | fixed readings: letter names, number words, lakh and crore, months, common agent words |
| `homonyms.csv` | ambiguous words and their Hindi spellings |
| `requirements.txt` | Unified environment: pinned frontend dependencies plus speech synthesis packages |
| `tests/test_normalizer.py` | normalizer tests, no models |
| `check_scripts.py` | checks each output is in one script, with no Latin letters or digits |
| `tagger/eval_testset.py` | scores the tagger on the test set |
| `eval/homograph_testset_source.txt` | the test set (141 replies) |
| `answers/answers/replies.csv` | sample replies to run |
| `INTEGRATION.md` | how the frontend connects to the voice system (design notes) |

---

## Troubleshooting

**`Could not find a version that satisfies the requirement omegaconf==2.0.6` or `Invalid requirement`.** pip is too new. Run `python -m pip install "pip==24.0"`, then repeat step 5.

**`OSError: libcudart.so.13` or `undefined symbol` when importing torchaudio.** torchaudio does not match torch. Reinstall it from the same index as torch:

```bash
python -m pip install torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121 --force-reinstall --no-deps
```

(Use `.../whl/cpu` on a CPU-only machine.)

**`fairseq` fails to build.** On Linux, install `build-essential` and `python3.10-dev` (step 1). On macOS, run `xcode-select --install`. Check that the Python is 3.10 (`python --version`).

**`CUDA: False` on a machine with a GPU.** The CPU build was installed, or the driver is too old. Check `nvidia-smi` shows CUDA 12.1 or higher, then reinstall torch with the `cu121` index (step 4).

**`--tagger directory not found`, or `sha256sum` shows a different value.** The model is missing or is a Git LFS placeholder. Install `git-lfs`, run `git lfs install` and `git lfs pull` inside the repository, then repeat step 7.

**`ERROR: Unable to download model from https://github.com/...`.** The first run could not reach GitHub. Check the internet connection. The IndicXlit files can also be copied from a working machine into the same location inside `.venv`.

**`ModuleNotFoundError` for `torch`, `usage`, or `pipeline`.** The virtual environment is not active. Run `source .venv/bin/activate` from `part3_pipeline/`.

**Hindi or Tamil appears as `?` or boxes, or a Unicode error on Windows.** Run with `python -X utf8`.

**`AssertionError: empty outputs` or `digits left in outputs`.** The input has a construct the normalizer does not cover. Note the reply ID and send it to the team. Do not edit the output by hand.

---

## Reproducibility

- Frontend packages, including indirect dependencies, are pinned in `requirements.txt`. Speech synthesis extras (`snac`, `peft`, `librosa`, `noisereduce`, `soundfile`, and `accelerate`) remain unpinned pending capture of the exact generation environment. Install `torch 2.5.1` and `torchaudio 2.5.1` from the machine-appropriate PyTorch index; both are listed in the same file and must come from that index. `fairseq` is pinned to `0.12.2`.
- Frontend models are pinned in `pipeline.py`; the Svara voice and SNAC codec are pinned in `inference.py`. The tagger is a local folder; check its SHA-256 (step 7).
- Each run writes a manifest with the SHA-256 of the code, the input, the tagger and the output. Compare manifests to confirm two runs used the same code and model.
- Results can differ slightly between a GPU and a CPU, and between two GPU models, because of floating-point differences. Compare outputs from the same kind of hardware when checking for changes.

## Known limits

- The word tagger has not learned names yet, so names are never labelled NAME. Hindi-English names often come out as HINDI, which is read with Devanagari transliteration (acceptable).
- Ambiguous words that were not in training (for example *par* in "at par") are mostly read as Hindi.
- The Tamil spellings in `reading_lexicon.py` have not been checked by a native speaker.
- `tagger/train_tagger.py` is mentioned in the code but is not in this folder. This package is for running the frontend, not training the tagger.
