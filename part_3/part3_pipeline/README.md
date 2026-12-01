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

**Tested here:** x86-64 Linux, Python 3.10.20, torch 2.5.1 and torchaudio 2.5.1 (from PyPI, because the PyTorch index was not reachable from the test machine). Installed with plain `pip 24.0` from the pinned frontend list (now the first part of `requirements.txt`), `pip check` clean, all imports working, normalizer tests passing, IndicXlit Hindi and Tamil transliteration working, `eval_testset.py --validate-only` passing. Not tested here: the cu121 GPU build, a full end-to-end run with the tagger model (its weights were not in the package), and the Hugging Face models (the test machine could not reach huggingface.co).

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

**Without Git LFS:** download the model folder from the link below and unzip it inside `part3_pipeline/`, so the weights are at `part3_pipeline/tagger_model_round002/model.safetensors`.

**Model weights download:** [tagger_model_round002.zip](https://drive.google.com/file/d/14aiJkXy4qbcz6OOLUrf5-E3EoUyKdHez/view?usp=sharing) (Google Drive, 957 MB)

The weights must match the SHA-256 in [Model checkpoints and SHA-256 hashes](#model-checkpoints-and-sha-256-hashes) (`model.safetensors`: `02c0ee90f0e944c832659956aec49f5d8685300ed4b8ee42a0c04c485789bb22`).

**Git LFS quota:** GitHub's free plan gives 1 GB of LFS storage and 1 GB of LFS download per month. The 904 MB model fills most of that, so a few clones can use up the month's download. If `git lfs pull` fails with a quota error, use the download link above instead.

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

The model is already in the repository (`tagger_model_round002/`), downloaded by `git lfs pull` in step 2 (or unzipped from the download link). Check that it is the right file:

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

Then do [step 7](#7-check-the-tagger-model) onwards from the Linux section.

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
| `python -X utf8 usage.py --mode lid_qwen ...` | comparison run E2 (adds Qwen 7B for ambiguous words) | Qwen 7B (about 9 GB GPU), `accelerate`, `bitsandbytes` (not installed by default) |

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
| Word tagger (`tagger_model_round002`) | included in this folder (Git LFS), or the download link in step 2 | `--mode tagger` | already present |
| IndicXlit Hindi and Tamil | GitHub release `IndicXlit v1.0` (via `ai4bharat-transliteration`) | all modes | first run, about 0.8 GB, inside `.venv` |
| G2P: `google/byt5-small` tokenizer, `charsiu/g2p_multilingual_byT5_tiny_16_layers_100` | Hugging Face | English words, all modes | first run |
| LID: `PhysicsWallahAI/muril-hinglish-lid` | Hugging Face | `--mode lid` only | first run |
| `Qwen/Qwen2.5-7B-Instruct` | Hugging Face | `--mode lid_qwen` only | first run |

Every Hugging Face model is pinned to a commit in `pipeline.py` (`REVISIONS`), so a new upload cannot change results. Deleting `.venv` deletes the IndicXlit cache, and the next run downloads it again.

---

## Files

| File | What it does |
|---|---|
| `pipeline.py` | normalizer, tagger loading (`tag_words`), transliteration, G2P, IPA → script. All model revisions are pinned |
| `usage.py` | the frontend: `Frontend` class and command line |
| `reading_lexicon.py` | fixed readings: letter names, number words, lakh and crore, months, common agent words |
| `homonyms.csv` | ambiguous words and their Hindi spellings |
| `requirements.txt` | every Python package for the frontend, training and speech synthesis. The frontend packages are fully pinned; the synthesis packages (`snac`, `peft`, `librosa`, `noisereduce`, `soundfile`, `accelerate`) are not pinned yet |
| `tests/test_normalizer.py` | normalizer tests, no models |
| `check_scripts.py` | checks each output is in one script, with no Latin letters or digits |
| `tagger/eval_testset.py` | scores the tagger on the test set |
| `eval/homograph_testset_source.txt` | the test set (141 replies) |
| `tagger/eval_replies.py`, `eval/replies_word_gold_EVAL_ONLY.csv` | E1 vs E3 on the 100 mid-term replies (word-level "no regression" check) |
| `answers/answers/replies.csv` | sample replies to run (our mid-term test set) |
| `tagger/train_rounds.py` | trains the tagger: import → splits → train → evaluate (see [How the tagger was trained](#how-the-tagger-was-trained-reproducibility)) |
| `tagger/import_dataset.py`, `tagger/build_splits.py`, `tagger/train_tagger.py`, `tagger/eval_tagger.py` | the steps `train_rounds.py` runs |
| `muril_training_data/batch_001_training_ready.csv` … `batch_013_training_ready.csv` | the training data (13 batches) |
| `baseline/appendix_c_prompt.txt` | the frozen Part 3 baseline prompt (Appendix C), exactly as sent to Sarvam-M |
| `baseline/Rime_Part3_SarvamM_Baseline_Evaluation.ipynb` | runs the baseline: Sarvam-M at the pinned revision, 4-bit, greedy, Appendix C prompt |
| `CHECKSUMS.sha256` | SHA-256 of every file in this folder (`sha256sum -c CHECKSUMS.sha256`) |
| `NOTICE.md` | third-party models and their licences |
| `synthesize_part3.py`, `inference.py` | speech synthesis with the Part 2 Svara voice (see [Speech synthesis](#speech-synthesis-part-3-audio)) |
| `.gitignore`, `.gitattributes` | keep environments and outputs out of git; send `*.safetensors` through Git LFS |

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

## Speech synthesis (Part 3 audio)

`synthesize_part3.py` turns frontend text into audio with the Part 2 Svara voice clone (`inference.py`). The
**same script and settings** synthesize the baseline's Sarvam-M text, so the voice is identical in the comparison.

```bash
# synthesis packages are already installed by requirements.txt (step 5)
export HF_TOKEN=...            # the Svara model repository is private
python -X utf8 synthesize_part3.py --input outputs/E3_frontend.json \
    --reference speaker.wav --out outputs/E3_audio --expect 50
python -X utf8 synthesize_part3.py --input baseline_outputs.csv --id-col reply_id --text-col sarvam_output \
    --reference speaker.wav --out outputs/baseline_audio --expect 50
```

* `--reference` is the enrolment recording of the Part 3 speaker selected by the seed (Appendix A).
* Seeds come from SHA-256(`1234|reply_id|chunk|attempt`); temperature 0.7, top_p 0.95, repetition penalty 1.2.
* `max_new_tokens` is set from the text length. Long replies are split only at sentence or comma boundaries.
* A chunk is retried (at most 3 times) by a fixed rule if its duration does not fit the text or it hits the
  token cap. No output is chosen by hand, and every reply always gets exactly one wav.
* Each run writes `status.csv` (duration, expected duration, status, time to first audio per reply),
  `generation_log.json` and `manifest.json` (SHA-256 of the input, the reference, `inference.py` and every wav).
* `inference.py` reads the optional text-normalisation and ASR environments from `RIME_TN_PYTHON` and
  `RIME_ASR_PYTHON`. `synthesize_part3.py` uses neither.

---

## Reproducibility

- Every frontend package is pinned in `requirements.txt`, including the indirect dependencies (the synthesis packages at its end are not pinned yet). The two pins that matter most are `torch 2.5.1` / `torchaudio 2.5.1` and `fairseq 0.12.2`.
- Every Hugging Face model is pinned to a commit in `pipeline.py`. The tagger is a local folder; check its SHA-256 (step 7).
- Each run writes a manifest with the SHA-256 of the code, the input, the tagger and the output. Compare manifests to confirm two runs used the same code and model.
- Results can differ slightly between a GPU and a CPU, and between two GPU models, because of floating-point differences. Compare outputs from the same kind of hardware when checking for changes.

## Headline result: one command

```bash
python -X utf8 tagger/eval_testset.py --source eval/homograph_testset_source.txt \
    --taggers tagger_model_round002 --out eval/testset_eval.json
```

It scores the pretrained starting model (E1) and the trained tagger (E3) on the same 141 test replies.
Results for this checkpoint (95% bootstrap confidence intervals over replies, 1,000 SHA-256 draws, seed 42):

| Test group | Scored words | E1 pretrained | E3 trained tagger |
|---|---|---|---|
| Ambiguous words seen in training, both senses | 83 | 85.5% [77–93] | **95.2% [90–99]** |
| — English sense | 37 | 78.4% [65–92] | 94.6% [86–100] |
| — Hindi sense | 46 | 91.3% [83–98] | 95.7% [89–100] |
| Ambiguous words held out of training (*gala, lab, mad, man*) | 14 | 78.6% [57–100] | 85.7% [64–100] |
| Ambiguous words never in the training word list | 26 | 65.4% [46–85] | 61.5% [42–81] |
| Names labelled NAME | 52 | 0% | 0% |


---

## Model checkpoints and SHA-256 hashes

Verify every file in this package, including the model, with:

```bash
sha256sum -c CHECKSUMS.sha256
```

### Trained word tagger (our Part 3 learned component)

`tagger_model_round002/`: MuRIL token classifier, 237M parameters, labels ENGLISH / HINDI / NAME.

| File | SHA-256 |
|---|---|
| `model.safetensors` (947,895,116 bytes) | `02c0ee90f0e944c832659956aec49f5d8685300ed4b8ee42a0c04c485789bb22` |
| `config.json` | `36e331324c51863f0eb5996bb9519369c7c380f185eae9bb735ba3f32ee86c9b` |
| `tokenizer.json` | `bc139644bd17e10c6840ea18bb5af85491725e1026d6ef4c7e11724111afed1e` |
| `tokenizer_config.json` | `2a5f7f67fbfb791996a497ee68558d694f922e04f3bde9ff2f964bf89c5160bb` |
| `special_tokens_map.json` | `5d5b662e421ea9fac075174bb0688ee0d9431699900b90662acd44b2a350503a` |
| `vocab.txt` | `b96cc938b4009d063a605930cb82aef2c91ee52a94e94e6fcb78510d4ee5310b` |
| `training_metadata.json` | `888040f7fa4ba1e91cbb8d57a2ac7e51103313e5b2af7e4d81583050ebf0a328` |

`training_metadata.json` holds the full training record. Its absolute server paths were made relative for
this package; nothing else in it was changed.

### Pinned third-party models

Each is loaded at the exact Hugging Face commit below (`REVISIONS` in `pipeline.py`). Weight hashes are the
SHA-256 published by Hugging Face for that commit.

| Model | Role | Commit | Weights SHA-256 |
|---|---|---|---|
| `PhysicsWallahAI/muril-hinglish-lid` | starting checkpoint of the tagger; E1 comparison | `78c7329b9e6b713a6399d05e9cf13d7cff9c7a82` | `model.safetensors` `bd91ef7dd8762585871986cb6a3116ee97688ca1a01cfd37a503ac6101ab790d` (also verified on the training machine) |
| `charsiu/g2p_multilingual_byT5_tiny_16_layers_100` | English G2P | `0586e9cb4632aa3909ec9e00539064af70c1a6b2` | `pytorch_model.bin` `1fdf8971dd0386d1d4a0da95d538a7cce1477cf2754587f818e5ba039a7cf130` |
| `google/byt5-small` | G2P tokenizer (weights not used) | `68377bdc18a2ffec8a0533fef03b1c513a4dd49d` | `pytorch_model.bin` `5c5aaf56299d6f2d4eaadad550a40765198828ead4d74f0a15f91cbe0961931a` |
| `Qwen/Qwen2.5-7B-Instruct` | E2 comparison only (`--mode lid_qwen`) | `a09a35458c702b33eeacc393d103063234e8bc28` | shards 1–4: `a1333e6293854747c481288ea83b348226af178dd565c49b6f9495ba1966aba7`, `f5d25a2772cb825164a2a2c0fb6d51a87e282abf21e4dd75bc5cfb3cd0ea6185`, `8efdec4c1bc12317ae1a38dc42b595ce777738a64deea3fcb8a0a91381bcdfd5`, `1a72d403cdf0c1ec3cb7f289f17b394a01e64394c2e9b3c0f94dbce3faf879bd` |
| IndicXlit (`ai4bharat-transliteration==1.1.3`) | Hindi and Tamil transliteration | package version 1.1.3 | downloaded on first run; record the hashes with `find .venv -path "*transliteration*" \( -name "*.pt" -o -name "*.zip" \) -exec sha256sum {} \;` |

### Part 3 baseline (Appendix C), for reference

The frozen prompt is `baseline/appendix_c_prompt.txt`: word for word the Appendix C prompt, with a blank line
before `Reply:` exactly as in the notebook that ran it. `{reply}` is replaced by the raw reply. Settings (in
`baseline/Rime_Part3_SarvamM_Baseline_Evaluation.ipynb`): model and tokenizer at the revision below, 4-bit NF4,
the model's own chat template, no system message, thinking off (`enable_thinking=False`), greedy decoding
(`do_sample=False`, one beam, `repetition_penalty=1.0`), at most 1,024 new tokens, special tokens removed.
Two details to note: the tokenizer is loaded with `fix_mistral_regex=True` (a transformers fix for this
tokenizer's pre-tokenization pattern), and leading and trailing whitespace is stripped from the generated text.

| Model | Commit | Weights SHA-256 (10 shards, in order) |
|---|---|---|
| `sarvamai/sarvam-m` (24B, run in 4-bit) | `01534a53c46f2788e392dbb3d994e0fa8f04d3fd` | `c34bbfcb6ab60f38187fbd604f98674aff8ec3b08d72a691dd025ab99db72653`, `b211b82ee00b760bc481d9fa138d7eeaaf5b3069b6cab59e14bbf2d88d1a63e2`, `148cbdbfa1c8a07ff257671d80909048893487100041856025ece16521677153`, `2cd3d2366859d52f5b491c3f44ee44ae87bd1e7a026ef650889bd4309b2f29e1`, `8a1471e38ad93dd7ad2f3562f26968eac5ba3399c7339abd9b27810bd1730e1b`, `469116996fcf9fd612f2e6d1f9dff824d58667ffec3e93013b9ff6ae80a9af3b`, `cbe4bbc16dfa5e680ce95513efe89cc31a2825ecb461955fca523a06d24b8f05`, `1e77ad1e398d8a018892667f8bc7df52a774aeece8c76d37a29793e7ecf63055`, `5f504e49e563e0ebcd57e2757ef8cd23414454ec534b0d6f0967eaa0e81a823b`, `663533c8a69781f86c2079151ac26090c083c88dce1a8bf0bcc3593e3412a1a3` |

### Voice system (Part 2), used by `synthesize_part3.py`

| Model | Commit | Weights SHA-256 |
|---|---|---|
| `InterIIT-RIME/svara_4ksamples_finetuned` (private repository) | `<SVARA COMMIT: fill in>` | `<SVARA WEIGHTS SHA-256: fill in>` |
| `hubertsiuzdak/snac_24khz` (audio codec) | `d73ad176a12188fcf4f360ba3bf2c2fbbe8f58ec` (current `main`) | `pytorch_model.bin` `4b8164cc6606bfa627f1a784734c1e539891518f1191ed9194fe1e3b9b4bff40` |

`inference.py` loads both without a pinned revision, so record the commits used for the final outputs here and in
`freeze.txt`. With `HF_TOKEN` set, `python -c "from huggingface_hub import HfApi; print(HfApi().model_info('InterIIT-RIME/svara_4ksamples_finetuned').sha)"`
prints the Svara commit.

---

## How the tagger was trained (reproducibility)

| Item | Value |
|---|---|
| Starting checkpoint | `PhysicsWallahAI/muril-hinglish-lid` @ `78c7329b9e6b713a6399d05e9cf13d7cff9c7a82`. Its HIN / ENG output rows are copied into a new 3-way head (ENGLISH, HINDI, NAME); the NAME row starts as the mean of the old rows |
| Objective | token classification; each word labelled on its first sub-token; other sub-tokens and non-Latin words ignored; homograph target words weighted 3.0, NAME words 1.5 |
| Hyperparameters | 4 epochs, learning rate 3e-5 (linear decay, 10% warmup), weight decay 0.01, batch size 32, max length 128 tokens, fp16 |
| Seed | 42 (model init, data order, augmentation, splits) |
| Checkpoint selection | lowest validation loss over the 4 epochs |
| Hardware and time | 1 × NVIDIA RTX A4000 16 GB; 76 s training (about 1.4 min for the full round with evaluation); torch 2.5.1+cu121, transformers 4.46.3 |
| Training data | 13 files `batch_001_training_ready.csv` … `batch_013_training_ready.csv`: 3,021 sentences, 61 ambiguous words, about 25 Hindi-sense and 25 English-sense examples each; labels checked by the team |
| Data order | files in batch-number order; sentences de-duplicated by SHA-256 of the sentence; 44 rows dropped because the target word was not present exactly once |
| Splits | by SHA-256(`42|split|<sentence id>`): 80% train / 10% validation / 10% test. Rows containing the held-out words *gala, lab, mad, man* go to `test_unseen` only. Augmentation (train only): lower-casing, dropped punctuation, spelling variants, inserted normalizer-style spans |
| Resulting sizes | train 5,951 (incl. 3,735 augmented), validation 265, test 290, test_unseen 207 |
| Split hashes | train `86003a0407ef7c6f1712e6fac1b6c21cbc96a587fa2d357c38cec479587c8fec`, validation `f4413be9b604543dc01bc689190de2d5d14886e9566e105ea6384e651585edec` |
| Training command | `python -X utf8 tagger/train_rounds.py --batches muril_training_data --work runs`. Writes the model to `runs/round_001/model` and one result line to `runs/rounds.csv`. Needs `accelerate` (installed by `requirements.txt`; the reference run used `accelerate==1.1.1`) |

Training data files (SHA-256):

| File | SHA-256 |
|---|---|
| `batch_001_training_ready.csv` | `8a863ccf5eb72c8ce9ad556d117f326f48973d8a1a8d13f35608f381d792e52b` |
| `batch_002_training_ready.csv` | `0cbf4726f78a612c141c151dc9a7917e083f5927f1bcd1560648e6eb92f1d011` |
| `batch_003_training_ready.csv` | `b3c97c2e762e91737084b704a5cd58a79ff189fec3e5482d4cd5f06412384396` |
| `batch_004_training_ready.csv` | `6df8d72a7cc55388b30b50edd1ae318072281edb139227f4113090e0141f81f9` |
| `batch_005_training_ready.csv` | `ecb2932f7a7274b983870d09eb991082e22ddd9e715d3dafbce64a797f460c2f` |
| `batch_006_training_ready.csv` | `28ae6ef69e52c211f62e7c7ed1149752d37e55c885a1d1a71f6654208667c352` |
| `batch_007_training_ready.csv` | `d092a0e3761db47868b17e943d44acff053a7921c828c13f631e0d4e03991b80` |
| `batch_008_training_ready.csv` | `ddc180ce67de5ff66a82e5b11ed4ed27369f75b650edfc9d202f95fdc18ef4c9` |
| `batch_009_training_ready.csv` | `34c02fea71f49fb46dcf9c3f6e97068866029e71494031318908b47c1e149894` |
| `batch_010_training_ready.csv` | `d638a88f5641bb5ca4481a37acaf7733494ecdf64de2b983224fca47d17cf21c` |
| `batch_011_training_ready.csv` | `4ef6fe5ea065d422fca2c029ac7f514a399354774b25e8bddf6e48d83f8718f6` |
| `batch_012_training_ready.csv` | `b98e0a499e3c6722d0ddfa3a7cdaef1d096beaeb1a50bd8ddb529fc249e92002` |
| `batch_013_training_ready.csv` | `58bfc0a8319bc62012972054fdeff8381458dad50c56c5bd969714fddcaf2dc3` |

### Training data generator

PS Part 3: "Freeze the checkpoint, prompt and inference settings of every LLM that generates your Part 3
training data, and report its size. All model-generated training data for this part must come from open
models." Source: `Batch_Generation_Record.pdf` (generation notebook, cell 6, which wrote `batch_001.csv` …
`batch_013.csv`; earlier cells 1 and 2 were test runs with other settings and produced none of these batches).

| Item | Value |
|---|---|
| Model | `mistralai/Mistral-Small-24B-Instruct-2501` (24B parameters, **Apache-2.0**, open weights, not gated) |
| Commit | `8f4e4ef338fcc155464a42e15580e27a3bc91dd9` |
| Weights SHA-256 (Hugging Face, this commit) | shards 1–10: `75a14c708eea501700a723dc74bc886cf36a1393686a3fb098ee106b160da32f`, `1ff40fbfd9e042b7dab3f3c9442f870a4701f53e394dda769807a160ba40f32a`, `4cc2d059fded71efd2947a414f32053b4ed3fa84383edf97b6d91fd9f04e4235`, `aa0e9acacf161c45ae0d71ca3f7e4ec9ee55dae2153398da52f81ee4f9e1b8d2`, `dafb696763d31a1fda58010b73ecc05c19d395da8ec2c24aa9c41da33f2230d3`, `d9a433b19fd4d6986660a616a0d6fc7d02d9e8c0ab3c9b98940217ee6bd4e053`, `5ac5c7b042491f917016c3e9635583177058f736be5fa315019b959fc3c43b63`, `3c460c5b957ab3ac81f03bb20c0348820225dd9b819fa4487ae733b1e696e573`, `304f66de1aeb55f0b4e1181885e3d15b65b485d5ce5c93b4adcdf7dd2c2d8cc5`, `c4c3bcedc02f4dd7e04c8b0fe1199f4f27de7a37790d1510a8772ffe05093543` |
| Precision and loading | 4-bit NF4 (bitsandbytes), bfloat16 compute, `device_map={"": 0}` |
| Hardware | 1 × NVIDIA L4 (23,034 MiB), Google Colab |
| Sampling | `do_sample=True`, temperature 0.8, top_p 0.95, `max_new_tokens=900` |
| Seed | `20261130 + k*1000 + attempt` (k = token-reading slot index, attempt = retry count) |
| Batching | 10 sentences per call; target 25 sentences per token per reading (Hindi and English); at most 15 calls per token per reading; 5 tokens per batch (10 token-reading slots) |
| Tokens | the 61 rows of `homonyms.csv` with a token of 2 or more letters, 5 per batch: 12 full batches + 1 (13 batches) |
| Generated size | 3,021 sentences in the 13 training-ready batches (about 50 per token) |
| Labels | the generator also tagged every word (HI / EN); these labels were then reviewed and corrected into `batch_NNN_training_ready.csv`, which is what training uses |
| Files written (Drive folder `rime_dataset`) | `batch_001.csv` … `batch_013.csv`; `accepted.jsonl` (every accepted sentence); `raw_generations.jsonl` (every raw model reply, for audit); `state.json` (attempts and rejects per slot, for resume); `manifest.json` (settings, `prompt_sha256`, per-slot counts, rejects) |

Prompt (cell 6). Placeholders: `{n}` = 10, `{token}` = the homonym, `{sense}` = "the Hindi meaning: …"
(`hindi_meaning` column of `homonyms.csv`) or "the English meaning: …" (`english_meaning` column). The example
line is fixed. Full text from notebook cell 6:

```text
Write {n} different short chat messages in Hinglish: mostly Hindi written in Roman letters, with some English words mixed in.
Each message must use the word '{token}' exactly once, in this sense: {sense}.
Vary the topics (payments, office, travel, food, family, shopping, tech support).
After each message, write ' || ' and then the same message with every word tagged: each word followed by /HI if it is Hindi or /EN if it is English.
Example: 1. Mujhe to pata tha ki bus late hogi || Mujhe/HI to/HI pata/HI tha/HI ki/HI bus/EN late/EN hogi/HI
Output a numbered list 1 to {n}, one message per line, nothing else.
```

SHA-256 of this template (UTF-8, lines joined by `\n`, no trailing newline):
`5c4790d848b1e3de4b803f7b134aa6408b36171509865e5110fe5307d2d437eb`
(with one trailing newline: `b962d994050c25456ddc217e571dd65a250ac5150e29e58ce82c01bd65518031`).

**Open items for this record** (from `Batch_Generation_Record.pdf`, section 5):

- `transformers`, `accelerate` and `bitsandbytes` were installed with `pip install -U` and are **not pinned**. Add their versions from the Colab run (`pip freeze` or the run log): `<VERSIONS: fill in>`.
- The run printed the tokenizer warning "incorrect regex pattern … set `fix_mistral_regex=True`". It can change tokenization slightly. It is recorded here; the batches were generated without the flag.
- Check that one of the two prompt hashes above equals `prompt_sha256` in the run's `manifest.json`. If neither does, the prompt was edited after the run, or the notebook hashed a different string (for example with the placeholders filled in); record which.
- Sampling is repeatable with the same seeds on the same setup (L4, same library versions), but not guaranteed bit-exact on other hardware.

---

## Known limits

- The word tagger has not learned names yet, so names are never labelled NAME. Hindi-English names often come out as HINDI, which is read with Devanagari transliteration (acceptable).
- Ambiguous words that were not in training (for example *par* in "at par") are mostly read as Hindi.
- The Tamil spellings in `reading_lexicon.py` have not been checked by a native speaker.
- The speech-synthesis packages at the end of `requirements.txt` are not version-pinned yet (see [Speech synthesis](#speech-synthesis-part-3-audio)).
