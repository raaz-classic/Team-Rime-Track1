# svara-eval

Evaluates a Svara TTS model. For every sentence in a text file it:

1. synthesizes speech in the voice of a reference recording (voice cloning),
2. transcribes the generated audio with an ASR model and computes the **CER**
   (character error rate) against the input sentence,
3. computes **speaker similarity** between the generated audio and the reference
   with WavLM (cosine similarity of speaker embeddings, 1.0 = identical).

Supported evaluation languages: **English, Hindi, Tamil** (ASR: Whisper large-v3) and
**Maithili** (ASR: AI4Bharat IndicConformer).

---

## Requirements

| | |
|---|---|
| OS | Linux (tested on Ubuntu with Python 3.10) |
| GPU | NVIDIA GPU with ≥ 16 GB memory recommended (tested on RTX A4000 16 GB). CPU works but is very slow. |
| Disk | ~25 GB: 8.8 GB model weights, ~10 GB Hugging Face cache, conda envs |
| Software | `git`, `git-lfs`, `conda` (Miniconda/Miniforge), `ffmpeg` |

The code runs in **three separate conda environments**, because their dependencies
conflict:

| Env | Used for | Key packages |
|---|---|---|
| `tts` | main script: TTS, Whisper, WavLM, IndicLID | torch, transformers, peft, snac, fasttext |
| `asr_indicconformer` | Maithili ASR (called as a subprocess) | NeMo (AI4Bharat fork) |
| `indic_tn` | text normalization, `--normalize` (subprocess) | pynini / openfst |

You only ever activate `tts`; the script finds the other two by name.

---

## Setup (step by step)

All commands below are run from `part_2/svara-eval` unless stated otherwise.

### Step 1: Clone the repository with its submodules

```bash
git lfs install                      # once per machine; reference audio is stored in LFS
git clone --recurse-submodules https://github.com/purves930-wq/Team-Rime-Track1.git
cd Team-Rime-Track1
git checkout feature/part-2-tts      # until this branch is merged into main
git submodule update --init --recursive
cd part_2/svara-eval
```

### Step 2: Prepare the third-party code

```bash
bash scripts/setup_third_party.sh
```

This fetches the pinned versions of NeMo, IndicLID and indic-text-normalization
(git submodules), applies the local IndicLID fix from `patches/`, and links IndicLID
to its model folder. Safe to re-run.

### Step 3: Create the three conda environments

```bash
conda env create -f envs/tts.full.yml
conda env create -f envs/asr_indicconformer.full.yml   # installs NeMo from third_party/NeMo
conda env create -f envs/indic_tn.full.yml
```

These files are exact snapshots of the working environments (`envs/*.freeze.txt`
are the matching `pip freeze` lists). PyTorch in them is built for **CUDA 13.0**.
If your NVIDIA driver is older, install a matching PyTorch build into the `tts` and
`asr_indicconformer` envs afterwards (see https://pytorch.org/get-started/locally/).

### Step 4: Download the model weights

```bash
conda activate tts
python scripts/setup_models.py
```

This downloads the weights (8.8 GB) from the team Google Drive folder into `models/`,
checks every file against `scripts/models.sha256`, and skips files that are already
correct, so you can re-run it after an interrupted download.

If the download fails (Google limits downloads of large files per day), download the
Drive folder in a browser instead, unzip it, and run:

```bash
python scripts/setup_models.py --from-dir ~/Downloads/models
```

To check the weights without changing anything: `python scripts/setup_models.py --verify-only`.

Resulting layout:

```
models/
├── indiclid/indiclid-ftn/model_baseline_roman.bin
├── indiclid/indiclid-ftr/model_baseline_roman.bin
├── indiclid/indiclid-bert/basline_nn_simple.pt
├── indicconformer_stt_mai_hybrid_rnnt_large.nemo
└── svara_checkpoints/after_004000/        fine-tuned Svara model
```

The remaining models (`kenpath/svara-tts-v1`, `hubertsiuzdak/snac_24khz`,
`openai/whisper-large-v3`, `microsoft/wavlm-base-plus-sv`) download automatically
from Hugging Face on the first run (~10 GB, cached in `~/.cache/huggingface`).

### Step 5: Check the setup

```bash
conda activate tts
python scripts/check_setup.py --model-path models/svara_checkpoints/after_004000
```

Every line should read `[OK  ]`; `[WARN]` lines are optional items. The last line
says `All required checks passed.` A `[FAIL]` line names what is missing.

---

## Usage

### Run an evaluation

```bash
conda activate tts
bash scripts/run_eval.sh \
  --text-file data/sentences/hindi_10.txt \
  --reference-audio data/speakers/ref_spk_hindi.wav \
  --language Hindi
```

More examples:

```bash
# English
bash scripts/run_eval.sh --text-file data/sentences/english.txt \
  --reference-audio data/speakers/spk2_en.wav --language English

# Tamil
bash scripts/run_eval.sh --text-file data/sentences/tamil_10.txt \
  --reference-audio data/speakers/ref_spk_tamil.wav --language Tamil

# Maithili, with number/symbol normalization before synthesis
bash scripts/run_eval.sh --text-file data/sentences/maithili.txt \
  --reference-audio data/speakers/ref_spk_hindi.wav --language Maithili --normalize

# Mixed-language file: omit --language, each line is detected separately
bash scripts/run_eval.sh --text-file data/sentences/mixedcode.txt \
  --reference-audio data/speakers/ref_spk_hindi.wav

# Evaluate a different model or adapter, into a named output folder
MODEL_PATH=/path/to/model_or_lora_adapter OUTPUT_DIR=output/my_run \
  bash scripts/run_eval.sh --text-file ... --reference-audio ...
```

`run_eval.sh` runs a quick setup check, then
`src/svara_eval/evaluate_tts_cer_similarity.py`. Any flag below is passed through.

### Input text file

One sentence per line (UTF-8). Empty lines are skipped. A line may be a quoted
CSV field (`"text, with commas"`). Example files are in `data/sentences/`.

### Options

| Variable / flag | Default | Meaning |
|---|---|---|
| `MODEL_PATH` (env var) | `models/svara_checkpoints/after_004000` | Full model folder, or a LoRA adapter folder (has `adapter_config.json`; applied on top of `--base-model`) |
| `OUTPUT_DIR` (env var) | `output/run_<timestamp>` | Where audio and scores are written |
| `--text-file` | required | Sentences to synthesize |
| `--reference-audio` | required | Voice to clone (wav/mp3; first 6 s are used) |
| `--language` | auto-detect | `English`, `Hindi`, `Tamil` or `Maithili` for scoring. Omit it to detect per line |
| `--reference-transcript` | auto (ASR) | Transcript of the reference audio. If omitted, it is transcribed automatically |
| `--normalize` | off | Expand numbers, dates, symbols into words before synthesis (Indic TN) |
| `--gender` | `Female` | Voice gender prompt |
| `--temperature` / `--top-p` | `0.7` / `0.95` | Sampling settings |
| `--max-retries` | `2` | Regenerate outputs that are too short or repetitive |
| `--seed` | `2026` | Base seed (results are reproducible for the same seed) |
| `--device` | auto | `cuda`, `cpu` or `mps` |

Full list: `python src/svara_eval/evaluate_tts_cer_similarity.py --help`.

### Output

```
<OUTPUT_DIR>/
├── audio/<language>/0001.wav ...   generated speech, 24 kHz
├── sentence_scores.csv             one row per sentence
└── summary.csv                     one row for the whole run
```

- `sentence_scores.csv`: `sentence`, `hypothesis` (ASR transcript), `character_errors`,
  `cer`, `wavlm_similarity`, `audio_path`.
- `summary.csv`: `corpus_cer` (total errors / total characters),
  `average_sentence_cer`, `average_wavlm_similarity`.

Lower CER is better; higher similarity is better.

**Note on `--normalize`:** CER is computed against the sentence as written in the text
file, not the normalized text. If a sentence contains digits (e.g. "25"), the model
says the words ("पच्चीस") and CER counts that as errors. For a fair CER, write
numbers as words in the text file or compare runs with the same setting.

---

## Configuration

All paths are resolved in `src/svara_eval/eval_config.py`: an environment variable
wins, otherwise the default inside this folder is used. To override anything, copy
`.env.example` to `.env` and edit it; `run_eval.sh` loads it automatically. Typical
reasons:

- your conda envs have other names → `SVARA_ASR_ENV=...`, `SVARA_TN_ENV=...`
- conda is installed somewhere unusual → `SVARA_ASR_PYTHON=/path/to/python`, `SVARA_TN_PYTHON=...`
- a Hugging Face repo needs a login → `HF_TOKEN=...`

---

## Folder layout

```
src/svara_eval/
  evaluate_tts_cer_similarity.py   main script
  svara_tts_inference.py           Svara model loading, voice cloning, ASR routing
  wavlm_speaker_similarity.py      speaker embeddings
  indic_tn_normalizer.py           bridge to the indic_tn env
  asr/inference_maithili.py        IndicConformer runner (asr_indicconformer env)
  eval_config.py                   all paths and env-var overrides
scripts/
  setup_third_party.sh             Step 2
  setup_models.py, models.sha256   Step 4
  check_setup.py                   Step 5
  run_eval.sh                      run an evaluation
third_party/                       pinned git submodules
  NeMo/                            AI4Bharat/NeMo @ 8dce88cf8 (branch nemo-v2)
  IndicLID/                        AI4Bharat/IndicLID @ e4bfe42 (+ patches/)
  indic-text-normalization/        Kenpath/indic-text-normalization @ 00bc016
patches/                           local fixes applied on top of submodules
envs/                              conda env files
models/                            weights (not in git, Step 4)
data/sentences/, data/speakers/    example inputs
output/                            results (not in git)
```

---

## Troubleshooting

- **`Download failed ... status code 401/403`** in Step 4: the Drive folder must be
  shared as "Anyone with the link". **`Too many users have viewed or downloaded`**: the
  daily quota was hit; re-run later or use `--from-dir` (see Step 4).
  **Network errors** (`Network is unreachable`, timeouts): re-run the same command; it
  resumes and skips finished files. Downloads use IPv4 only by default, because the
  Google download servers often resolve to IPv6 first, which fails on networks without
  IPv6. Pass `--allow-ipv6` to turn that off.
- **`CUDA unknown error`** although `nvidia-smi` works: a driver problem on the machine
  (often fixed by a reboot). To run on CPU meanwhile:
  `CUDA_VISIBLE_DEVICES="" bash scripts/run_eval.sh ... --device cpu`. The empty
  `CUDA_VISIBLE_DEVICES` is required: the Maithili ASR step otherwise still tries CUDA.
- **`[FAIL] ASR env ...` / `[FAIL] TN env ...`** in `check_setup.py`: the
  `asr_indicconformer` / `indic_tn` env was not found. Create it (Step 3) or set its path
  in `.env`.
- **`cannot import name 'NeptuneLogger'`** when importing NeMo by hand: expected;
  `asr/inference_maithili.py` adds compatibility stubs before importing NeMo.
- **Reference `.wav` files are tiny text files**: Git LFS was not installed before
  cloning. Run `git lfs install && git lfs pull`.
