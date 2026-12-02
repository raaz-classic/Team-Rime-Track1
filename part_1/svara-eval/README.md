# svara-eval

Evaluates a Svara TTS model. For every sentence in a text file it:

1. synthesizes speech in the voice of a reference recording (voice cloning),
2. transcribes the generated audio with an ASR model and computes the **CER**
   (character error rate) against the input sentence,
3. computes **speaker similarity** between the generated audio and the reference
   with WavLM (cosine similarity of speaker embeddings, 1.0 = identical).

Supported evaluation languages: **English, Hindi, Tamil** (ASR: Whisper large-v3) and
**Maithili** (ASR: AI4Bharat IndicConformer).

A second script, `compare_two_models.py`, runs two models on every sentence in one
text file, detects each sentence's language with IndicLID unless `--language` is
provided, and reports both metrics side by side (see
[Compare two models](#compare-two-models)).

Every model used, with its exact version and SHA-256, is listed in
[`models.freeze.txt`](models.freeze.txt).

---

## Requirements

| | |
|---|---|
| OS | Linux (tested on Ubuntu with Python 3.10) |
| GPU | NVIDIA GPU with ≥ 16 GB memory recommended (tested on RTX A4000 16 GB). CPU works but is very slow. |
| Disk | ~25 GB: 8.8 GB model weights, ~10 GB Hugging Face cache, conda envs (+13 GB for the two comparison checkpoints) |
| Software | `git`, `conda` (Miniconda/Miniforge), `ffmpeg` |

The code runs in **three separate conda environments**, because their dependencies
conflict:

| Env | Used for | Key packages |
|---|---|---|
| `tts` | main scripts: TTS, Whisper, WavLM, IndicLID | torch, transformers, peft, snac, fasttext |
| `asr_indicconformer` | Maithili ASR (called as a subprocess) | NeMo (AI4Bharat fork) |
| `indic_tn` | text normalization, `--normalize` (subprocess) | pynini / openfst |

You only ever activate `tts`; the script finds the other two by name.

---

## Setup (step by step)

All commands below are run from `part_1/svara-eval` unless stated otherwise.

### Step 1: Clone the repository with its submodules

```bash
git clone --recurse-submodules https://github.com/purves930-wq/Team-Rime-Track1.git
cd Team-Rime-Track1
git checkout feature/part-2-tts      # until this branch is merged into main
git submodule update --init --recursive
cd part_1/svara-eval
```

### Step 2: Prepare the third-party code

```bash
bash scripts/setup_third_party.sh
```

This fetches the pinned versions of NeMo, IndicLID and indic-text-normalization
(git submodules), applies the local IndicLID patches from `patches/` (a fix for newer
transformers, and pinning the IndicBERT tokenizer to an exact revision), and links
IndicLID to its model folder. Safe to re-run.

### Step 3: Create the three conda environments

```bash
conda env create -f envs/tts.yml                       # main env, ~8 GB
conda env create -f envs/asr_indicconformer.full.yml   # installs NeMo from third_party/NeMo
conda env create -f envs/indic_tn.full.yml
```

- `envs/tts.yml` installs only what svara-eval needs, pinned in
  `envs/tts.requirements.txt` (tested by creating a fresh env and running an evaluation).
- The other two files are exact snapshots of the working helper envs
  (`envs/*.freeze.txt` are the matching `pip freeze` lists).
- PyTorch is built for **CUDA 13.0**. If your NVIDIA driver is older, install a matching
  PyTorch build into the `tts` and `asr_indicconformer` envs afterwards (see
  https://pytorch.org/get-started/locally/).
- pip unpacks large wheels in `/tmp`. If it fails with `No space left on device`, point
  it to a bigger disk: `TMPDIR=/path/with/space conda env create ...`.

### Step 4: Download the model weights

```bash
conda activate tts
python scripts/setup_models.py
```

This downloads the weights (8.8 GB) from the team Google Drive folder into `models/`
and checks every file against `scripts/models.sha256`. Only files that are missing or
corrupt are downloaded, so you can re-run it after an interrupted download.

To also get the two checkpoints used by `compare_two_models.py` (`merged_model`,
`merged_model_small`, +13 GB, checked against `scripts/models_compare.sha256`):

```bash
python scripts/setup_models.py --with-compare
```

If the download fails (Google limits downloads of large files per day), download the
files by hand instead (next section).

To check the weights without changing anything: `python scripts/setup_models.py --verify-only`.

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

### Step 5: Check the setup

```bash
conda activate tts
python scripts/check_setup.py --model-path models/svara_checkpoints/after_004000
```

Every line should read `[OK  ]`; `[WARN]` lines are optional items. The last line
says `All required checks passed.` A `[FAIL]` line names what is missing.

### Step 6: Add your input data

Input data is not stored in git. Put your files in `data/` (ignored by git):

```
data/
├── sentences/      text files, one sentence per line (see "Input text file" below)
└── speakers/       reference recordings to clone (wav/mp3, a few seconds of clean speech)
```

The commands below use these names as examples; replace them with your own files.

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
CSV field (`"text, with commas"`).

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

## Compare two models

`compare_two_models.py` synthesizes every non-empty line in one text file with
both models in the voice of one reference recording, and scores both with CER
and WavLM similarity. It no longer requires a balanced set or a minimum count
for each language.

Each model runs in one of two modes:

| Mode | Reference transcript | Text normalization | Reference audio cleanup | Leading-space behavior |
|---|---|---|---|---|
| `full` | yes (automatic, or `--reference-transcript`) | yes (`--no-normalize` turns it off) | yes | Two leading spaces; reference clipped to 6 s |
| `pure` | no | no | no | No leading prompt padding; reference is not duration-clipped |

With `--only-model-a`, model A defaults to `pure` mode. This disables
reference transcription, text normalization, reference-audio preprocessing,
the two-space target-text prefix, and six-second reference clipping. The
reference audio is still used for voice cloning. Pass `--mode-a full` to keep
the other `full`-mode preprocessing; automatic transcription and clipping
remain disabled, but an explicitly supplied `--reference-transcript` is used.

Without `--only-model-a`, model A defaults to `full` mode. Model B defaults to
`models/svara_checkpoints/merged_model_small` in `pure` mode (the original comparison).
Get both with `python scripts/setup_models.py --with-compare`.

Input: a UTF-8 text file with one sentence per line. Blank lines are ignored.
Unless `--language` is supplied, the script runs IndicLID on each sentence and
uses the detected language. A supplied `--language` applies to every sentence.
Automatic detection can return languages beyond the available CER ASR routes;
the comparison currently computes CER only for English, Hindi, Tamil
(Whisper), and Maithili (IndicConformer), and reports unsupported detected
languages before generating audio. WavLM similarity is computed for each
generated sentence.

Run:

```bash
conda activate tts
bash scripts/run_compare.sh \
  --text-file data/sentences/maithili.txt \
  --reference-audio data/speakers/ref_spk_maithili.wav

# Force a language for the entire file
python src/svara_eval/compare_two_models.py \
  --text-file data/sentences/hindi.txt \
  --language Hindi \
  --reference-audio data/speakers/ref_spk_hindi.wav

# Other models or modes
MODEL_A=models/svara_checkpoints/after_004000 MODEL_B=/path/to/other_model \
  bash scripts/run_compare.sh --reference-audio data/speakers/ref_spk_tamil.wav \
  --text-file data/sentences/mixed_supported_languages.txt \
  --label-a after_004000 --label-b other --mode-b full
```

Output in `OUTPUT_DIR` (default `output/compare_<timestamp>`):

```
audio/<label>/<language>/<id>.wav    generated speech per model
sentence_scores.csv                  one row per sentence and model: transcription, CER, similarity
comparison_summary.csv               average similarity and CER per model and detected language, plus Overall
```

All flags: `python src/svara_eval/compare_two_models.py --help`. Generation is seeded
(`--seed`, default 2026), so a rerun with the same settings gives the same audio on the
same hardware.

---

## Model versions

[`models.freeze.txt`](models.freeze.txt) lists every model checkpoint with its exact
version and SHA-256:

- the checkpoints from the Drive folder (Svara checkpoints, IndicConformer, IndicLID), with
  the path `setup_models.py` puts them at. `setup_models.py` checks the same hashes
  (`scripts/models.sha256`, `scripts/models_compare.sha256`);
- the public Hugging Face models, with the commit (`Revision`) the code loads and the
  hash of each weight file. The commits are pinned in `HF_REVISIONS` in
  `src/svara_eval/eval_config.py`. The IndicBERT tokenizer inside IndicLID is pinned by
  `patches/indiclid_pin_indicbert_revision.patch`.

After changing a checkpoint or a pinned revision, regenerate and check the file:

```bash
python scripts/write_models_freeze.py          # rewrite models.freeze.txt
python scripts/write_models_freeze.py --check  # exit 1 if it is out of date
```

To load the latest Hugging Face versions instead of the pinned commits, set
`SVARA_HF_UNPINNED=1` (results may then differ from the freeze file).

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
models.freeze.txt                  exact version + SHA-256 of every model used
src/svara_eval/
  evaluate_tts_cer_similarity.py   main script
  compare_two_models.py            compare two models on one text file
  svara_tts_inference.py           Svara model loading, voice cloning, ASR routing
  wavlm_speaker_similarity.py      speaker embeddings
  indic_tn_normalizer.py           bridge to the indic_tn env
  asr/inference_maithili.py        IndicConformer runner (asr_indicconformer env)
  eval_config.py                   all paths and env-var overrides
scripts/
  setup_third_party.sh             Step 2
  setup_models.py                  Step 4
  models.sha256                    checksums of the default weights
  models_compare.sha256            checksums of the two comparison checkpoints
  check_setup.py                   Step 5
  run_eval.sh                      run an evaluation
  run_compare.sh                   run a two-model comparison
  write_models_freeze.py           regenerate models.freeze.txt
third_party/                       pinned git submodules
  NeMo/                            AI4Bharat/NeMo @ 8dce88cf8 (branch nemo-v2)
  IndicLID/                        AI4Bharat/IndicLID @ e4bfe42 (+ patches/)
  indic-text-normalization/        Kenpath/indic-text-normalization @ 00bc016
patches/                           local fixes applied on top of submodules
envs/                              conda env files (tts.yml + tts.requirements.txt, helper env snapshots)
models/                            weights (not in git, Step 4)
data/                              your input files (not in git, Step 6)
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
- **`[ERROR] ... not in the Drive folder (yet)`** in Step 4: that file has not been
  uploaded to the Drive folder. The other files are set up normally; re-run later.
