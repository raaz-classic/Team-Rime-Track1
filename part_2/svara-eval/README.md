# svara-eval

Reproducible packaging of `evaluate_tts_cer_similarity.py` (Svara-TTS generation +
CER + WavLM speaker similarity), extracted from `svara-tts-inference`.

## Layout

```
src/svara_eval/          evaluation code (copied from svara-tts-inference)
  asr/inference_maithili.py   IndicConformer runner (was untracked in NeMo/indic_scripts)
third_party/             git submodules, pinned
  NeMo/                       AI4Bharat/NeMo @ 8dce88cf8 (branch nemo-v2)
  indic-text-normalization/   Kenpath/indic-text-normalization @ 00bc016
  IndicLID/                   AI4Bharat/IndicLID @ e4bfe42 (+ patches/indiclid_*.patch)
    Inference/models -> ../../../models/indiclid   (symlink)
patches/                 local fixes applied on top of submodules
envs/                    environment snapshots (*.full.yml = conda export, *.freeze.txt = pip)
  tts                         main env (torch, transformers, peft, snac, whisper, wavlm, fasttext)
  asr_indicconformer          NeMo / IndicConformer (Maithili ASR)
  indic_tn                    pynini/openfst text normalization
models/                  gitignored large files
  indiclid/{indiclid-ftn,indiclid-ftr,indiclid-bert}/
  indicconformer_stt_mai_hybrid_rnnt_large.nemo
  svara_checkpoints/after_004000/   fine-tuned merged Svara model
data/sentences/, data/speakers/     inputs
output/                  results (gitignored)
```

Hugging Face models are pulled from the Hub cache at runtime:
`kenpath/svara-tts-v1`, `hubertsiuzdak/snac_24khz`, `openai/whisper-large-v3`,
`microsoft/wavlm-base-plus-sv`.

## Setup on a new machine

This folder lives at `part_2/svara-eval` in the team repo; its third-party code is
pinned as submodules of the team repo.

```bash
git clone --recurse-submodules <team repo url> && cd <team repo>/part_2/svara-eval
# (already cloned without submodules? run: git submodule update --init --recursive)

git -C third_party/IndicLID apply ../../patches/indiclid_optional_token_type_ids.patch
ln -sfn ../../../models/indiclid third_party/IndicLID/Inference/models

conda env create -f envs/tts.full.yml
conda env create -f envs/asr_indicconformer.full.yml
conda env create -f envs/indic_tn.full.yml
```

Model weights are not in git; they are shared separately (Google Drive). Place them as:

```
models/indiclid/indiclid-ftn/   models/indiclid/indiclid-ftr/   models/indiclid/indiclid-bert/
models/indicconformer_stt_mai_hybrid_rnnt_large.nemo
models/svara_checkpoints/after_004000/
```

Reference audio in `data/speakers/` is stored with Git LFS (`git lfs install` once
before cloning).

## Configuration

All paths are resolved in `src/svara_eval/eval_config.py`: an environment variable
wins, otherwise the default inside this repo is used. Helper interpreters are found
by conda env name (`indic_tn`; `asr_indicconformer` or `indicconformer`) under the
active conda install. Override anything in `.env` (see `.env.example`).

## Running

```bash
conda activate tts                      # or set SVARA_TTS_PYTHON in .env
python scripts/check_setup.py --model-path models/svara_checkpoints/after_004000

scripts/run_eval.sh \
  --text-file data/sentences/hindi_10.txt \
  --reference-audio data/speakers/ref_spk_hindi.wav \
  --language Hindi --normalize
```

`run_eval.sh` sources `.env`, runs a quick setup check, and calls
`evaluate_tts_cer_similarity.py` with `--force-regenerate` (so audio left over in the
output dir is never reused). `MODEL_PATH` defaults to
`models/svara_checkpoints/after_004000`; `OUTPUT_DIR` defaults to a timestamped dir under
`output/`. Any other flag is passed through to the evaluation script.

Results: `<OUTPUT_DIR>/sentence_scores.csv` and `<OUTPUT_DIR>/summary.csv`.

## Troubleshooting

- `CUDA unknown error` while `nvidia-smi` works: a host driver problem (often a stale
  `nvidia_uvm` module; reload it or reboot). To run on CPU in the meantime, set
  `CUDA_VISIBLE_DEVICES=""` and pass `--device cpu`. The IndicConformer subprocess
  needs the empty `CUDA_VISIBLE_DEVICES` too, since it picks its device on its own.
- `cannot import name 'NeptuneLogger'` when importing NeMo directly: expected.
  `asr/inference_maithili.py` adds compatibility stubs before importing NeMo.
