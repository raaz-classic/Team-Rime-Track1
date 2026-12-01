# Part 1 Voice Gain (Team 3962)

Reproducible setup for **Track 1 – Part 1 Voice Gain** evaluation in **Maithili**, comparing:
- **Final System**: `after_004000` (via `svara-eval/scripts/run_eval.sh`, `--max-retries 0`, `--normalize` off)
- **Voice-Gain Baseline**: `merged_model` (via `svara-eval/scripts/run_compare.sh --only-model-a --no-normalize`)

## Structure

```text
part1_voice_gain/
├── configs/
│   ├── final_system.yaml          # Final System training & locked inference config
│   └── voice_gain_baseline.yaml   # Baseline training & locked inference config
├── scripts/
│   ├── 01_train_matched.py        # Matched LoRA training entrypoint (seed=2026)
│   ├── 02_verify_freeze.py        # Computes SHA-256 hashes -> freeze.txt
│   ├── 03_select_eval_items.py    # Appendix A deterministic UTF-8 SHA-256 selector
│   ├── 04_run_inference.py        # Generates 30+30 WAVs, validates, packages outputs.zip
│   └── 05_bootstrap_score.py      # Appendix A 1,000-replicate bootstrap CI & gap-closed
├── reproduce_part1.sh             # Single-command end-to-end reproduction script
└── README.md
```

## Environment Setup

Activate the `tts` conda environment from `../svara-eval` (see `../svara-eval/README.md` for environment creation and model weights download):

```bash
conda activate tts
```

## Usage

### 1. Verify Freeze (`freeze.txt`)
```bash
python scripts/02_verify_freeze.py
```

### 2. Deterministic Selection (Appendix A)
```bash
python scripts/03_select_eval_items.py \
  --seed <OFFICIAL_SEED> \
  --team-id 3962 \
  --sentences-pool <POOLED_SENTENCES_CSV_OR_TXT> \
  --speakers-pool <POOLED_SPEAKERS_CSV_OR_DIR>
```

### 3. Locked Inference & Packaging (`outputs.zip`, `outputs_hash.txt`)
```bash
python scripts/04_run_inference.py
```

### 4. Bootstrap Confidence Interval
```bash
python scripts/05_bootstrap_score.py \
  --seed <OFFICIAL_SEED> \
  --scores-file <LISTENER_SCORES_CSV_OR_JSON>
```

### Single-Command Reproduction
```bash
bash reproduce_part1.sh \
  --seed <OFFICIAL_SEED> \
  --sentences-pool <POOLED_SENTENCES> \
  --speakers-pool <POOLED_SPEAKERS>
```
