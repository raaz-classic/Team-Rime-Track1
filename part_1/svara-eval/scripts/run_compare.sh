#!/usr/bin/env bash
# Compare two Svara models on sentences from one text file (WavLM similarity + CER).
#
# Usage:
#   scripts/run_compare.sh --text-file data/sentences/maithili.txt \
#       --reference-audio data/speakers/ref_spk_maithili.wav [extra flags]
#
# Defaults (override via env or .env): MODEL_A, MODEL_B, OUTPUT_DIR, SVARA_TTS_PYTHON.
# Any extra arguments are passed straight to compare_two_models.py.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [[ -f .env ]]; then
  set -a; source .env; set +a
fi

PYTHON="${SVARA_TTS_PYTHON:-python}"
MODEL_A="${MODEL_A:-models/svara_checkpoints/merged_model}"
MODEL_B="${MODEL_B:-models/svara_checkpoints/merged_model_small}"
OUTPUT_DIR="${OUTPUT_DIR:-output/compare_$(date +%Y%m%d_%H%M%S)}"

ONLY_MODEL_A=0
for arg in "$@"; do
  if [[ "$arg" == "--only-model-a" ]]; then
    ONLY_MODEL_A=1
    break
  fi
done

if [[ "$ONLY_MODEL_A" -eq 1 ]]; then
  "$PYTHON" scripts/check_setup.py --skip-subprocess-imports --model-path "$MODEL_A"
else
  "$PYTHON" scripts/check_setup.py --skip-subprocess-imports --model-path "$MODEL_A" --model-path "$MODEL_B"
fi

exec "$PYTHON" src/svara_eval/compare_two_models.py \
  --model-a "$MODEL_A" \
  --model-b "$MODEL_B" \
  --output-dir "$OUTPUT_DIR" \
  --force-regenerate \
  "$@"
