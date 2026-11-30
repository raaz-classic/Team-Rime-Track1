#!/usr/bin/env bash
# Compare two Svara models (WavLM similarity + CER, 4 languages).
#
# Usage:
#   scripts/run_compare.sh --reference-audio data/speakers/ref_spk_tamil.wav [extra flags]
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

"$PYTHON" scripts/check_setup.py --skip-subprocess-imports --model-path "$MODEL_A" --model-path "$MODEL_B"

exec "$PYTHON" src/svara_eval/compare_two_models.py \
  --model-a "$MODEL_A" \
  --model-b "$MODEL_B" \
  --output-dir "$OUTPUT_DIR" \
  --force-regenerate \
  "$@"
