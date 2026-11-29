#!/usr/bin/env bash
# Run the CER + WavLM similarity evaluation.
#
# Usage:
#   scripts/run_eval.sh --text-file data/sentences/english.txt \
#       --reference-audio data/speakers/spk2_en.wav --language English [extra flags]
#
# Defaults (override via env or .env): MODEL_PATH, OUTPUT_DIR, SVARA_TTS_PYTHON.
# Any extra arguments are passed straight to evaluate_tts_cer_similarity.py.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [[ -f .env ]]; then
  set -a; source .env; set +a
fi

PYTHON="${SVARA_TTS_PYTHON:-python}"
MODEL_PATH="${MODEL_PATH:-models/svara_checkpoints/after_004000}"
OUTPUT_DIR="${OUTPUT_DIR:-output/run_$(date +%Y%m%d_%H%M%S)}"

"$PYTHON" scripts/check_setup.py --skip-subprocess-imports --model-path "$MODEL_PATH"

# --force-regenerate: never reuse stale wavs from an earlier run in the same dir.
exec "$PYTHON" src/svara_eval/evaluate_tts_cer_similarity.py \
  --model-path "$MODEL_PATH" \
  --output-dir "$OUTPUT_DIR" \
  --force-regenerate \
  "$@"
