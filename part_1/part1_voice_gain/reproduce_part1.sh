#!/usr/bin/env bash
# Single-command reproduction wrapper for Part 1 Voice Gain (Team 3962).
#
# Usage:
#   bash reproduce_part1.sh --seed <SEED> --sentences-pool <PATH> --speakers-pool <PATH> [--scores-file <PATH>]
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

SEED=""
SENTENCES_POOL=""
SPEAKERS_POOL=""
SCORES_FILE=""
TEAM_ID="3962"
LANGUAGE="Maithili"
PYTHON="${SVARA_TTS_PYTHON:-python}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --seed) SEED="$2"; shift 2 ;;
    --sentences-pool) SENTENCES_POOL="$2"; shift 2 ;;
    --speakers-pool) SPEAKERS_POOL="$2"; shift 2 ;;
    --scores-file) SCORES_FILE="$2"; shift 2 ;;
    --team-id) TEAM_ID="$2"; shift 2 ;;
    --language) LANGUAGE="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "$SEED" || -z "$SENTENCES_POOL" || -z "$SPEAKERS_POOL" ]]; then
  echo "Usage: bash reproduce_part1.sh --seed <SEED> --sentences-pool <PATH> --speakers-pool <PATH> [--team-id <ID>] [--language <LANG>] [--scores-file <PATH>]" >&2
  exit 2
fi

echo "[1/4] Verifying frozen checkpoints -> freeze.txt"
"$PYTHON" scripts/02_verify_freeze.py

echo "[2/4] Deterministic Appendix A selection (seed=$SEED, team=$TEAM_ID)"
"$PYTHON" scripts/03_select_eval_items.py \
  --seed "$SEED" \
  --team-id "$TEAM_ID" \
  --language "$LANGUAGE" \
  --sentences-pool "$SENTENCES_POOL" \
  --speakers-pool "$SPEAKERS_POOL"

echo "[3/4] Running locked inference for Final System and Voice-Gain Baseline -> outputs.zip"
"$PYTHON" scripts/04_run_inference.py

if [[ -n "$SCORES_FILE" ]]; then
  echo "[4/4] Computing Appendix A 1,000-replicate bootstrap CI"
  "$PYTHON" scripts/05_bootstrap_score.py --seed "$SEED" --scores-file "$SCORES_FILE"
else
  echo "[4/4] Skipping bootstrap CI (pass --scores-file <CSV/JSON> once listening scores are available)."
fi
