#!/usr/bin/env bash
# Development: run both evaluators on the contributed set, freeze the configs,
# re-score with the frozen configs (cache hit), then run the robustness set.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}; DEV=${1:?dev manifest}; W=${2:?work dir}
cp configs/recipe_indicjudge.json configs/indicjudge.json
cp configs/recipe_baseline.json configs/baseline.json
PY=$PY bash run_part4.sh "$DEV" "$W/dev"
$PY scripts/calibrate.py --recipe configs/recipe_indicjudge.json --features "$W/dev/features_indicjudge.csv" --out configs/indicjudge.json
# the baseline reports raw evaluator outputs: nothing to calibrate (configs/baseline.json = recipe)
PY=$PY bash run_part4.sh "$DEV" "$W/dev"
$PY scripts/make_robustness_set.py "$DEV" "$W/robust_in"
PY=$PY bash run_part4.sh "$W/robust_in/manifest.csv" "$W/robust"
echo "ALL_DONE rc=$?"
