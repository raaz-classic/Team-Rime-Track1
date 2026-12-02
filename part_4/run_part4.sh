#!/usr/bin/env bash
# Run both Part 4 evaluators (shared feature cache), check the outputs, and - if answers are
# given - score them like the PS does.
#
#   bash run_part4.sh <inputs> <out_dir> [<answers> <released_seed> [<own team_id>]]
#
# <inputs>  a manifest.csv, a set folder (manifest.csv or inputs/manifest.csv), or a pooled folder
#           with one sub-folder per team (scripts/prepare_inputs.py lists every accepted layout).
# <answers> one answers folder (ratings.csv, heard_words.csv, clip_metadata.csv) or a folder with
#           one sub-folder per team (<team>/ or <team>/answers/).
# Re-running the same command resumes: finished model chunks are read from <out_dir>/.part4_cache.
set -euo pipefail
IN=${1:?inputs (manifest.csv, set folder or pooled folder)}; OUT=${2:?output dir}
ANS=${3:-}; SEED=${4:-}; OWN=${5:-}
if [ -n "$ANS" ] && [ -z "$SEED" ]; then
  echo "error: pass the organisers' released seed when scoring answers" >&2
  exit 2
fi
HERE=$(cd "$(dirname "$0")" && pwd)
if [ -z "${PY:-}" ]; then  # prefer the env made by setup.sh
  if [ -x "$HERE/env/bin/python" ]; then PY="$HERE/env/bin/python"; else PY=python; fi
fi
export PYTHONNOUSERSITE=1 PYTHONUTF8=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
mkdir -p "$OUT"
MAN=$("$PY" "$HERE/scripts/prepare_inputs.py" "$IN" "$OUT")
echo "manifest: $MAN"
status=0
"$PY" "$HERE/evaluate.py" --manifest "$MAN" --out "$OUT/scores_indicjudge.csv" --evaluator indicjudge \
    --cache "$OUT/.part4_cache" --features-out "$OUT/features_indicjudge.csv" --explain-out "$OUT/explanations.csv" || status=$?
"$PY" "$HERE/evaluate.py" --manifest "$MAN" --out "$OUT/scores_baseline.csv" --evaluator baseline \
    --cache "$OUT/.part4_cache" --features-out "$OUT/features_baseline.csv" || status=$?
"$PY" "$HERE/scripts/prepare_inputs.py" --split "$OUT"
if [ -n "$ANS" ]; then
  ARGS=()  # one --set=team=dir per answers folder (paths may contain spaces)
  while IFS= read -r l; do ARGS+=("$l"); done < <("$PY" "$HERE/scripts/prepare_inputs.py" --answers "$ANS" "$OUT")
  if [ -n "$OWN" ]; then ARGS+=(--exclude-team "$OWN"); fi
  "$PY" "$HERE/scripts/score_part4.py" --seed "$SEED" --system "$OUT/scores_indicjudge.csv" \
      --baseline "$OUT/scores_baseline.csv" --manifest "$MAN" "${ARGS[@]}" --out "$OUT/results.json"
fi
exit $status
