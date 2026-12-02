#!/usr/bin/env bash
# End-to-end reproducibility check of this Part 4 checkout.
#
#   bash scripts/verify_reproducibility.sh [--weights]
#
#   1. environment check (Python, every pinned package, GPU, disk)      scripts/check_setup.py
#   2. unit tests: scorer + Appendix A, release-layout detection         tests/
#   3. both evaluators on examples/ with an empty cache, compared with examples/expected/
#   4. the same run again with another empty cache: scores must be byte-identical (determinism)
#   5. with --weights: every local checkpoint re-hashed against freeze/checkpoints.sha256
# Exit code 0 only if every step passes.
set -uo pipefail
cd "$(dirname "$0")/.."
if [ -z "${PY:-}" ]; then
  if [ -x env/bin/python ]; then PY=env/bin/python; else PY=python; fi
fi
export PYTHONNOUSERSITE=1 PYTHONUTF8=1
T=$(mktemp -d)
fail=0
step() { echo; echo "== $1"; }
ok() { echo "[PASS] $1"; }
bad() { echo "[FAIL] $1"; fail=1; }

step "1. environment"
"$PY" scripts/check_setup.py && ok "environment" || bad "environment"

step "2. unit tests"
"$PY" tests/test_score_part4.py | tail -1 | grep -q "ALL PASS" && ok "scorer + Appendix A" || bad "scorer + Appendix A"
"$PY" tests/test_prepare_inputs.py 2>/dev/null | tail -1 | grep -q "ALL PASS" && ok "release layouts" || bad "release layouts"
"$PY" tests/test_cache_key.py 2>/dev/null | tail -1 | grep -q "ALL PASS" && ok "cache invalidation" || bad "cache invalidation"
"$PY" tests/test_baseline_floor.py 2>/dev/null | tail -1 | grep -q "ALL PASS" && ok "baseline score floors" || bad "baseline score floors"
"$PY" tests/test_freeze_metadata.py 2>/dev/null | tail -1 | grep -q "ALL PASS" && ok "freeze git scope" || bad "freeze git scope"

step "3. examples, empty cache, vs examples/expected"
if PY="$PY" bash run_part4.sh examples "$T/run1" > "$T/run1.log" 2>&1; then
  for e in indicjudge baseline; do
    "$PY" scripts/compare_scores.py "$T/run1/scores_$e.csv" "examples/expected/scores_$e.csv" | tail -1 | grep -q PASS \
      && ok "$e matches examples/expected" || bad "$e differs from examples/expected"
  done
else
  bad "run_part4.sh failed (log: $T/run1.log)"; tail -20 "$T/run1.log"
fi

step "4. determinism: second run, new empty cache"
if PY="$PY" bash run_part4.sh examples "$T/run2" > "$T/run2.log" 2>&1; then
  for e in indicjudge baseline; do
    cmp -s "$T/run1/scores_$e.csv" "$T/run2/scores_$e.csv" && ok "$e byte-identical across runs" || bad "$e differs across runs"
  done
else
  bad "second run failed (log: $T/run2.log)"
fi

if [ "${1:-}" = "--weights" ]; then
  step "5. checkpoint hashes vs freeze/checkpoints.sha256"
  "$PY" scripts/make_freeze.py --verify && ok "checkpoints" || bad "checkpoints"
fi

echo
[ $fail = 0 ] && echo "ALL CHECKS PASSED" || echo "SOME CHECKS FAILED (work files in $T)"
[ $fail = 0 ] && rm -rf "$T"
exit $fail
