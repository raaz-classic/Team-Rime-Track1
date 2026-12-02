#!/usr/bin/env bash
# One-time setup on Linux or macOS: makes ./env with the exact pinned packages and checks it.
#
#   bash setup.sh            install + check
#   bash setup.sh --test     also run both evaluators on examples/ and compare with examples/expected/
#                            (first run downloads ~14 GB of public model weights)
set -euo pipefail
cd "$(dirname "$0")"

# a Python 3.10/3.11 that can make a venv (Ubuntu's python3.10 without python3.10-venv cannot)
usable() { "$1" -c 'import sys, ensurepip, venv; sys.exit(sys.version_info[:2] not in ((3,10),(3,11)))' 2>/dev/null; }
PYBIN=${PYTHON:-}
if [ -z "$PYBIN" ]; then
  for c in ./py310/bin/python python3.10 python3.11 python3 python; do
    if command -v "$c" >/dev/null 2>&1 && usable "$c"; then PYBIN=$(command -v "$c"); break; fi
  done
fi
if [ -z "$PYBIN" ] && command -v conda >/dev/null 2>&1; then
  echo "no usable Python 3.10/3.11 found: making one with conda in ./py310"
  conda create -y -q -p ./py310 python=3.10 >/dev/null
  PYBIN=./py310/bin/python
fi
if [ -z "$PYBIN" ] || ! usable "$PYBIN"; then
  echo "error: need Python 3.10 or 3.11 with venv (e.g. 'brew install python@3.11'," >&2
  echo "       'sudo apt install python3.10 python3.10-venv', or install Miniconda and rerun)" >&2
  exit 1
fi
command -v git >/dev/null 2>&1 || { echo "error: git is needed (UTMOSv2 is installed from GitHub)" >&2; exit 1; }
echo "using $PYBIN ($("$PYBIN" --version))"

export PYTHONNOUSERSITE=1 PYTHONUTF8=1
[ -x env/bin/python ] || "$PYBIN" -m venv env
env/bin/python -m pip install --upgrade "pip==24.2"
env/bin/python -m pip install -r requirements.txt
env/bin/python scripts/check_setup.py

if [ "${1:-}" = "--test" ]; then
  TMP_OUT=$(mktemp -d)
  trap 'rm -rf "$TMP_OUT"' EXIT
  PY=env/bin/python bash run_part4.sh examples "$TMP_OUT/results"
  env/bin/python scripts/compare_scores.py "$TMP_OUT/results/scores_indicjudge.csv" examples/expected/scores_indicjudge.csv
  env/bin/python scripts/compare_scores.py "$TMP_OUT/results/scores_baseline.csv" examples/expected/scores_baseline.csv
fi
