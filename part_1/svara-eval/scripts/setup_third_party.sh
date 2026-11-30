#!/usr/bin/env bash
# Fetch the pinned third-party repos (git submodules) and apply local patches.
# Safe to re-run.
set -euo pipefail

SVARA_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$SVARA_DIR"

echo "[SUBMODULES] Fetching NeMo, IndicLID, indic-text-normalization (pinned commits)..."
git submodule update --init third_party/NeMo third_party/IndicLID third_party/indic-text-normalization

for PATCH in "$SVARA_DIR"/patches/indiclid_*.patch; do
  if git -C third_party/IndicLID apply --reverse --check "$PATCH" 2>/dev/null; then
    echo "[PATCH] $(basename "$PATCH") already applied."
  else
    git -C third_party/IndicLID apply "$PATCH"
    echo "[PATCH] Applied $(basename "$PATCH")."
  fi
done

LINK=third_party/IndicLID/Inference/models
if [[ ! -e "$LINK" || -L "$LINK" ]]; then
  ln -sfn ../../../models/indiclid "$LINK"
  echo "[LINK] $LINK -> ../../../models/indiclid"
fi

echo "Third-party code is ready."
