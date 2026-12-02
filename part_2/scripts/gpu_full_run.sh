#!/usr/bin/env bash
# FULL run of the complete architecture on a local NVIDIA GPU (written for an RTX A4000, 16 GB; any CUDA GPU with
# >= 12 GB works). Linux, Python 3.11. A FULL run was executed on an RTX A4000 in the historical development
# environment; the source commit and checkpoint SHA-256 manifest for that run were not captured. Every stage writes
# its status to <out>/reports/stage_status.json.
#
# What FULL means here (config.yaml): N=4 candidates per engine, all 36 test sentences x every reference,
# Language-supported candidate engines, Svara in BF16 (the int8 path is MPS-only),
# Resemble-Enhance without the LITE time limit, 3 loop retries.
#
# Usage:
#   huggingface-cli login                 # run it yourself; the token is never written to this repo
#   bash scripts/gpu_full_run.sh                                   # the three test references in ../
#   bash scripts/gpu_full_run.sh a_hi.wav b_en.wav c_ta.wav        # your own enrollment clips (<= 30 s each)
# Options via environment variables:
#   OUT=outputs_full        output folder (default outputs_full, so LITE results in outputs/ are untouched)
#   REF_LANGS="hi en ta"    enrollment language per reference (default: taken from the _hi/_en/_ta filename suffix)
#   SENTENCES=inputs/sentences.csv   your own sentences (columns sentence_id,text[,language]); TEXT_LANG=mai if no
#                                     language column. Default: the 36 built-in test sentences.
#   SKIP_INSTALL=1          skip the pip installs (second run)
# Gated models: accept the terms of ai4bharat/IndicF5 and ai4bharat/indic-conformer-600m-multilingual on the Hub
# with the same account first.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="${OUT:-outputs_full}"
if [ "$#" -gt 0 ]; then REFS=("$@"); else REFS=(../spk1_hi.wav ../spk2_en.wav ../spk3_ta.wav); fi

if [ -z "${SKIP_INSTALL:-}" ]; then
  python - <<'PY'
import sys
assert sys.version_info[:2] == (3, 11), f"Python 3.11 expected, got {sys.version}"
PY
  python -m pip install -q -r requirements-a4000-cu126.txt
  DS_BUILD_OPS=0 python -m pip install -q --no-deps deepspeed==0.20.0 resemble-enhance==0.0.1
  python scripts/patch_resemble_enhance.py
# IndicF5 runtime (its remote code imports f5_tts). --no-deps keeps our torch/transformers pins.
  python -m pip install -q --no-deps "git+https://github.com/ai4bharat/IndicF5.git@13f7c4d627cc10111aea8fe9c0039462cacacdc7" cached_path==1.8.10
  python -m pip install -q --no-deps "git+https://github.com/SWivid/F5-TTS.git@e37d1844d5f9d0aa3e8f83bdea4ca84728afe3ac"
fi

python - <<'PY'
import sys, torch
assert sys.version_info[:2] == (3, 11), f"Python 3.11 expected, got {sys.version}"
assert torch.cuda.is_available(), "No CUDA GPU visible to PyTorch"
gb = torch.cuda.get_device_properties(0).total_memory / 1e9
print(torch.cuda.get_device_name(0), round(gb, 1), "GB")
assert gb >= 12, "FULL mode needs >= 12 GB VRAM"
PY

python - <<'PY'
from huggingface_hub import whoami, hf_hub_download
print("HF user:", whoami()["name"], "(HF_TOKEN set)")
for r in ["ai4bharat/IndicF5", "ai4bharat/indic-conformer-600m-multilingual"]:
    try:
        hf_hub_download(r, "config.json"); print(r, "access OK")
    except Exception as e:
        raise SystemExit(f"{r}: NO ACCESS ({type(e).__name__}) - accept the terms on its Hub page, then re-run")
PY

python scripts/env_manifest.py --output "$OUT/reports/environment_manifest.json"
python -m pytest -q tests

ARGS=(--refs "${REFS[@]}" --mode FULL --out "$OUT")
[ -n "${REF_LANGS:-}" ] && ARGS+=(--ref-lang $REF_LANGS)
[ -n "${SENTENCES:-}" ] && ARGS+=(--sentences-file "$SENTENCES")
[ -n "${TEXT_LANG:-}" ] && ARGS+=(--text-lang "$TEXT_LANG")
mkdir -p logs
python run_all.py "${ARGS[@]}" 2>&1 | tee "logs/full_run_$(date +%Y%m%d_%H%M).log"

HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
HUB="$HF_HOME/hub"
python scripts/hash_checkpoints.py \
  "$HUB/models--kenpath--svara-tts-v1/snapshots/db8a02fc1e4eab827ff6dda5bed3b56d4d2dd51e" \
  "$HUB/models--InterIIT-RIME--svara_4ksamples_finetuned/snapshots/1291e61afe3e61e9c084aab20f4f65e391210c23" \
  "$HUB/models--hubertsiuzdak--snac_24khz/snapshots/d73ad176a12188fcf4f360ba3bf2c2fbbe8f58ec" \
  "$HUB/models--ai4bharat--IndicF5/snapshots/fb652a96e508091045890dae5bb99fe511facbcf" \
  "$HUB/models--SWivid--F5-TTS/snapshots/d6bd6c3c3ec65c0a3ef25a6d3d09658c5e2817fd" \
  "$HUB/models--charactr--vocos-mel-24khz/snapshots/0feb3fdd929bcd6649e0e7c5a688cf7dd012ef21" \
  "$HUB/models--ResembleAI--resemble-enhance/snapshots/4e3510ce4a8391159f665903544c5150bee7b2cb" \
  "$HUB/models--speechbrain--spkrec-ecapa-voxceleb/snapshots/0f99f2d0ebe89ac095bcc5903c4dd8f72b367286" \
  "$HUB/models--openai--whisper-large-v3/snapshots/06f233fe06e710322aca913c1bc4249a0d71fce1" \
  "$HUB/models--openai--whisper-medium/snapshots/abdf7c39ab9d0397620ccaea8974cc764cd0953e" \
  "$HUB/models--openai--whisper-small/snapshots/973afd24965f72e36ca33b3055d56a652f456b4d" \
  "$HUB/models--microsoft--wavlm-base-plus-sv/snapshots/feb593a6c23c1cc3d9510425c29b0a14d2b07b1e" \
  "$HUB/models--ai4bharat--indic-conformer-600m-multilingual/snapshots/2a77d305038dfc502fd9464e7d028b90381976cb" \
  "$HUB/models--facebook--wav2vec2-large-960h-lv60-self/snapshots/54074b1c16f4de6a5ad59affb4caa8f2ea03a119" \
  --allow-missing \
  --output "$OUT/reports/checkpoint_hashes.json"

echo
echo "Done. Scores: $OUT/reports/AUTO_RESULTS.md and $OUT/reports/part2_scorecard.json; finals in $OUT/final/."
