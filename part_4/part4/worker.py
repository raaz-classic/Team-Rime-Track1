"""Runs one feature stage in its own process (so GPU memory is fully released
between models). Writes {"features": {clip_id: {...}}, "errors": {clip_id: [...]}}."""
import argparse
import json
import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from part4.features import run_stage  # noqa: E402
from part4.manifest import load_clips  # noqa: E402
from part4.settings import CUDNN_BENCHMARK, CUDNN_DETERMINISTIC, PROCESS_SEED  # noqa: E402


def _clean(v):
    if isinstance(v, float) and not np.isfinite(v):
        return None
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--ids", default=None, help="JSON list of clip_ids to process (a chunk); default all")
    a = ap.parse_args()
    random.seed(PROCESS_SEED)
    np.random.seed(PROCESS_SEED)
    torch.manual_seed(PROCESS_SEED)
    torch.backends.cudnn.deterministic = CUDNN_DETERMINISTIC
    torch.backends.cudnn.benchmark = CUDNN_BENCHMARK
    only = set(json.load(open(a.ids, encoding="utf-8"))) if a.ids else None
    _, clips = load_clips(a.manifest, only=only)
    errors = {}
    feats = run_stage(a.stage, clips, a.device, errors)
    feats = {k: {f: _clean(v) for f, v in row.items()} for k, row in feats.items()}
    tmp = a.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"features": feats, "errors": errors}, f, ensure_ascii=False)
    os.replace(tmp, a.out)


if __name__ == "__main__":
    main()
