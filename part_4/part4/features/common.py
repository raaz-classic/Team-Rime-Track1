from __future__ import annotations

import gc
import traceback

import torch


def free_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def per_clip(clips, fn, errors: dict, stage: str):
    """Run fn(clip) -> dict for every clip. One failing clip never stops the stage:
    its error is recorded and its features stay missing for this stage."""
    out = {}
    for c in clips:
        try:
            out[c["clip_id"]] = fn(c) or {}
        except torch.cuda.OutOfMemoryError:
            free_gpu()
            try:  # one retry after clearing the cache
                out[c["clip_id"]] = fn(c) or {}
            except Exception as e:  # noqa: BLE001
                errors.setdefault(c["clip_id"], []).append(f"{stage}: {type(e).__name__}: {e}")
                out[c["clip_id"]] = {}
        except Exception as e:  # noqa: BLE001
            errors.setdefault(c["clip_id"], []).append(
                f"{stage}: {type(e).__name__}: {e} | {traceback.format_exc(limit=2).splitlines()[-1]}")
            out[c["clip_id"]] = {}
    return out
