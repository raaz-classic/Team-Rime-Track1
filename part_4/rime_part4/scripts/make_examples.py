#!/usr/bin/env python
"""Build examples/: a 4-clip synthetic Part 4 set for install checks (no contributed test-set audio).

  python scripts/make_examples.py [--device cuda|cpu]

Every clip is rendered by public MMS-TTS (facebook/mms-tts-hin / -tam at the pinned revisions)
with fixed seeds. Per language: one clean clip and the same clip with white noise at 5 dB SNR
(a deliberately worse "system"), one minimal-pair item each (aspiration in Hindi, vowel length in
Tamil), and a reference made from a different sentence by the same model. The sentences were
written for this file and are not from any contributed set. MMS-TTS is CC-BY-NC 4.0; these renders
are for non-commercial testing only.
"""
import argparse
import csv
import os
import sys

import numpy as np
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

ITEMS = {
    "hi": dict(language="Hindi", text="उसके बाल बहुत लंबे और घने हैं।", target="बाल", contrast="भाल",
               ref="मैं हर सुबह पार्क में टहलने जाता हूँ और ताज़ी हवा का आनंद लेता हूँ।"),
    "ta": dict(language="Tamil", text="அவள் கடையில் பால் வாங்கினாள்.", target="பால்", contrast="பல்",
               ref="நான் தினமும் காலையில் பூங்காவில் நடைப்பயிற்சி செய்கிறேன்."),
}
SEED_CLIP, SEED_REF, SEED_NOISE, NOISE_SNR_DB = 21, 22, 23, 5.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=os.path.join(ROOT, "examples"))
    a = ap.parse_args()
    import torch
    os.environ["PART4_ANCHOR_CACHE"] = os.path.join(a.out, ".render_cache")  # never reuse stale renders
    from part4.anchors import render
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(os.path.join(a.out, "audio"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "reference"), exist_ok=True)
    rows = []
    for L, it in ITEMS.items():
        clean = render(L, it["text"], SEED_CLIP, dev)
        ref = render(L, it["ref"], SEED_REF, dev)
        rng = np.random.RandomState(SEED_NOISE)
        noise = rng.randn(len(clean)).astype(np.float32)
        noise *= np.sqrt(np.mean(clean ** 2) / (np.mean(noise ** 2) * 10 ** (NOISE_SNR_DB / 10)))
        noisy = np.clip(clean + noise, -1, 1).astype(np.float32)
        sf.write(os.path.join(a.out, "reference", f"ref_{L}.wav"), ref, 16000, subtype="PCM_16")
        for name, w in (("clean", clean), ("noisy", noisy)):
            cid = f"ex_{L}_{name}"
            sf.write(os.path.join(a.out, "audio", f"{cid}.wav"), w, 16000, subtype="PCM_16")
            rows.append([cid, f"audio/{cid}.wav", it["language"], it["text"], f"reference/ref_{L}.wav",
                         it["target"], it["contrast"]])
    with open(os.path.join(a.out, "manifest.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "audio_path", "language", "text", "reference_audio_path", "target_word", "contrast"])
        w.writerows(rows)
    import shutil
    shutil.rmtree(os.path.join(a.out, ".render_cache"), ignore_errors=True)
    print(f"wrote {len(rows)} clips to {a.out}")


if __name__ == "__main__":
    main()
