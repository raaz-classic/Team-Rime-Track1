# Track 1 – Part 1: Voice Gain Evaluation, Deliverables & Codebase Guide

This document outlines the exact technical requirements, code architecture, freeze rules, and end-term deliverables for the **Part 1 Voice Gain** evaluation (worth **2.5 of Part 1's 5 results points**). 

> **Scope Note:** Data curation (`pipeline_manifest.csv`) and baseline transcript cleaning (`baseline_pipeline_manifest.csv`) are handled separately. Your responsibility begins once both frozen manifests are ready: training the matched voice-gain baseline, executing deterministic Appendix A sampling, generating locked inference outputs, and computing verified bootstrap statistics.

---

## 1. How Part 1 Voice Gain Works

### The Core Objective
Prove that training your multilingual TTS/voice-cloning system on your team's curated Part 1 dataset (`pipeline_manifest.csv`) produces better speech in your chosen low-resource language (**Bhojpuri, Chhattisgarhi, Magahi, or Maithili**) than training the exact same system on the raw cleaned Vaani transcripts (`baseline_pipeline_manifest.csv`).

### Strict Controlled Comparison Rules
Your **Voice-Gain Baseline** must differ from your **Final System** *only* in its Part 1 training data (`baseline_pipeline_manifest.csv` vs. `pipeline_manifest.csv`). Everything else must remain strictly identical:
* Starting pretrained checkpoint
* Any non-Part-1 training data (e.g., Hindi, Tamil, English data used in Part 2/3)
* Model architecture, hyperparameters, batch size, and learning rate schedule
* Total training steps, random seeds, and checkpoint selection criteria
* Any subsequent training stages (if applicable) and inference/decoding settings

### Evaluation & Scoring Mechanics
1. **Inputs:** Once the organizers release the random `seed` and pooled evaluation sets, you deterministically select:
   * **30 held-out sentences** (`part1_sentences`) written by *other* teams in your Part 1 language (never your own team's 100 mid-term sentences).
   * **1 pooled enrollment speaker** (`part1_speaker`) from *other* teams' Part 2 speaker enrollment clips (10–30 seconds of Hindi, Tamil, or English).
2. **Generation:** Both your **Final System** and your **Voice-Gain Baseline** synthesize all 30 held-out sentences in that single speaker's cloned voice.
3. **Blind Listening Test:** At least 10 native listeners hired by the organizers listen to the enrollment clip, then compare your system's output vs. the baseline's output blind for each sentence:
   * A version automatically loses if it is unintelligible or does not sound like the enrolled speaker.
   * **Tie-breaker penalty:** If *both* versions fail intelligibility or speaker identity, the comparison counts as a **loss** for your system.
4. **Score Calculation:**
   * Sentence score = fraction of listeners who preferred your system.
   * Overall measure $x$ = average sentence score across the 30 sentences.
   * Baseline $b$ is fixed at **$0.50$ (50%)** (no gain); Ceiling $c$ is **$1.00$ (100%)**.
   * Gap closed: $g = \frac{x - b}{c - b} = \frac{x - 0.5}{0.5}$.
   * **95% Confidence Interval (CI):** Computed via 1,000 Appendix A bootstrap replicates over the 30 sentences.
   * **Points Mapping (out of 2.5 pts):**
     * **Level 0 (0.000 pts):** Any missing output (in either model), or the entire 95% CI of $(x - b)$ is $< 0$.
     * **Level 1 (0.625 pts):** 95% CI includes $0$ (no statistically clear difference from baseline).
     * **Level 2 (1.250 pts):** 95% CI strictly $> 0$, and $g < 0.25$.
     * **Level 3 (1.875 pts):** 95% CI strictly $> 0$, and $0.25 \le g < 0.50$.
     * **Level 4 (2.500 pts):** 95% CI strictly $> 0$, and $g \ge 0.50$.

---

## 2. Timeline & Deliverables Checklist

Your work spans three mandatory checkpoints. Missing hashes or mismatched files result in severe penalties or Level 0 scoring.

### Checkpoint A: System Freeze (Before Input/Seed Release)
* **Deliverable:** Entries inside **`freeze.txt`**
* **What you must provide:**
  1. Git commit hash of the frozen repository.
  2. SHA-256 hash of your **Final System** checkpoint(s).
  3. SHA-256 hash of your **Voice-Gain Baseline** checkpoint(s).
  4. Exact inference/generation CLI commands and random seeds used for both models.
  5. *(Coordinate with manifest teammate)* Confirm `freeze.txt` also contains the SHA-256 hashes of `pipeline_manifest.csv` and `baseline_pipeline_manifest.csv`.

### Checkpoint B: Outputs Lock (Immediately After Input/Seed Release)
* **Deliverables:** **`outputs.zip`** and **`outputs_hash.txt`**
* **What you must provide:**
  1. Run deterministic Appendix A selection using the official `seed` to pick the exact 30 sentences and 1 enrollment clip.
  2. Generate **exactly 1 audio file per sentence** for your Final System (30 WAVs) and **1 audio file per sentence** for the Voice-Gain Baseline (30 WAVs).
  3. **Zero post-hoc editing:** Do not cherry-pick across multiple seeds, trim/normalize audio manually, or alter outputs after generation.
  4. Bundle these 60 WAV files into `outputs.zip` (alongside the 400 Pipeline Precision pairs and Parts 2–4 outputs) using the organizer's required directory structure.
  5. Compute the SHA-256 hash of `outputs.zip` and submit it in `outputs_hash.txt`.

### Checkpoint C: End-Term Submission
* **Deliverables:**
  1. **`code.zip`** (matching the exact commit hash in `freeze.txt`):
     * All training, deterministic sampling, inference, and bootstrap evaluation scripts.
     * `requirements.txt` (or lockfile) with pinned dependency versions.
     * `README.md` with environment setup instructions, public download links to your frozen model weights (verified against `freeze.txt` SHA-256 hashes), and **one single command** to reproduce the Part 1 headline result.
  2. **`outputs.zip`**: Identical byte-for-byte to the file locked at Checkpoint B (must match `outputs_hash.txt`).
  3. **`evaluation.zip`**: Output logs/CSVs from your Appendix A selection verification and bootstrap CI scripts.
  4. **`report.pdf`**: Document the controlled training setup (hyperparameters, steps, GPU type, GPU-hours, audio hours) and error analysis on your Part 1 language.
  5. **`demo.mp4`** *(Max 4 mins total for Track 1)*: Include a side-by-side audio/video comparison of a consenting speaker's cloned voice speaking your Part 1 language (Final System vs. Voice-Gain Baseline), plus one remaining failure example.

---

## 3. Recommended Codebase Structure

Organize your Part 1 Voice Gain codebase cleanly inside the shared repository so judges can audit and reproduce your work effortlessly:

```text
part1_voice_gain/
├── configs/
│   ├── final_system.yaml          # Exact training & inference config (uses pipeline_manifest.csv)
│   └── voice_gain_baseline.yaml   # Identical config (swaps ONLY to baseline_pipeline_manifest.csv)
├── scripts/
│   ├── 01_train_matched.py        # Reproducible training entrypoint with fixed seeds
│   ├── 02_verify_freeze.py        # Computes SHA-256 hashes for checkpoints & manifests -> freeze.txt
│   ├── 03_select_eval_items.py    # Appendix A deterministic SHA-256 sampler (30 sentences + 1 speaker)
│   ├── 04_run_inference.py        # Generates 30 system WAVs + 30 baseline WAVs and packages outputs
│   └── 05_bootstrap_score.py      # Appendix A 1,000-replicate bootstrap CI & gap-closed calculator
├── reproduce_part1.sh             # Single-command end-to-end reproduction script for code.zip
└── README.md                      # Setup, weight download links, and reproduction instructions
```

---

## 4. Critical Implementation Specifications

### A. Deterministic Selection (`03_select_eval_items.py`)
Do **not** use Python's `random` or `numpy.random`. Appendix A mandates exact UTF-8 SHA-256 sorting:

1. **Candidate IDs:** Pooled items from other teams must be formatted as `{team_id}/{item_id}`. Exclude all items belonging to your own `team_id`.
2. **Hash Input:** Exact UTF-8 bytes of `f"{seed}|{selection}|{item_id}"` (no spaces, no BOM, no trailing newline).
   * For sentences: `selection = "part1_sentences"`, `m = 30`.
   * For speaker: `selection = "part1_speaker"`, `m = 1`.
   * *(Note: If the organizers reject a sentence during validation and fewer than 30 remain, take all remaining valid sentences in hash order).*
3. **Sorting:** Convert the 64-character hex SHA-256 digest to an unsigned integer (`int(digest, 16)`) and sort ascending. Break ties by `item_id` in ascending UTF-8 byte order (`item_id.encode("utf-8")`).

```python
import hashlib

def select_appendix_a(seed: int, selection_name: str, candidate_ids: list[str], m: int) -> list[str]:
    scored = []
    for item_id in candidate_ids:
        payload = f"{seed}|{selection_name}|{item_id}".encode("utf-8")
        digest_int = int(hashlib.sha256(payload).hexdigest(), 16)
        scored.append((digest_int, item_id.encode("utf-8"), item_id))
    scored.sort(key=lambda x: (x[0], x[1]))
    return [item[2] for item in scored[:m]]
```

### B. Bootstrap Confidence Interval (`05_bootstrap_score.py`)
Use this exact protocol to compute your 95% CI in `evaluation.zip`:

1. Sort the $n$ evaluated sentences ($n = 30$) by their pooled ID (`{team_id}/{item_id}`) in ascending UTF-8 byte order (`0` to $n-1$).
2. Run replicates $r = 1 \dots 1000$. In each replicate, draw $j = 0 \dots n-1$ items with replacement:
   * Hash input: `f"{seed}|bootstrap|voice_gain|{r}|{j}".encode("utf-8")`
   * Selected index: `int(hashlib.sha256(payload).hexdigest(), 16) % n`
3. Compute the mean preference $x_r$ over the $n$ resampled sentences and store $\Delta_r = x_r - 0.5$.
4. Sort the 1,000 $\Delta_r$ values ascending. The 95% CI lower and upper bounds are at **zero-based indices `24` and `974`** (no interpolation).

```python
def bootstrap_voice_gain(seed: int, item_scores: dict[str, float]) -> dict:
    # item_scores maps "team_id/sentence_id" -> fraction of listeners preferring your system
    sorted_ids = sorted(item_scores.keys(), key=lambda s: s.encode("utf-8"))
    n = len(sorted_ids)
    vals = [item_scores[k] for k in sorted_ids]

    x_obs = sum(vals) / n
    b = 0.5
    diffs = []

    for r in range(1, 1001):
        draw_sum = 0.0
        for j in range(n):
            payload = f"{seed}|bootstrap|voice_gain|{r}|{j}".encode("utf-8")
            idx = int(hashlib.sha256(payload).hexdigest(), 16) % n
            draw_sum += vals[idx]
        diffs.append((draw_sum / n) - b)

    diffs.sort()
    ci_low, ci_high = diffs[24], diffs[974]
    g = (x_obs - b) / (1.0 - b)

    if ci_high < 0:
        level = 0
    elif ci_low <= 0 <= ci_high:
        level = 1
    elif g < 0.25:
        level = 2
    elif g < 0.50:
        level = 3
    else:
        level = 4

    return {
        "x": x_obs,
        "b": b,
        "gap_closed": g,
        "ci_95": [ci_low, ci_high],
        "level": level,
        "points": 2.5 * (level / 4.0),
    }
```

---

## 5. Verification & Anti-Disqualification Rules

* **Completeness Guarantee:** Before locking `outputs.zip`, run an automated assertion checking that all 30 final-system WAVs and all 30 baseline WAVs exist, are non-empty, uncorrupted mono WAV files, and match the exact IDs selected by `03_select_eval_items.py`. A single missing file drops all 5 points of Part 1 to **Level 0**.
* **Reproducibility Tolerance:** Judges re-run top teams' frozen code. Any automatic score must match your reported values within **2% relative error**.
* **Anonymity:** Ensure no file paths, script comments, audio metadata, or `README.md` text reveal your institute's name—use only your assigned **Team ID**.
* **Consent Compliance:** Do not use the pooled Part 2 speaker's voice in `demo.mp4` unless that speaker explicitly consented to demo usage; use a consenting speaker recorded by your own team (with a signed Appendix D form) for the demo video.
```

You can drop this directly into your repository and customize the script names or paths to match your training framework. Let me know if you also want the single-command `reproduce_part1.sh` wrapper or a pre-flight validation script to check `outputs.zip` before you lock its SHA-256 hash!