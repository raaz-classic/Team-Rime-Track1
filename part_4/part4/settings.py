"""Every seed and run setting that affects Part 4 outputs, in one place.

Model identities and revisions live in part4/models.py; evaluator weights and per-language
normalisation constants live in configs/*.json. scripts/make_freeze.py copies all three into
freeze/freeze_part4.txt and freeze/reproducibility_manifest.json.
"""

# --- seeds -------------------------------------------------------------------------------------
PROCESS_SEED = 0            # python random, numpy and torch, set at the start of every model process
UTMOSV2_SEED = 42           # UTMOSv2: torch/numpy seed before each fold and clip; fold checkpoints *_s42_*
ANCHOR_SEEDS = (11, 12)     # MMS-TTS renders of target/contrast sentences (minimal-pair calibration)
# Phonological-foil subsampling and the score tie-breaker use SHA-256 of the clip ID: no seed.
# The released PS seed is used only by the Appendix A bootstrap in scripts/score_part4.py.

# --- determinism -------------------------------------------------------------------------------
CUDNN_DETERMINISTIC = True
CUDNN_BENCHMARK = False
CUBLAS_WORKSPACE_CONFIG = ":4096:8"

# --- model settings ----------------------------------------------------------------------------
UTMOSV2_FOLDS = (0, 1, 2, 3, 4)
UTMOSV2_REPETITIONS = 3     # random crops per fold, averaged
WHISPER_GENERATION = {"num_beams": 1, "do_sample": False, "max_new_tokens": 220}  # greedy; no temperature/top-p/top-k
WHISPER_SCORING_BATCH = 8   # sentences scored per decoder pass (log-likelihoods are per sentence)
GPU_HALF_PRECISION = True   # Whisper and CTC models run fp16 on CUDA, fp32 on CPU

# --- audio and batching ------------------------------------------------------------------------
SAMPLE_RATE = 16000
MIN_SECONDS = 0.5           # shorter clips are zero-padded
MAX_SECONDS_REFERENCE = 120.0
CLIP_BATCH_SIZE = 1         # clips are processed one at a time, in manifest order
CHUNK_CLIPS = 300           # clips per cached chunk of a model stage (override: PART4_CHUNK)
