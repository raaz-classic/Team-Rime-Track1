# RUN_LOG

Every failed command and how it was fixed, plus key findings.

## Step 0: environment probe (2026-11-24)
- System Python is 3.9.6, with no brew, conda or ffmpeg. **Fix:** bootstrapped `uv` from PyPI into `.bootstrap/`,
  installed CPython 3.11.18 via `uv python install 3.11`, created `.venv` (Python 3.11.18).
- PDF page rendering failed (`pdftoppm` not installed). **Fix:** extracted the spec text with `pypdf`.
- Hardware: Apple M3, 8 cores, 8.59 GB unified RAM (about 1.4 GB free at probe time), MPS available, no CUDA, 29.9 GB free disk.
- Execution mode chosen: **LITE** (Apple MPS, no CUDA).
- HF login: **not logged in** (LocalTokenNotFoundError, HF_TOKEN env not set). Stopped to ask the user.
- Hub metadata (anonymous, no download):
  - kenpath/svara-tts-v1: public, 13.23 GB total (3 FP32 safetensors shards: 4.95 + 4.93 + 3.32 GB).
  - InterIIT-RIME/svara_4ksamples_finetuned: 401 RepositoryNotFound anonymously (private or missing).
  - InterIIT-RIME/svara_lora_finetuned_maithili: 401 RepositoryNotFound anonymously (private or missing).
  - ai4bharat/IndicF5: gated=auto, 1.41 GB.
  - ai4bharat/indic-conformer-600m-multilingual: gated=auto, 2.56 GB.
  - facebook/mms-1b-all: 29.19 GB repo, but only the base weights plus per-language adapters are needed.
- ffmpeg is absent. Plan: load audio with soundfile and pass arrays to the ASR models, so ffmpeg is not needed.

## Step 1: HF login check, second attempt
- The user reported being logged in, but `whoami()` still raised LocalTokenNotFoundError and `~/.cache/huggingface/token` does not exist,
  so the login did not register. Asked the user to retry. No token-dependent stage was run.
- Started work that needs no token: background snapshot_download of public `kenpath/svara-tts-v1` (user approved the 13.2 GB download),
  log in `logs/download_svara.log`.
- Installed deps with uv: transformers 5.24.0, torchaudio 2.11.1, speechbrain 1.1.2, torchmetrics 1.9.0, plus the rest. All import OK,
  including torchmetrics NISQA.

## Branch 2: text normaliser
- BUG: the number regex `\d[\d,]*` swallowed a trailing comma ("482910,"), so the Tamil OTP and PIN were read as cardinals
  ("நான்கு லட்சத்து ...") and the comma was dropped. `entity_check` still passed because it only checks self-consistency.
  **Fix:** grouping-aware regex `\d+(?:,\d{2,3})*`, plus a unit test asserting the exact digit-by-digit Tamil string.
- OTP/PIN acronyms were counted as code-mixing, which sent hi_00 to Svara. **Fix:** exclude normaliser-handled acronyms
  from the Latin-word count, so hi_00 is monolingual Hindi and goes to IndicF5 as the spec requires.

## HF login (third check) and repo inspection
- `whoami` OK (user logged in via the CLI; the token is never printed or stored by our code).
- InterIIT-RIME/svara_4ksamples_finetuned: **full fine-tuned checkpoint** (LlamaForCausalLM, BF16, single model.safetensors of 6.60 GB,
  `unsloth_version: 2025.10.4`), not a LoRA adapter (no adapter_config.json). README says only "use the provided inference.py".
  Training language(s) are **not documented**. Its inference.py defaults to a Maithili IndicConformer ASR and Whisper for en/hi/ta,
  which suggests Maithili-centric training, but that is an inference, not a fact.
- InterIIT-RIME/svara_lora_finetuned_maithili: also a **full merged checkpoint** (6.60 GB, BF16), despite "lora" in the name.
- Prompt format taken from `_build_clone_prompt` in inference.py (identical in both repos). Reference repetition_penalty there is 1.2.
- ai4bharat/IndicF5 and ai4bharat/indic-conformer-600m-multilingual: **403 GatedRepoError**. The user must accept the terms on each Hub page.
- IndicConformer languages: 22 Indic languages including `mai`; **no English**. The English held-out ASR will be a different model.
- Disk: about 13 GB free after the 13.2 GB FP32 base download.

## Svara feasibility timing (base, FP16, MPS)
- Load: 206 s; MPS allocated 6.61 GB; swap about 7 GB used during the run.
- Generation of <=420 new tokens with a 523-token prompt was still running after more than 10 minutes (see svara_timing.json when done).
- RESULT (svara_timing.json): 420 new tokens in 477.6 s = **0.88 tok/s**, i.e. about 93 s of compute per second of audio. MPS driver memory 7.44 GB.
  The run hit max_new_tokens (no EOS within 420 tokens).
- After the result was saved, the process aborted at interpreter exit with `c10::OutOfMemoryError: MPS command buffer execution failed:
  Insufficient Memory` inside the MPS allocator destructor. The unified memory is exhausted: 8 GB RAM with a 6.6 GB FP16 model.
- Projection for the LITE subset (11 sentences x 3 speakers; Svara handles en + mai = 5 sentences x 3 speakers): N=2 final + 1 baseline +
  2 fine-tune = 5 generations per pair x 15 pairs = 75 generations, at roughly 8-15 min each = **about 10-19 hours**. Asked the user how to scope it.
- convert_fp16.py: snapshot_download(local_files_only) raised IncompleteSnapshotError because example wavs were deliberately not downloaded. **Fix:** resolve the snapshot directory directly.
- Converted base Svara to FP16 (.cache/models/svara-tts-v1-fp16, verified tensor-exact vs fp16(src)); deleted the 13.2 GB FP32 HF cache (user-approved). Started the 6.6 GB 4k fine-tune download (user-approved).
- HF hub 2.x stores blobs in a shared hub/blobs/<xx>/ dir under non-LFS hash names; deleting the repo folder freed only 5 MB. **Fix:** deleted the 3 orphaned blobs matched by exact byte size to the kenpath FP32 shards and unreferenced by any snapshot symlink.

## Resemble-Enhance
- `import` failed: ModuleNotFoundError deepspeed (used only by training wrappers). **Fix:** `uv pip install --no-deps resemble-enhance`, plus its
  runtime deps and `deepspeed` built without ops (DS_BUILD_OPS=0).
- Its download() needs git + git-lfs. **Fix:** fetch `ResembleAI/resemble-enhance` enhancer_stage2/* with snapshot_download and pass run_dir.
- `TypeError: only 0-dimensional arrays can be converted to Python scalars` in lcfm/cfm.py (NumPy 2 vs `float(fsolve(...))`).
  **Fix:** idempotent one-line patch, scripts/patch_resemble_enhance.py.
- Timing on MPS: 10.6 s for a 5 s segment (including model load), under the LITE limit of 60 s, so enhancement is kept.

## Branch 1, first run (real data)
- Results: spk1_hi anchor 11.28 s, MOS 4.36; spk2_en 12.0 s, MOS 3.55 (no segment passed the gate, so the top-2 fallback was used); spk3_ta 12.0 s, MOS 3.87.
- Resemble-Enhance on spk1_hi seg0: ECAPA(raw, enhanced) = **0.468 < 0.85, REJECTED**, spectral-gate fallback used (0.974).
  It took 65.5 s for an 11.3 s segment. That time included model load and ran during the 6.6 GB download, so the LITE skip
  (>60 s/segment) kicked in for every later segment.
- PROBLEMS found and fixed (methodology, not threshold tuning):
  1. Whisper-medium ref_text was clearly wrong for Hindi (dual-ASR CER 0.22, WARNING). On MPS the primary is now whisper-large-v3
     (spec: large-v3 on GPU), with medium as the second opinion.
  2. 12 s anchors were truncated mid-word. Added `cut_at_pause` (quietest 40 ms frame in the last 40 % of the allowed span, 15 ms fade) plus a unit test.
  3. Enhancer timing now excludes the cached model load (warm call only).
- Re-running Branch 1.

## Branch 1, second run
- Warm-call enhancer timing: 25.1 s / 7.4 s / 8.0 s / 44.7 s per segment (spk1_hi), all under 60 s, so the LITE rule no longer skips it.
  ECAPA locks on spk1_hi: seg0 0.646 REJECTED, seg1 0.564 REJECTED, seg2 >= 0.85 ACCEPTED, seg3 0.087 REJECTED.
- CRASH: `MPS Insufficient Memory` in Whisper large-v3, because the functools.cache'd Resemble-Enhance model still held MPS memory.
  **Fix:** `release_enhancer()` (load_enhancer.cache_clear() + empty_cache) after the segment loop. Re-running.

## iCloud stall (root cause of slow imports)
- The third Branch-1 run hung for 10+ min at 0% CPU. `sample` showed it blocked in kernel `read()` during `import`.
  ~/Desktop is synced to iCloud (`~/Library/Mobile Documents/com~apple~CloudDocs/Desktop` exists), and **22,647 files in
  Desktop/Rime/.venv were dataless (evicted)**, so every import waited on iCloud downloads. This also explains the earlier slow imports.
- **Fix:** venv rebuilt at `~/.venvs/rime` (not synced); the FP16 Svara copy moved to `~/.cache/rime/models/` (same-volume rename);
  the ECAPA cache moved to `~/.cache/rime/ecapa`; the old Desktop .venv deleted. Code and outputs stay in Desktop/Rime/rime_tts.
  Tests: 36 passed (35 s vs 90 s before).
- Watcher bug: `pgrep -f preprocess_pipeline.py` matched the watcher's own command line. Now tracking the PID.
- Resemble-Enhance is stochastic (unseeded CFM sampler): spk1_hi seg0 lock 0.646 (run 2) vs 0.361 (run 3); seg1 0.564 REJECTED vs ACCEPTED. The current anchors come from unseeded run 3; the code now seeds it (torch.manual_seed) for future runs.

## Branch 1 run 3 (PID 12186) - FAILED on spk3_ta
- Command: `nohup ~/.venvs/rime/bin/python preprocess_pipeline.py --refs ../spk1_hi.wav ../spk2_en.wav ../spk3_ta.wav --mode LITE`
- Symptom: spk1_hi anchor ASR finished 03:36, but its baseline_ref_text.txt was not written until 06:25; spk2_en took until 07:14;
  spk3_ta then died with `torch.OutOfMemoryError: MPS command buffer execution failed: Insufficient Memory` inside Whisper beam search.
- Cause: the baseline transcription re-used whisper-large-v3 while whisper-medium was still cached on MPS (both resident,
  ~4.5 GB FP16 on 8.6 GB unified memory) -> heavy swap, then OOM.
- Fix: preprocess_pipeline.py now runs large-v3 on anchor + baseline, releases it, then runs medium, then releases it.
  Only one Whisper is resident at a time. All three speakers are re-run (enhancer now seeded) so anchors are reproducible;
  run-3 anchors are discarded.

## Branch 1 run 4 (PID 17648) - spk3_ta stalled, killed
- spk1_hi and spk2_en completed in ~3 min each with the one-Whisper-at-a-time fix (reports 07:36, 07:39).
- spk3_ta: whisper-large-v3 loaded at 07:40, then the process sat in state `UN` (uninterruptible wait) at ~2% CPU with
  4 MB resident for 14 min; `vm.swapusage` showed 6.4 GB / 7.2 GB used -> swap thrashing.
- Cause: memory of models released after earlier speakers (enhancer, NISQA, ECAPA, SNAC) is not returned to the OS
  quickly enough within one process on 8 GB unified memory.
- Fix: `preprocess_pipeline.run_speakers()` now runs each speaker in its own subprocess (`--one`); run_all.py uses it.
  spk1_hi/spk2_en reports from run 4 kept (same code, seeded enhancer); spk3_ta re-run alone.

## Svara stages (PID 19042) - FAILED: MPS OOM on first generation
- Command: `nohup caffeinate -i ~/.venvs/rime/bin/python run_all.py --refs ... --mode LITE --stages svara_ft svara_base`
- Both svara_ft (fine-tune, loaded in 125 s) and svara_base (FP16, loaded in 91 s) died inside `model.generate` with
  `torch.OutOfMemoryError: MPS command buffer execution failed: Insufficient Memory`. stage_status.json records NOT EXECUTED.
- Cause: ~3.3B params (157k vocab) = ~6.6 GB FP16 of wired MPS memory on an 8.6 GB Mac while other apps (Claude app,
  Chrome, Safari, WebKit) held ~2.5 GB resident. The earlier timing run (svara_timing.json, peak 7.4 GB) fit with fewer apps open.
- Pending: re-run with other apps closed.

## IndicF5 install
- `ImportError: ... requires the following packages that were not found: f5_tts` -> installed the model card's official
  package `git+https://github.com/ai4bharat/IndicF5.git` with `--no-deps` (keeps torch/transformers/numpy pins).
- Then `No module named 'jieba'` / `'wandb'` / `'datasets'` / `'cached_path'` (imported by f5_tts training code):
  installed jieba, pypinyin, wandb, datasets under a constraints file pinning torch/transformers/numpy/hub;
  `cached_path` conflicts with huggingface_hub 2.4 -> installed `--no-deps` (unused by our inference path).
- pydub added (IndicF5 forward uses it; WAV I/O works without ffmpeg).
- WANDB_MODE=disabled set in engines.py.
- `AutoModel.from_pretrained(..., trust_remote_code=True)` -> `RuntimeError: Tensor on device cpu is not on the expected
  device meta!` (transformers 5 meta-device init vs INF5Model.__init__ building Vocos). Fix: build the remote class via
  `get_class_from_dynamic_module("model.INF5Model")`, load model.safetensors with `strict=True` (447 tensors), unwrap torch.compile.
- `ImportError: TorchCodec is required for load_with_torchcodec` (torchaudio 2.11 in f5_tts.infer_process). Fix: replace
  `torchaudio.load` inside f5_tts.infer.utils_infer with a soundfile reader returning the same (tensor[C,T], sr).
- Smoke test: spk1_hi/hi_00 generated on MPS in 49.1 s for 11.36 s audio, peak 2.35 GB (not a reported metric).

## IndicF5 stage (PID 19858) - FAILED after 2 generations: `FileNotFoundError: 'ffprobe'`
- Same job (spk1_hi hi_00 baseline) succeeded when re-run alone, so the failure was intermittent.
- `ls -lO outputs/anchors/spk1_hi` showed `compressed,dataless` on files written ~1 h earlier: iCloud "Optimize Mac Storage"
  evicts files under ~/Desktop. pydub's WAV reader raised on the evicted file and silently fell back to ffprobe (not installed).
- Fix 1: outputs/ and logs/ moved to ~/rime_work/ (verified same file list and sizes) and replaced by symlinks; iCloud syncs
  only the link, so the data is never evicted. Paths in code are unchanged.
- Fix 2: engines.py routes pydub WAV reads through soundfile (identical PCM16 decoding), so a real read error is no longer
  masked as a missing ffprobe.

## Svara MPS OOM, second attempt (2026-11-24 10:17–10:22 IST): FP16 -> int8 weight-only on MPS
* Command: `logs/chain_svara.sh` -> `run_all.py --mode LITE --stages svara_ft svara_base` (started automatically
  after IndicF5 exited; Chrome/Safari closed).
* Failure: the fine-tune loaded in 123.8 s, then the first `generate` failed with
  `torch.OutOfMemoryError: MPS command buffer execution failed: Insufficient Memory (kIOGPUCommandBufferCallbackErrorOutOfMemory)`.
  The earlier one-shot timing run (logs/time_svara.log) only got through with `mps_driver_gb` = 7.44 on an 8.59 GB machine,
  so FP16 (6.6 GB of weights) is not reliably wired-resident. Log kept as `logs/svara_oom_fp16.log`; the svara_base
  attempt that had started loading was killed by hand (it would have hit the same limit).
* Fix: `engines.Int8Linear`: on MPS only (`engines.svara.mps_int8_weights: true`), every `nn.Linear` (incl. lm_head;
  the tied input embedding stays FP16) is stored as symmetric per-output-channel int8 with FP16 activations, using
  `torch._weight_int8pack_mm`. Micro-check on MPS (8192x3072): max abs error 0.042 vs max |y| 5.46; 0.32 ms vs 0.53 ms
  FP16 per matmul. Unit test `tests/test_int8_linear.py` (rel. error < 2 %). `torch.mps.empty_cache()` after each
  generation. Candidate JSONs record `"weights": "int8 weight-only"`. **This is a deviation from FP16/BF16 inference**
  and is listed as a limitation; the CUDA/FULL path (`scripts/gpu_full_run.sh`) is unchanged (BF16).
* Follow-up failure (10:25 IST): `RuntimeError: Expected N % 32 == 0 && K % 32 == 0` from `_weight_int8pack_mm` on the
  lm_head (N = 156940). Fix: Int8Linear zero-pads output rows to a multiple of 32 (156960) and slices the result;
  test extended to N = 100. MPS check on a 3072x156940 layer: max rel. error 0.0042. Log: `logs/svara_int8_n32.log`.

## Maithili Svara clips all hit the token cap: Indic character-count bug (2026-11-24 10:50 IST)
* Symptom (from `logs/svara.log`): every Svara `mai_00` generation that did not stop early ended at exactly 573 new
  tokens (`eos=False`, 6.91 s), for svara_ft and svara_base alike.
* Cause: the per-generation cap `max_s = min(Tmax, 1.6 * chars * s_per_char)` counted characters with
  `str.isalnum()`, and `guards.duration_bounds` used `re.sub(r"[\s\W_]", "")`. Both drop Unicode category M (vowel signs,
  virama), so the mai_00 text counted 45 characters instead of 70. This is a counting bug, found before rerank/evaluate
  had produced any score; no threshold value was changed.
* Fix: `guards.char_count` (Unicode L*/N*/M*), used by both; test `tests/test_char_count.py`. The 12 capped Maithili
  candidates were moved (not deleted) to `outputs/superseded/mai_capbug_2026-11-24/` and regenerated.
  The guard bounds for Hindi/Tamil IndicF5 candidates are now computed with the corrected count as well.
* Regeneration result (10:50–11:03 IST, `logs/svara_mai.log`): with the corrected cap (851 tokens / 10.33 s) several
  Maithili candidates reached EOS at 6.06–9.73 s, while others still ran to the cap (`eos=False`), and two stopped
  at 0.09 s / 0.34 s. No further change was made; guards and rerank decide.

## Rerank crash: NISQA input length limit (2026-11-24 11:15 IST)
* Command: `run_all.py --mode LITE --stages rerank evaluate report` (log `logs/post_nisqa_crash.log`).
* Failure: `RuntimeError: Maximum number of mel spectrogram windows exceeded` in torchmetrics NISQA on
  spk2_en ta_07 (IndicF5 candidates of 57.86 s / 60.49 s). NISQA v2 accepts at most 1300 windows x 4 x 10 ms = 52 s.
  The exception was not caught, so rerank/evaluate/report left no status entry.
* Fix: `audio_utils.nisqa` scores audio in ceil(dur/40 s) equal chunks with a duration-weighted mean (`nisqa_chunks`
  is recorded when > 1); rerank/evaluate/report are now wrapped like the engine stages (`NOT EXECUTED - <error>`).
* Root cause of the 60 s outputs (not fixed, reported as a limitation): `f5_tts/infer/utils_infer.py:450-451` sets
  the output duration from the **UTF-8 byte** ratio of gen_text to ref_text. Devanagari/Tamil are 3 bytes/char and
  Latin 1, so an English reference (spk2_en) gives Hindi/Tamil outputs roughly 3x too long.

## IndicF5 duration rule fixed; all 54 IndicF5 candidates regenerated (2026-11-24 12:20 IST)
* User asked for the byte-length duration bug to be fixed (see "Rerank crash" above).
* The 11:16 rerank rerun was stopped at 12:20 (kill -9; it had been in `UN` state with 4.7/6 GB swap used, 8-18 min
  per sentence on the long spk2_en clips; log `logs/post_thrash_stopped.log`). Its results were going to be
  superseded anyway.
* Fix: `engines._patch_f5_duration` (config `engines.indicf5.char_duration: true`) re-compiles f5_tts
  `infer_batch_process` with `ref_text_len`/`gen_text_len` = `guards.char_count` instead of UTF-8 byte length; nothing
  else changes. Test `tests/test_f5_duration_patch.py`. Each candidate JSON records `duration_rule`.
* Predicted effect on the generated-part length (char rule / byte rule, from the candidate JSONs): spk2_en hi/ta
  0.377-0.553; same-script finals 0.932-1.056; other baselines up to 1.445. To keep one rule across the experiment,
  all 54 IndicF5 candidates were regenerated. The old ones and the old finals were moved (not deleted) to
  `outputs/superseded/indicf5_bytedur_2026-11-24/`.
* Rerank now calls `au.free_memory()` after each sentence.
* Chain: `logs/chain_fix.sh` (IndicF5 -> rerank/evaluate/report in a separate process).

## Report-text corrections after the final evaluate (2026-11-24 15:00 IST)
* `evaluate.py` wrote a hard-coded sentence claiming no anchor contained enhanced audio. `preprocess_report.json`
  shows enhanced segments inside the anchors (spk1_hi seg3, spk3_ta seg0 and seg2). The note is now derived from the
  report (`_enhance_note`) and states that the Final-minus-Enhance system was NOT EXECUTED.
* `report.py` counted 5 "enhanced segments used", including enhanced segments that were not selected for an anchor;
  it now counts the 3 that are in the anchors.
* `report.py` now prints the WavLM negative control next to the 0.85 KPI (raw refs of different speakers already reach
  0.927).
* `run_all.py`: engine_memory.json now also records the Svara weight format. The existing file from this run says
  `"dtype": "float16"` for Svara; the weights were int8 (see `logs/svara.log`: "197 Linear layers -> int8").
* Re-ran `run_all.py --mode LITE --stages evaluate report` (log `logs/post_eval2.log`): evaluate EXECUTED (204 s).

## Delivery (2026-11-24 15:20 IST)
* `python -m pytest -q tests`: 40 passed (35 s).
* Removed two empty iCloud artefact folders (`outputs 2/`, `logs 2/`, both 0 B) with `rmdir`.
* Zip: `../rime_tts_submission.zip` (100 MB; symlinks followed; `outputs/superseded/*.wav` excluded, their JSON kept).
* Secret scan: `grep -rIE 'hf_[A-Za-z0-9]{30,}'` over the code tree, `~/rime_work/` and the unzipped archive: 0 hits.

## Completing the LITE matrix: Svara on en_04, en_07, mai_07 (2026-11-24 15:30 IST)
* User asked to run the 9 NOT-EXECUTED cells. `lite.svara_subset` -> [en_00, en_04, en_07, mai_00, mai_07].
* Chain `logs/chain_svara9.sh`: svara_ft + svara_base (checkpointed, only the new jobs) -> rerank/evaluate/report.

## Ensemble across engines (user decision, 2026-11-24 ~15:50 IST)
* User: Svara is placed mainly for Maithili, but it should not be restricted to it; if Svara beats IndicF5 on any
  sentence in any language, use it ("it's an ensemble").
* Change: `engines.ensemble: true`. Both engines now generate N candidates for every sentence. The router engine's
  are variant `final`; the other engine's are `final_alt`. Rerank pools both (guards -> L_rerank) and records the
  winning engine (`selected_engine` in selections.json, `cand_engine` in rerank_scores.csv). New ablation system
  `single_engine` = best-of-N of the router engine alone, scored with the same pooled L_rerank.
  Test `tests/test_ensemble_jobs.py`.
* The chain `logs/chain_svara9.sh` was stopped before its rerank step (only the bash parent; the Svara generation
  PID 30343 kept running). New chain `logs/chain_ensemble.sh`: Svara (alt + remaining) -> IndicF5 (alt) ->
  rerank/evaluate/report -> pytest -> LaTeX report.
* User note on the WavLM negative control: the three reference clips are similar-sounding voices, so a high
  cross-speaker similarity is expected and not treated as a problem. The data is still reported.
* Clarification (user, 16:10 IST): `InterIIT-RIME/svara_4ksamples_finetuned`, the Svara model used since last night,
  IS the task owner's Maithili fine-tune. The separate repo `InterIIT-RIME/svara_lora_finetuned_maithili` (a full
  6.6 GB checkpoint) is not needed and was not downloaded; no cache was deleted. Report wording corrected ("no
  Maithili LoRA" was wrong as a limitation).

## Validation against the PS + improvements (2026-11-24 17:15-17:35 IST)
* Read the full PS (`Rime (1).pdf`; text via PDFKit, since poppler isn't installed). The Part 2 automatic measures are
  WavLM-SV(enrollment, output) and Whisper-large-v3 CER with NFC/lowercase/no-punctuation/collapsed-whitespace.
  Our held-out eval used IndicConformer/wav2vec2. Added `evaluate.official_part2` -> `part2_scorecard.json` and
  `part2_official.csv` (hi/ta/en equal-weight mean; Maithili listed, scored by PS Part 1 listeners). Tests:
  `tests/test_ps_metrics.py`.
* Rerank fix: Whisper hypothesis -> Branch-2 spoken form before CER (`rerank.spoken_form`). Correct-audio example:
  hi_00 CER 0.433 -> 0.030, en_00 0.597 -> 0.000. Applied before this run's rerank stage started.
* New-voice inputs: `--ref-lang`, `--sentences-file`, `--text/--text-lang`, `--out`. The reference language no longer
  defaults to Hindi. The evaluation cross-lingual flag comes from preprocess_report.json. `resolve_mode` probes when
  env.json is missing. Tests: `tests/test_new_voice_inputs.py`.
* MMS-CTC Maithili rerank term behind `rerank.use_mms_for_maithili: false` (never executed).
* `scripts/gpu_full_run.sh` rewritten for a local NVIDIA GPU (A4000): FULL mode, `--out outputs_full`, own refs and
  sentences. Not executed (no CUDA here). `bash -n` syntax check passed.
* Test suite: 45 passed (43 + leakage/secret 2).
* Speed (user asked for it faster, 17:35 IST): profiled one 25.6 s candidate (pYIN 6.3 s, NISQA 5.0 s on CPU; Whisper on
  MPS is the rest). Added an exact disk cache for the CPU terms (`rerank._cached`, key = SHA-1 of the float32 samples)
  and `scripts/precompute_rerank_cpu.py`, run on CPU while IndicF5 used the GPU. Results are identical by
  construction; only the wall time changes.
* NISQA raised 'Input signal is too short' on a 0.09 s Svara candidate (precompute). au.nisqa now returns the scale minimum (1.0) with nisqa_too_short=True for < 0.5 s audio, instead of crashing a rerank group.
- 2026-11-24 evaluate crashed on <0.1 s clip (spk2_en mai_07 final_minus_rerank): WavLM TDNN 'Kernel size can't be greater than actual input size'. Fix: evaluate.py records WavLM NaN + too_short_for_wavlm=True for clips < 0.5 s; re-ran stages evaluate report.
- 2026-11-24 Guard fallback bug (spk2_en mai_07): all 4 candidates failed guards; `select_survivors` ranked by failure COUNT, tie-break clip_frac, so it kept a 2.8 s truncated Svara clip (held-out CER 0.993) over full-length IndicF5 clips that failed only on 0.004-0.011 % clipped samples. Fix: rank by number of content failures (anything but clipping) first. Router-engine-only ablation gets that engine's own fallback when none of its candidates survive. Added `--rerank-only SPK:SID` (merges into the existing rerank files) and re-ranked only that cell; old selection kept in outputs/reports/selections.before_fallbackfix.json. Regression test in tests/test_ensemble_jobs.py. No threshold changed.
- 2026-11-24 The second single-cell re-rank hung for 20 min inside Whisper-large-v3 on MPS (main thread in MPSStream::commitAndWait, 4 % CPU, 5.2 GB of 6 GB swap used; the first one took 73 s). Killed and re-ran.
- 2026-11-25 English reranker fix. Official Whisper score card showed the ensemble's English CER worse than the single engine (median 0.807 vs 0.407). Cause, read from rerank_scores.csv (the reranker's own terms, not held-out data): `normalization: minmax` rescales each term per sentence, so one garbage candidate (rerank-Whisper loop, CER 11.3 on spk2_en en_04) squashed the CER gap between the other takes (0.885 vs 0.221 -> 0.06 vs 0.00) and ECAPA decided alone; IndicF5 has higher ECAPA but poor English. Fix: `normalization: absolute` (rerank.ABS_SCALE: 1-cos, CER, (5-MOS)/4 each clipped to [0,1]; prosody/3, where 3.0 is prosody_loss's own failure value). Weights unchanged (0.40/0.30/0.20/0.10), no threshold changed. Applied with `run_all.py --stages rerank --rescore` (re-selects from the stored raw terms, nothing re-measured): 7/33 picks changed (3 English IndicF5 -> Svara; 4 same-engine take swaps). Re-evaluated only the 8 changed cells with `--eval-only` (merge). Old results: outputs/superseded/minmax_rerank_2026-11-25/. CAVEAT: the rule was changed after seeing results on these same 33 cells, so the post-fix numbers are not an independent test; and Whisper-large-v3 is also the reranker's ASR, so the official Whisper CER is not held-out (IndicConformer/wav2vec2 CER is). The A4000 FULL run (36 sentences, new sentences unseen during the fix) is the clean check.
- 2026-11-25 Delivery. FINAL_REPORT.md rewritten for the ensemble run (33/33 cells, reranker fix, PS Part 2 score card, A4000 plan); report/rime_report.pdf rebuilt (18 pages). Zip: `../rime_tts_submission.zip` (226 MB; symlinks followed; excluded outputs/superseded/**/*.wav, outputs/cache, __pycache__, *.pid, .env, *.token; candidate audio included, now both engines' takes). Previous zip moved to ~/rime_work/rime_tts_submission_2026-11-24.zip. Secret scan `grep -rIEo 'hf_[A-Za-z0-9]{30,}'` over the code tree, ~/rime_work and the unzipped archive: 0 hits; tests/test_leakage_and_secrets.py passes; full suite 47 passed.
- 2026-11-29 English CER round (user request). (a) Reranker Whisper loop guard: `audio_utils.transcribe(..., loop_guard=True)` re-decodes with no_repeat_ngram_size=5 when the transcript's gzip compression ratio > 2.4 (Whisper's own default threshold). On the stored rerank transcripts it flags 7/94: 5 English loops (CER 6.9-11.6) and 2 long Tamil ta_07 takes (CER 0.03-0.05, ratio 2.42-2.74). Evaluation keeps the plain decode. (b) Svara English temperatures 0.2 cooler: `svara.temperatures_by_lang.en = [0.5, 0.6, 0.4, 0.7]` (was [0.7, 0.8, 0.6, 0.9]). English Svara final + base_svara takes regenerated (old ones and the pre-change reports in outputs/superseded/en_svara_temp07_2026-11-29/); IndicF5 English takes and the Iteration-1 baseline unchanged; N=2 unchanged. Re-ranked and re-evaluated the 9 English cells plus spk1_hi/spk3_ta ta_07 (loop-guard flagged). Same 33 sentences as before, so again not an independent test.
- 2026-11-29 Rerank of the 11 cells stalled after 9 (Whisper on MPS paging: 15 s CPU in 22 min; results are only written at the end, so nothing was saved). Killed; run_rerank now checkpoints after every cell in --rerank-only mode; restarted.
- 2026-11-29 Result of the cooler-English-Svara test, measured on the 4 English cells that finished re-ranking before the Mac ran out of memory (held-out CER, final): spk1_hi en_00 0.176->0.445, en_04 0.197->0.164, en_07 0.900->0.906, spk2_en en_00 0.176->0.143; mean 0.362->0.414 (WORSE); similarity 0.961->0.959. Cooler sampling gave more no-EOS / truncated takes (one c0 take 0.43 s). REVERTED: temperatures_by_lang = {}; previous English takes, finals and reports restored from outputs/superseded/en_svara_temp07_2026-11-29/; the rejected takes and partial reports kept in outputs/superseded/en_svara_temp05_rejected_2026-11-29/. Current results = the 2026-11-25 results (English held-out CER 0.394). The Whisper loop guard stays in the code (rerank only, off the evaluation path) but its effect on the stored takes was not measured (re-ranking stalled on memory; Safari/VS Code closed by the user did not unstick the running process).
- 2026-11-29 English fixes (after the transcript analysis: 3 of 9 English finals were broken - spk1_hi en_07 Svara truncated at the 1400-token cap (CER 0.90), spk3_ta en_00/en_07 IndicF5 babble (0.68/0.71); the other 6 average 0.21). (a) Svara clause splitting: texts expected longer than `svara.split_above_s: 8.0` s are generated clause by clause (balanced chunks, never splitting inside a digit group, fragments < 2.5 s merged) with the same reference prompt and joined with 0.12 s pauses (`run_all.split_clauses`, `run_all.svara_generate`); Iteration-1 baseline is not split. Of the 9 built-in English sentences, en_04, en_07, en_08 split into 2 chunks. (b) English digit grouping: long digit runs read in groups with a pause (`text.digit_group_langs: [en]`; 10 digits 5+5, 6 digits 3+3). Tests: 50 passed. SMOKE TEST (held-out wav2vec2 CER, spk1_hi en_07, fine-tuned Svara, int8 on MPS, 2 takes, scratchpad only - outputs/ untouched): old takes 0.983 (2.2 s) and 0.900 (6.5 s); new takes 0.594 (10.8 s) and 0.300 (22.9 s). One sentence, one speaker: not a full evaluation. The full English re-run is left for the A4000 FULL run (user will provide SSH access).
- 2026-11-29 English run with the fixes (user targets: similarity around 0.975, other CERs unchanged, English CER <= 0.2). Normaliser re-run: only en_00 and en_07 changed (digit grouping); hi/ta/mai texts identical. Old English takes and reports moved to outputs/superseded/en_presplit_2026-11-29/. Regenerating for the 9 English cells: Svara fine-tune 4 takes (`n_candidates_override: {LITE: {svara: {en: 4}}}`, FULL's N; temperatures unchanged [0.7, 0.8, 0.6, 0.9]) with clause splitting; IndicF5 2 takes for en_00/en_07 (text changed; en_04 IndicF5 takes kept); base Svara c0 for the ablation. Then rerank per cell (one process each), evaluate the 9 cells. hi/ta/mai cells are not touched.
- 2026-11-29 Full English re-run stopped at the user's request (too slow); old English takes restored; `n_candidates_override` removed. Scan of all 96 Svara takes (every language): 19 ended at a length limit without EOS - 12 at the fixed 1400-token cap (17.07 s; hi_07, ta_04, ta_07, mai_07, en_07) and 7 at the per-text limit; 2 of them were finals (spk2_en hi_07, spk2_en en_07). spk1_hi en_07 (worst English clip) was NOT capped: Svara stopped early (2.2 s / 6.5 s). Fix: `svara.max_new_tokens: null` (no fixed cap; per-text limit 1.6 x expected duration kept) + clause splitting. Regenerated only the 13 capped final/final_alt takes plus spk1_hi en_07 c0/c1 (15 takes; old ones in outputs/superseded/capped_takes_2026-11-29/; baseline and base_svara takes not regenerated), re-ranked the 11 affected cells, held-out evaluation only (official Whisper card skipped for speed: RIME_SKIP_OFFICIAL).
- 2026-11-29 No-regression rule (user): the 15 old takes were put back into the candidate pool as c2/c3 (json field restored_old_take), so each re-ranked cell chooses from a strict superset of its previous pool. This guarantees the reranker's own score L can only stay equal or improve; it does NOT guarantee the held-out metrics, and finals are never chosen by held-out scores (that would leak the evaluator).
- 2026-11-29 Scope cut for speed (Hindi Svara alt take took 404 s): only spk1_hi en_07 c0/c1, spk2_en en_07 c1, spk2_en hi_07 c1 regenerated (+ spk1_hi hi_07 c0 already done); the other 10 capped alt takes restored at their original index (IndicF5 won those cells). Cells re-ranked: spk1_hi hi_07, spk1_hi en_07, spk2_en en_07, spk2_en hi_07.
- 2026-11-29 Rerank of the 4 cells stalled twice on the Mac (Whisper-large on MPS, ~6 GB process; other apps' web content ~2.2 GB). Stopped. selections.json / finals / eval_scores unchanged (the 25 Nov results); the 4 new split takes (spk1_hi en_07 c0/c1, spk2_en en_07 c1, spk2_en hi_07 c1, plus spk1_hi hi_07 c0) and old takes as c2/c3 stay in outputs/candidates for re-ranking on the A4000.
- 2026-11-29 User listening: some finals stop before the end of the sentence and some words sound like a different voice. Transcript-tail check on the finals (rerank Whisper hyps): truly incomplete finals = spk2_en en_07 and spk2_en hi_07 (both Svara takes cut at the 1400-token cap) and spk1_hi en_07 (Svara stopped early at 6.5 s); spk3_ta en_00/en_07 are IndicF5 babble; the other flags were false alarms (Whisper writes "2026" as digits; Maithili spelling). Changes: (1) `rerank.reject_svara_no_eos`: a Svara take without end-of-speech is a guard failure; (2) ECAPA term = 0.5 x whole-clip cosine + 0.5 x 10th-percentile cosine over 2 s windows (hop 1 s) (`rerank.ecapa_window`); (3) per-chunk EOS retries in generation (`svara.chunk_eos_retries: 2`, for the A4000); (4) Whisper transcripts cached by audio hash (seeded with the 94 stored rerank transcripts) so re-selection needs no Whisper on the Mac; (5) a single guard-fallback survivor is kept without scoring; (6) fallback order: unsupported script first (IndicF5 on Latin text = babble that passes signal checks), then content failures, loop, |log(duration/expected)|, clipping. Re-ranked all 33 cells from cache (the 5 untranscribed new split takes were held aside and are back in outputs/candidates for the A4000). Audio changed in 3 finals: spk2_en hi_07 Svara cut-off -> IndicF5 complete (held-out CER 0.117 -> 0.000, WavLM 0.974 -> 0.977); spk3_ta hi_04 (CER 0.055 -> 0.045, WavLM 0.987 -> 0.991); spk3_ta ta_07 (CER 0.004 -> 0.004, WavLM 0.991 -> 0.987). Totals: WavLM mean 0.971 -> 0.971 (33/33 >= 0.85); CER hi 0.053 -> 0.039, ta 0.014 -> 0.014, en 0.394 -> 0.394, mai 0.043 -> 0.043; Tamil mean WavLM 0.973 -> 0.972. Both en_07 cells keep their previous audio (the incomplete takes remain the best transcribed option on the Mac). Official Whisper card not re-run (RIME_SKIP_OFFICIAL).
- 2026-11-29 A4000 setup (server `a4000`, RTX A4000 16 GB, driver CUDA 12.2, Ubuntu). Conda env ~/miniconda3/envs/rime (Python 3.11.18, conda-forge). torch 2.15.0 has no CUDA-12.x wheel (cu126/cu128 indexes stop at 2.14.1/2.11.0; PyPI 2.15.0 is cu132, `cuda.is_available()` False on this driver) -> installed torch 2.14.1+cu126 + torchaudio 2.11.0+cu126 (deviation from the Mac's 2.15.0), pinned with a constraints file for the other requirements. First FULL launch used the spectral-gate fallback because resemble-enhance (installed --no-deps) missed `hjson`; stopped within 2 min, outputs_full deleted, installed hjson + ninja + py-cpuinfo, verified imports, relaunched. tests/test_ensemble_jobs.py assumed outputs/reports/normalized_text.json exists (fails on a fresh checkout and would abort gpu_full_run.sh) -> builds the table in memory when missing. 51/51 tests pass on the A4000. HF login done by the user on the server; access to IndicF5, IndicConformer, Svara fine-tune and base confirmed. FULL run launched with `SKIP_INSTALL=1 bash scripts/gpu_full_run.sh` (setsid/nohup), output ~/rime/full_run.out on the server.

## 2026-11-30 — A4000 FULL run results, English intelligibility gate (post-hoc)

* FULL run on the A4000 finished (svara_ft 17833 s, svara_base 2577 s, indicf5 9188 s, rerank 2901 s). The first evaluate
  failed: IndicConformer returned nothing for every Hindi/Tamil/Maithili row while its model was being downloaded for the
  first time, and plotting crashed because `outputs_full/plots/` did not exist. Fixes: `evaluate.py` creates the plots
  folder and logs IndicConformer exceptions. The evaluate stage was re-run (1506 s, EXECUTED).
* Results (held-out): similarity 0.967, 108/108 ≥ 0.85; CER hi 0.059, ta 0.047, en 0.371, mai 0.124. Official card:
  Part 2 similarity 0.9617, Whisper CER 0.5378. English official mean 1.226, driven by two Whisper loops (CER 16.5 and
  8.2) on unintelligible IndicF5 picks. 0 finals on no-EOS takes, 0 fallback cells.
* Diagnosis: 7/27 English finals were IndicF5 takes with high ECAPA (0.64–0.86) but rerank-Whisper CER 0.68–0.79; the
  0.40 voice weight outweighed the 0.30 ASR weight.
* Change (user approved, post-hoc — chosen after seeing these results, so not an independent test):
  `rerank.intelligibility_gate: {langs: [en], max_whisper_cer: 0.30}` in `rerank.pick`. An English take must reach
  rerank-Whisper CER ≤ 0.30 before the weighted score decides; if none does, the lowest-CER takes compete. Threshold
  set once, not tuned. Tests: `tests/test_intelligibility_gate.py` (53 pass).
* Dry run from stored rerank terms (no audio re-measured): 7 English cells change, all IndicF5 → Svara. Rerank-Whisper
  CER over the 27 English cells 0.324 → 0.250; ECAPA mean 0.623 → 0.555. Held-out and official scores for the new
  picks: NOT EXECUTED yet — the A4000 became unreachable over SSH (connection timeout) before `--rescore` ran.
* 2026-11-30 11:20 IST: server reachable again. `--rescore` on the A4000 changed the same 7 English cells (all IndicF5 →
  Svara), then re-evaluated all 108 outputs (1383 s). Official English Whisper CER 1.226 → 0.338; Part 2 CER 0.538 →
  0.242; Part 2 similarity 0.9617 → 0.9605; held-out English CER 0.371 → 0.318, similarity 0.953 → 0.949. One English
  clip (spk1_hi en_06, tongue twister) still makes the official Whisper loop (CER 2.16). Pre-fix results kept in
  `outputs_full/superseded/pre_en_gate_2026-11-30/`. Report rebuilt (`report_outputs_full/rime_report.pdf`, 19 pages);
  FINAL_REPORT.md rewritten around the FULL run.
# 2026-12-02 Appendix A selection/bootstrap audit
- Added `reproducibility.py` and `scripts/appendix_a_part2.py` for deterministic pooled Part 2 selection and paired 1,000-replicate confidence intervals per the Rime PS Appendix A. Added focused regression tests and README/audit instructions. The organizer seed and pooled items are not in this checkout, so official selection/CI remain NOT RUN.
- Test command `~/.venvs/rime/bin/pytest -q tests/test_reproducibility.py` initially failed 1/5 because an exact float comparison expected `0.3` but Python produced `0.30000000000000004`. Fixed the test assertion to use `pytest.approx`; no production-code change was needed for this failure.
- Full-suite command `~/.venvs/rime/bin/pytest -q` failed during collection: Numba could not create a librosa cache under the protected venv (`RuntimeError: no locator available`). Rerun with `NUMBA_CACHE_DIR=/tmp/rime_numba_cache` to keep cache writes outside installed packages.
- Full-suite rerun with `NUMBA_CACHE_DIR=/tmp/rime_numba_cache` first reported 57 passed, 1 failed: `test_custom_sentences_and_out_dir` could not write through the checkout's `logs/` symlink (`PermissionError`). Updated `run_all.setup_logging()` to fall back to console-only logging when the log file path is unavailable; the subsequent full rerun passed.
- Verification after the logging fallback: `NUMBA_CACHE_DIR=/tmp/rime_numba_cache ~/.venvs/rime/bin/pytest -q` -> 58 passed. `py_compile` and CLI help passed. CLI smoke with temporary synthetic CSV fixtures wrote 75 selected fixture items and a bootstrap JSON; these are implementation checks only, not Rime evaluation results.
- Final verification after replicate-range and pooled-ID validation: `NUMBA_CACHE_DIR=/tmp/rime_numba_cache ~/.venvs/rime/bin/pytest -q` -> 58 passed in 111.22 s.
- PDF extraction attempts: `pypdf` is absent from both system Python and the project venv, `pdftotext` is not installed, and installing `pypdf` failed because network/DNS is unavailable. A Swift/PDFKit attempt also failed because the local Swift compiler/SDK versions mismatch and its module cache is restricted. Used macOS `osascript -l JavaScript` with PDFKit instead; successfully extracted the Appendix A pages and End-Term requirements. An initial JXA print call failed because `$.puts` is not an API; corrected by returning an expression / writing extracted text with `NSString`.
- Read-only process inspection with `ps` was denied by the desktop sandbox (`Operation not permitted`); it was unnecessary for the test result and caused no project changes.
- End-Term guideline review: local 19-page report exceeds the allowed 8-page main report plus 4-page appendix (references excluded); noted in `REPRODUCIBILITY_AUDIT.md`. No `.git` or local `freeze.txt` found; official freeze status cannot be verified from this checkout.

## 2026-12-02 — Part 2 audit, freeze preparation, reproducible setup

- Read the supplied End-Term Submission Guidelines and Rime PS with PDFKit; extracted all 10 guideline pages and all 51 PS pages to temporary text for requirement review. Initial `pypdf` extraction failed because `pypdf` is not installed; an initial Swift/PDFKit command failed due the local Swift compiler/SDK mismatch and restricted module cache. Recovered with `osascript -l JavaScript` and PDFKit; extraction succeeded (the OS logged a non-fatal PDFKit XPC disconnect after writing the text).
- Confirmed Appendix A implementation against the document: exact literal hash inputs, unsigned SHA-256 order/tie-break, Part 2 language-specific keys, paired item draws, separate language resampling, 1,000 replicates, sorted CI endpoints 24 and 974. Official selection/intervals remain NOT RUN because official seed, pooled manifest, team ID and official paired baseline values are absent locally.
- Corrected README and GPU setup: A4000 FULL was executed historically; `gpu_full_run.sh` now installs the A4000-specific `requirements-a4000-cu126.txt` and uses the full IndicF5 source commit. Added `freeze.txt`, `models.yaml`, `data_provenance.csv`, `.env.example`, checkpoint hashing and non-secret environment capture scripts, and a source directory inventory. Historical frozen SHA, official freeze receipt, judge-approved baseline, manifest hashes, consent and training-data provenance remain explicitly unavailable.
- Pinned the SNAC preprocessing export to the configured immutable revision. Inspection of SpeechBrain 1.1.2 showed that `revision=` passed directly to `EncoderClassifier.from_hparams` would be forwarded to the model constructor rather than Hub fetching; changed it to `fetch_config=FetchConfig(revision=...)` so ECAPA fetch is actually revision-pinned.
- Added explicit report/plot directory creation at evaluation start to protect clean output folders; the historical A4000 run's first evaluation had failed at `outputs_full/plots/crosslingual_heatmap.png` before a rerun. This refactor does not retroactively change the historical output lock.
- Verification: all 58 tests passed in 53.46 s; `py_compile`, `bash -n scripts/gpu_full_run.sh`, YAML parse for `config.yaml`/`models.yaml`, and script help passed. `uv pip check --python ~/.venvs/rime/bin/python` passed with `UV_CACHE_DIR=/tmp/rime_uv_cache`.
- Failed audit commands and fixes: system/project `pypdf` unavailable -> PDFKit extraction; Swift attempt blocked by compiler/SDK mismatch -> JXA PDFKit; `python -m pip check` failed because the uv environment intentionally has no pip -> use `uv pip check`; first uv check could not write its default cache outside sandbox -> set `UV_CACHE_DIR` under `/tmp`; `git status` in the standalone refactored folder failed because it has no `.git` -> Git operations are being done in the authorized remote repository clone. These failures did not alter original source directories.
- Git staging in the Desktop-synced clone took longer than the initial 10 s poll and held `.git/index.lock`; unprivileged `ps` and `kill` were denied by the sandbox. `lsof` identified the exact Git PID; by the time the approved PID-specific retry ran, it had already exited and the staged index was complete. Verified staged state and `git diff --cached --check` afterward; no broad process-kill command was used.
- Post-push `git ls-remote` failed because direct GitHub DNS is blocked in the default shell sandbox; verified the exact branch head through the authenticated GitHub API with network approval. The first `gh api ...?ref=...` check also hit zsh glob expansion because the endpoint was unquoted; reran with the full endpoint quoted and confirmed `part_2/freeze.txt` is present.

## 2026-12-02 — Appendix A release-day adapter and freeze cleanup
- Added `scripts/run_part2_selected.py` and `PART2_OUTPUT_LOCK_WORKFLOW.md`: normalize only released `inputs/` into a six-column catalog; perform the exact 25-per-language Appendix A selection; group selected items by enrollment speaker; write a dry-run command plan; and, only with `--execute`, run FULL two-engine generation and verify the expected final WAVs. It never reads `answers/`.
- Tightened `freeze.txt` to the Part 2 system, pinned model revisions, actual post-run A4000 checkpoint file sizes/SHA-256 values, FULL sampling/configuration, Appendix A requirements, runtime, and release-dependent blockers. Kept the shared final Git SHA as a single placeholder for the cross-part merged commit. Replaced the stale deadline wording in README with the team's revised-window note.
- Validation: `py_compile` plus a synthetic organizer-style dry-run selected exactly 25 items for each of hi/ta/en, excluded own-team rows, made three speaker-group plans, and generated no audio. `tests/test_reproducibility.py`: 5 passed.
- Failed command and fix: the first macOS `python3 -m py_compile` attempted to create bytecode under a protected system cache and returned `PermissionError`; reran successfully with `PYTHONPYCACHEPREFIX=/tmp/rime_pycache`. No project code failure.
- Remaining release dependency: the judge-approved scored baseline is still not identified in the supplied project files. The historical preprocessing ablation must not be represented as that baseline.

## 2026-12-02 — Mid-term baseline integration and paired scoring

- Added an opt-in `midterm_baseline` stage that uses the team's described submitted 4k Svara fine-tune, light trim/resample reference export, raw organizer text, one output per selected item, EOS retries, long-text splitting, per-item provenance, and exact-fingerprint resume. The existing two-engine generation and reranking logic is unchanged; the official adapter skips only its unused internal Iteration-1 ablation output and separately runs the mid-term Svara baseline.
- Added the release adapter's paired WavLM-SV + PS-normalized Whisper-large-v3 CER scoring for ensemble and baseline; cached scoring keyed by audio hashes/text/model revisions; exact Appendix A paired bootstrap summaries; local-only checkpoint hash verification; and immutable 150-WAV ZIP plus SHA-256 lock creation.
- Static checks passed: compileall, YAML parsing, CLI help for the four release scripts, `bash -n scripts/gpu_full_run.sh`, and `git diff --check`.
- Complete test suite: `NUMBA_CACHE_DIR=/tmp/rime_numba_cache ~/.venvs/rime/bin/python -m pytest -q` -> 65 passed in 63.32 seconds.
- Synthetic organizer dry run: exactly 75 selections (25 each hi/ta/en), own-team fixture items excluded, 3 speaker-group plans, ensemble and separate baseline commands present, no audio generation. This validates adapter plumbing only; it is not an official selection or speech result.
- Secret scan of the tracked checkout for the original long-form `hf_` token pattern: no hits.
- Limitation remains: organizer seed/catalog are not yet present, and the actual historical mid-term decoder/settings were not in this checkout. The baseline is explicitly documented as an operational reconstruction and must be compared to the team's historical run record before describing it as bit-identical. No organizer generation, official score, or output lock was run in this audit.
- Final privacy cleanup: removed the server-specific HF cache-root absolute path from `checkpoint_hashes_a4000.json`; checkpoint file hashes/revisions are unchanged. JSON validation and the 12 focused baseline/reproducibility tests passed. The broad `hf_` scan still reports benign API identifiers and the test regex itself; the credential-shaped token scan reports no hits.
# English candidate-engine correction (2026-12-02)

- Evidence from `outputs/spk1_hi_smoke_20261202/reports/smoke_metrics.csv`: the baseline English take had Whisper-large-v3 CER 0.6324; the previous selected system take had CER 12.7059 and Whisper repeated “hey”. The rerank transcript for that take was still poor (CER 0.8103), but the old reranker could select it when all candidates were unintelligible.
- Root cause: `IndicF5` is an Indic-language TTS model and does not support English. The old job builder nevertheless created English `IndicF5` alternatives; this was not a valid English ensemble and these candidates are now excluded by the language-support routing.
- Change: add an English-only `SWivid/F5-TTS` candidate stage with pinned source and model revisions plus pinned Vocos revision. English candidates are Svara + F5-TTS; Hindi/Tamil remain Svara + IndicF5; Maithili remains Svara. F5 model license is CC BY-NC 4.0; verify permitted competition use. No output is to be reported from this new branch until it has run and been measured.
- Change: add a bounded consecutive-word repetition penalty to the reranker ASR loss and the English intelligibility gate. The raw Whisper CER remains unchanged and is what evaluation reports. This addresses transcript-visible loops without using held-out WavLM/IndicConformer upstream.
- Test command: `pytest -q tests/test_ensemble_jobs.py tests/test_leakage_and_secrets.py` — 6 passed.
- Full suite: first attempt failed during collection because Numba tried its default cache location and could not locate/write its source cache on this Mac. Rerun with `NUMBA_CACHE_DIR=/private/tmp/numba-cache pytest -q tests` — 66 passed.
- Failed command: `python3 -m py_compile ...` attempted to write bytecode beneath the read-only macOS Python cache and failed with `PermissionError`. Fixed by setting `PYTHONPYCACHEPREFIX=/private/tmp/rime-pycache` and using the project Python 3.11; syntax compile then succeeded.
- Prior A4000 run check (2026-12-02): generation and scorecard had completed, but the report stage printed a `FileNotFoundError` while saving `outputs_full/plots/crosslingual_heatmap.png`. Treat that historical run as having a report plotting warning; it is not the new English ensemble run.
- Failed server setup command: an SSH shell invoked system Python 3.10, installed F5 files under `~/.local`, and then `import f5_tts.api` failed with missing `huggingface_hub`. Correction: use the explicit Python 3.11 executable at `~/miniconda3/envs/rime/bin/python` for every install and runtime command. The initial google-api-core pin 2.26.0 also conflicted with this host's google-cloud-core/storage requirements (>=2.28 / >=2.27); updated the common pin to 2.28.0 before installing into the intended venv.
- Second F5 import failure in the correct venv: `cached_path` eagerly imports its Google Cloud Storage scheme, which was absent (`cannot import name 'storage'`). Added pinned `google-cloud-storage==3.17.1` (with `google-api-core==2.28.0`) and will retry.
- Third F5 import failure after adding Cloud Storage: `cached_path` eagerly imports its R2 scheme and `boto3` is missing. Added pinned `boto3==1.38.46`; existing cached_path/huggingface-hub version-range warnings remain recorded and will be checked after API import.
- Fourth F5 import failure: the F5 API imports `hydra.utils`, but hydra-core was absent because the upstream package was installed with `--no-deps`. Added `hydra-core==1.3.2` as an explicit runtime dependency; retrying without allowing Torch/Transformers to change.
- Fifth F5 import failure: hydra-core's ANTLR parser dependency was absent after the deliberate `--no-deps` install. Added its compatible pinned dependency `antlr4-python3-runtime==4.9.3`; continuing validation.
- Sixth F5 import failure: F5 model modules require `rjieba`, which was absent from the IndicF5 environment. Added pinned `rjieba==0.2.2`; retrying the API import.
- F5 API import now succeeds in the intended Python 3.11 A4000 venv after the pinned missing dependencies were installed. Warnings remain: cached_path metadata declares incompatible ranges for the pre-existing Hub 2.4.0, FileLock 4.3.2, and Rich 15.0.0; import succeeded, but these dependencies still require runtime validation. The server also warns ffmpeg is absent; the engine calls the existing soundfile WAV patch before reference loading.
- Added `scripts/score_english_pair.py` to score a small baseline/system manifest with the same mapped raw-reference WavLM-SV and PS-normalized Whisper CER functions, without incorrectly requiring the 75-item Appendix A bootstrap set.
- Failed A4000 preparation command: `cat > inputs/english_three_smoke.csv` failed because the new isolated run folder had no `inputs/` directory. Fixed by creating `inputs/` and writing the manifest; no audio generation started during the failed command.
- English A4000 run (3 sentences, spk2_en): Svara stage completed 9 generations, F5 completed 6, and rerank selected English F5-TTS for all three cells. Separate `midterm_baseline` stage stopped at en_00 because its raw Svara take did not reach EOS after the configured retries; stage correctly marked NOT EXECUTED. Complete `baseline` variant files generated by the Svara stage (same fine-tuned model, baseline ref, raw target text) are retained for the small diagnostic comparison; do not call the separate midterm-baseline stage successful.
- Failed first paired scorer invocation: transferred script landed in the code root instead of `scripts/`; fixed by moving it. Second invocation failed because the helper `score_part2_pair.py` was not transferred to this standalone server checkout; fixed by copying the helper into `scripts/`. The following scoring command completed and wrote `english_pair_scores.csv` and `english_pair_score_summary.json`.
- Measured results from those produced files (3 English items, reference spk2_en): mean system WavLM-SV 0.9817002614, baseline 0.9726339181; mean system Whisper CER 0.1769650820, baseline 0.4121082195. Per item: en_00 system 0.9812 / CER 0.3210, baseline 0.9804 / CER 0.3827; en_04 system 0.9818 / CER 0.2039, baseline 0.9637 / CER 0.5825; en_07 system 0.9821 / CER 0.0060, baseline 0.9738 / CER 0.2711. English F5-TTS was selected for all three system items. This 3-item diagnostic mean is not the official 25-item Appendix A result; two individual system CERs exceed 0.20.
- Final outputs and copied artifacts: `english_f5_results_20261202/` contains 3 complete system WAVs, 3 complete raw-reference Svara baseline candidate WAVs, the score CSV, summary JSON and `ENGLISH_RESULTS.md`. The separate `midterm_baseline` stage itself remained NOT EXECUTED after its en_00 output failed EOS retries; the scored baseline candidates are from the separate successful Svara `baseline` variant (raw target + baseline reference), not the failed stage.
# 2026-12-02 — End-Term freeze/README audit

- Compared Part 2 docs and runtime against `Rime EndTerm Submission Guidelines.pdf` and `Rime.pdf`, including Appendix A selection/bootstrap, official metrics, one-output rule, source freeze and required Part 1 manifest hashes.
- Added the pinned A4000 F5-TTS model weight and vocabulary SHA-256s to `checkpoint_hashes_a4000.json`; verified both files on the A4000. Added the NISQA-DIM checkpoint and bundled Silero VAD model hashes; verified NISQA on both Mac and A4000 and Silero on the A4000. Added upstream code links/versions to `models.yaml`, and extended the local-only checkpoint verifier to check these runtime assets.
- Updated `README.md` with A4000/Mac setup, model/source links, the organizer catalog schema, dry-run inspection, and the exact one-line FULL Part 2 command (including system, submitted mid-term baseline, paired scoring, Appendix A intervals, and output ZIP/hash). Clarified that development runs are not official output locks.
- Freeze blockers remain explicit: the complete Part 1 manifests are absent, so their required SHA-256s are not available; the organizer team ID, pooled input release, and selection seed are not present here. The system/baseline generation command is therefore a release-variable template.
- Rule-risk recorded without changing the team's fixed architecture: the End-Term guideline says not to choose between several generations, while this system reranks parallel-engine candidates. No claim of confirmed compliance is made pending organizer interpretation.
- Failed command and fix: the first SSH attempt through the restricted local network was denied; retried via the already-authorized SSH escalation. A host-Python Silero hash check failed because that Python had no Torch; reran in `~/miniconda3/envs/rime` and recorded the model digest. The first README patch failed hunk validation; split it into smaller patches. Initial pytest collection failed because Numba could not write its cache in the managed venv; reran with `NUMBA_CACHE_DIR=/private/tmp/rime-numba-cache`.
- Verification: 66 tests passed in 94.43 s with the Numba cache override. YAML and added F5 manifest checks passed before the final NISQA/Silero additions; final static validation is pending.
- Follow-up: the first syntax-check shell used `python`, which is not on this Mac's PATH; reran successfully with `~/.venvs/rime/bin/python`. The FULL-run README comment was corrected to say “all supported engines” rather than implying every engine handles every language. Confirmed the GitHub repository is private, so the requested branch update does not publish it publicly.
- Final static checks after the external checkpoint additions: config/models YAML parsed; all 10 required Hugging Face checkpoint repos have a hashed row at the configured revision; NISQA and Silero runtime checkpoint rows are present; Appendix A constants are 1,000/24/974; the edited Python files compile. Full tests: 66 passed.
- GitHub: private repo visibility confirmed; audit PR #21 merged to `main` at `dfcb6e53a40b3625fa869c79ad4a349810c2ea7b`. `freeze.txt` now records that exact executable-source SHA; this follow-up only records that SHA. A local `git switch main && git merge --ff-only origin/main` did not complete promptly in the Desktop checkout and was interrupted; continuing on the already-pushed Part 2 branch and sending the metadata-only follow-up through a second PR instead.
- Metadata PR #22 merged to `main` at `f5d47cfb0f3e504f7c8110b6847a713342d27940`. The README states that the unchanged Part 1 manifests must be included in `code.zip`; freeze.txt records engine prompt inputs and per-item batch/seed details. These documentation-only changes do not change the frozen executable-source SHA `dfcb6e53a40b3625fa869c79ad4a349810c2ea7b`.
