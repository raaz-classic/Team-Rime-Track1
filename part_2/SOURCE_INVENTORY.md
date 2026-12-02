# Source directory inventory

Inventory captured 2026-12-02 from the supplied local folders. The originals were preserved. Counts include generated outputs and logs under each root, but the source map below omits runtime products and cache files; their presence is reported by extension/count only. Symlink targets and model caches were not traversed or copied.

## `rime_tts`

- Files found: 85
- Regular-file bytes: 6519775
- Extensions: .md 5, .pdf 2, .png 8, .py 32, .pyc 24, .sh 1, .tag 1, .tex 4, .txt 1, .yaml 1, [no extension] 6
- Source/documentation map:
  - `.gitignore` (186 bytes)
  - `FINAL_REPORT.md` (9058 bytes)
  - `README.md` (10031 bytes)
  - `REPRODUCIBILITY_AUDIT.md` (7250 bytes)
  - `RUN_LOG.md` (41720 bytes)
  - `audio_utils.py` (9729 bytes)
  - `config.yaml` (7249 bytes)
  - `engines.py` (13122 bytes)
  - `env_probe.py` (2436 bytes)
  - `evaluate.py` (23695 bytes)
  - `guards.py` (6639 bytes)
  - `preprocess_pipeline.py` (19602 bytes)
  - `report/highlights.tex` (9635 bytes)
  - `report/rime_report.tex` (40503 bytes)
  - `report.py` (5805 bytes)
  - `reproducibility.py` (7177 bytes)
  - `requirements.txt` (1011 bytes)
  - `rerank.py` (10582 bytes)
  - `run_all.py` (29579 bytes)
  - `scripts/appendix_a_part2.py` (2950 bytes)
  - `scripts/convert_fp16.py` (1384 bytes)
  - `scripts/gpu_full_run.sh` (3703 bytes)
  - `scripts/make_highlights.py` (14115 bytes)
  - `scripts/make_latex_report.py` (46458 bytes)
  - `scripts/patch_resemble_enhance.py` (624 bytes)
  - `scripts/precompute_rerank_cpu.py` (1414 bytes)
  - `scripts/time_svara.py` (2728 bytes)
  - `sentences.py` (11554 bytes)
  - `tests/conftest.py` (97 bytes)
  - `tests/test_char_count.py` (326 bytes)
  - `tests/test_dsp.py` (2512 bytes)
  - `tests/test_ensemble_jobs.py` (2149 bytes)
  - `tests/test_f5_duration_patch.py` (542 bytes)
  - `tests/test_guards_rerank.py` (4162 bytes)
  - `tests/test_int8_linear.py` (571 bytes)
  - `tests/test_intelligibility_gate.py` (753 bytes)
  - `tests/test_leakage_and_secrets.py` (1202 bytes)
  - `tests/test_new_voice_inputs.py` (1488 bytes)
  - `tests/test_ps_metrics.py` (432 bytes)
  - `tests/test_reproducibility.py` (2214 bytes)
  - `tests/test_text.py` (4484 bytes)
  - `text_pipeline.py` (23969 bytes)

## `rime_tts 2`

- Files found: 430
- Regular-file bytes: 157927022
- Extensions: .csv 6, .json 156, .log 17, .md 5, .out 1, .png 4, .pt 6, .py 22, .sh 3, .txt 10, .wav 195, .yaml 1, [no extension] 4
- Source/documentation map:
  - `.gitignore` (186 bytes)
  - `FINAL_REPORT.md` (18649 bytes)
  - `README.md` (4907 bytes)
  - `RUN_LOG.md` (20350 bytes)
  - `audio_utils.py` (8070 bytes)
  - `config.yaml` (5203 bytes)
  - `engines.py` (12942 bytes)
  - `env_probe.py` (2436 bytes)
  - `evaluate.py` (16446 bytes)
  - `guards.py` (5542 bytes)
  - `preprocess_pipeline.py` (18560 bytes)
  - `report.py` (5973 bytes)
  - `requirements.txt` (1011 bytes)
  - `rerank.py` (4799 bytes)
  - `run_all.py` (15554 bytes)
  - `scripts/convert_fp16.py` (1384 bytes)
  - `scripts/gpu_full_run.sh` (2195 bytes)
  - `scripts/patch_resemble_enhance.py` (624 bytes)
  - `scripts/time_svara.py` (2728 bytes)
  - `sentences.py` (11554 bytes)
  - `tests/conftest.py` (97 bytes)
  - `tests/test_char_count.py` (326 bytes)
  - `tests/test_dsp.py` (2512 bytes)
  - `tests/test_f5_duration_patch.py` (542 bytes)
  - `tests/test_guards_rerank.py` (2978 bytes)
  - `tests/test_int8_linear.py` (571 bytes)
  - `tests/test_leakage_and_secrets.py` (1202 bytes)
  - `tests/test_text.py` (3627 bytes)
  - `text_pipeline.py` (23196 bytes)

## `rime_tts 3`

- Files found: 794
- Regular-file bytes: 319926067
- Extensions: .csv 10, .json 262, .log 28, .md 5, .out 6, .pdf 1, .png 8, .pt 6, .py 28, .sh 8, .tex 2, .txt 14, .wav 408, .yaml 1, [no extension] 7
- Source/documentation map:
  - `.gitignore` (186 bytes)
  - `FINAL_REPORT.md` (10322 bytes)
  - `README.md` (7041 bytes)
  - `RUN_LOG.md` (27421 bytes)
  - `audio_utils.py` (8787 bytes)
  - `config.yaml` (5897 bytes)
  - `engines.py` (12942 bytes)
  - `env_probe.py` (2436 bytes)
  - `evaluate.py` (23269 bytes)
  - `guards.py` (5912 bytes)
  - `preprocess_pipeline.py` (19602 bytes)
  - `report/highlights.tex` (9635 bytes)
  - `report/rime_report.tex` (40503 bytes)
  - `report.py` (5805 bytes)
  - `requirements.txt` (1011 bytes)
  - `rerank.py` (7993 bytes)
  - `run_all.py` (23634 bytes)
  - `scripts/convert_fp16.py` (1384 bytes)
  - `scripts/gpu_full_run.sh` (3703 bytes)
  - `scripts/make_highlights.py` (12366 bytes)
  - `scripts/make_latex_report.py` (46468 bytes)
  - `scripts/patch_resemble_enhance.py` (624 bytes)
  - `scripts/precompute_rerank_cpu.py` (1414 bytes)
  - `scripts/time_svara.py` (2728 bytes)
  - `sentences.py` (11554 bytes)
  - `tests/conftest.py` (97 bytes)
  - `tests/test_char_count.py` (326 bytes)
  - `tests/test_dsp.py` (2512 bytes)
  - `tests/test_ensemble_jobs.py` (1168 bytes)
  - `tests/test_f5_duration_patch.py` (542 bytes)
  - `tests/test_guards_rerank.py` (3803 bytes)
  - `tests/test_int8_linear.py` (571 bytes)
  - `tests/test_leakage_and_secrets.py` (1202 bytes)
  - `tests/test_new_voice_inputs.py` (1488 bytes)
  - `tests/test_ps_metrics.py` (432 bytes)
  - `tests/test_text.py` (3627 bytes)
  - `text_pipeline.py` (23360 bytes)

## Working-copy scope

The finalized working copy is `rime_tts_refactored/`. It keeps the flat import layout used by the runnable entry point, the source modules, tests and setup scripts. Generated audio, model weights, logs, caches, notebook/runtime by-products and report PDFs are not copied into the code package. Runtime output folders are created by the pipeline. The older snapshots `rime_tts 2/` and `rime_tts 3/` remain untouched.
