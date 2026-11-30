# Part 1: Maithili text–audio pipeline

Turns the Maithili pool of [Vaani](https://huggingface.co/datasets/ARTPARK-IISc/Vaani)
(revision `9e6ed4f94f7060e633cbc500480623ae7521522c`) into clean, aligned
text–audio pairs for TTS training, and writes them as `pipeline_manifest_final.csv`.

## Setup

Run all commands from this directory (`part_1/`).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export HF_TOKEN=<your Hugging Face token>   # needs access to ARTPARK-IISc/Vaani
```

For a GPU, install the CUDA build of PyTorch first, then the rest. For
example, for CUDA 12.8:

```bash
pip install "torch>=2.11,<2.12" "torchaudio>=2.11,<2.12" --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Audio decoding uses torchcodec, which needs a **shared** FFmpeg build,
version 4–8, on `PATH`. `torchcodec` is pinned to the release that matches
the pinned PyTorch; a newer torchcodec does not work with it.

- Linux: `apt install ffmpeg`. macOS: `brew install ffmpeg@8`.
- Windows: download a shared build of FFmpeg 8 (for example
  `ffmpeg-8.x-full_build-shared`), then add its `bin` folder to `PATH` in the
  terminal you run the pipeline from:

  ```powershell
  $env:PATH = "C:\path\to\ffmpeg-8.x-full_build-shared\bin;$env:PATH"
  ```

Before processing, the pilot and batch stages decode one record and run the
model once, and stop with an error if either fails. The baseline stage does
not decode audio and needs neither FFmpeg nor PyTorch.

## Run

```bash
python -m vaani_pipeline run --data-dir data
```

This runs three stages in order. Each can also be run on its own:

| Stage | Command | Reads | Writes |
|---|---|---|---|
| Pilot | `pilot` | Vaani records 0–499 | `pilot_manifest.csv`, `pilot_audit.csv`, `audio/` |
| Batches | `batches` | Vaani records 500 onwards | `batches/batch_XXXX_manifest.csv`, `batches/batch_XXXX_audit.csv`, `batches/checkpoint.json`, `audio/` |
| Manifest | `manifest` | pilot and batch CSVs, Vaani metadata | `pipeline_manifest_expanded.csv`, `excluded_existing_transcripts.csv`, `pipeline_manifest_relative_paths.csv`, `pipeline_manifest_final.csv` |

The batch stage is resumable: after each batch of 500 records it saves the
batch files and `checkpoint.json`. If the run stops, run `batches` (or `run`)
again and it continues from the next unprocessed record.

The manifest stage prints the SHA-256 of `pipeline_manifest_final.csv`.

The baseline manifest is built separately (see below).

### Device

LID and ASR run on any device PyTorch supports. By default (`--device auto`)
the model library chooses: a CUDA GPU when one is available, otherwise the CPU.
To choose explicitly:

```bash
python -m vaani_pipeline run --data-dir data --device cpu    # or cuda, mps
```

Before processing starts, the pipeline runs the model once on a short test
tone and stops with an error if the model cannot run on the chosen device.

The model has 1.2B parameters (bf16 at inference). A GPU with at least 8 GB of
memory is recommended; on CPU the pipeline works but is much slower.

## What the pipeline does to each record

Checks run in this order; a record is rejected at the first one it fails.

1. Decode to mono float32.
2. Duration between 5 and 30 seconds.
3. Clipping ratio (samples with |x| ≥ 0.999) at most 0.0001.
4. Silence ratio (20 ms frames with RMS < 1e-4) at most 0.05.
5. Write the clip as WAV and hash it (SHA-256). Reject audio already seen.
6. Language identification with Indic Transcribe Core: the top prediction
   must be `mai` with confidence above 0.85.
7. ASR in native mode (ITN on, greedy, up to 512 new tokens). The mean
   per-token probability must be above 0.85 and the transcript non-empty.
8. The most frequent word may make up at most 50% of the transcript.

Accepted clips are saved as `audio/mai_<first 16 hex of hash>.wav`. Every
record, accepted or not, gets an audit row with its measurements and the
reason for rejection.

## Building the final manifest

1. Combine the pilot and batch manifests.
2. Find the records whose Vaani metadata has `isTranscriptionAvailable = yes`,
   and remove every accepted clip whose audio hash appears in the audits for
   those records.
3. Check that every audio file exists, and store `audio_path` relative to the
   data directory (`audio/<pair_id>.wav`).
4. Drop duplicate hashes and sort by `audio_sha256`.

Columns: `pair_id`, `transcript`, `audio_path`, `audio_sha256`.

## Baseline manifest

```bash
python -m vaani_pipeline baseline --data-dir data
```

Builds `data/baseline/baseline_pipeline_manifest.csv` from the pool's own
transcripts, following the problem statement's baseline rules. No model and
no GPU are used.

1. Start with every clip marked `isTranscriptionAvailable = yes` that has a
   non-empty transcript.
2. Drop clips whose transcript contains `[unintelligible]`, `[inaudible]` or
   `<UNKNOWN_SEGMENT>`, in any letter case.
3. Delete every other tag in angle or square brackets (`<pause>`,
   `</static_noise>`, `[breathing]`, …), keeping the words between paired tags.
4. Delete any text in curly braces.
5. Delete `--`, collapse whitespace and drop transcripts left empty.
6. Keep each remaining clip once (first occurrence of each audio hash), with
   its original audio.

The audio is saved exactly as stored in Vaani, as
`data/baseline/audio/<pair_id>.wav`, and hashed as stored. `pair_id` is `mai_`
plus the first 16 hex characters of the SHA-256; `audio_path` is relative to
`data/baseline/` (`audio/<pair_id>.wav`). Rows are sorted by `pair_id`. After
writing, every audio file is checked against its hash, and the manifest's
SHA-256 is printed.

The pass streams the whole pool and saves progress every 1,000 records, so a
stopped run continues where it left off when started again.

## Configuration

All thresholds, model settings and the dataset revision are in
[`vaani_pipeline/config.py`](vaani_pipeline/config.py). Changing any of them
changes the output.

## Reproducibility

The dataset revision and the model revision are pinned in `config.py`.
Floating-point results can differ slightly between devices, GPU models and
library versions. Most clips are unaffected, but a clip whose LID or token
confidence lies very close to the 0.85 thresholds can change decision, so the
manifest produced on different hardware may differ by a few rows.
