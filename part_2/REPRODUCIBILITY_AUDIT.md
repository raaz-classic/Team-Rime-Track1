# Reproducibility and freeze-readiness audit

## Scope and source hierarchy

This audit separates (1) the user's request to check seed, selection, and
bootstrap readiness; (2) requirements stated by the attached Rime Problem
Statement and End-Term Submission Guidelines; and (3) the pasted master task,
which gives a broader repository-audit workflow. The PDFs govern official
submission rules. The pasted task is an implementation checklist; it is not
evidence that a freeze was submitted or that a GitHub push occurred.

Inspected local implementation: `rime_tts/`. No `.git` metadata is present in
this checkout, so it cannot report a commit, branch, clean working tree, or
perform a commit/push from this directory.

## Appendix A requirements checked

The Rime PS Appendix A requires deterministic SHA-256 selection with the
literal UTF-8 text `seed|selection|item_id`; the seed is a published
nonnegative decimal integer without leading zeroes. Sort by unsigned digest,
then ID bytes. For Part 2, selection names are `part2_items_hi`,
`part2_items_ta`, and `part2_items_en`; select up to 25 pooled items per
language excluding the team's own items. The bootstrap sorts eligible IDs by
UTF-8 bytes, makes 1,000 replicates and hashes
`seed|bootstrap|measure|r|j`. Part 2 uses the exact measure keys
`part2_speaker_similarity/<language>`,
`part2_intelligibility/<language>`, `part2_naturalness/<language>`, and
`part2_pronunciation/<language>`. Each language is resampled independently;
system and baseline share the same draws; the three language differences are
averaged equally. Sort all 1,000 differences and take positions 24 and 974,
without interpolation.

## Findings and changes

| Requirement | Before this audit | Change / status |
|---|---|---|
| Per-candidate TTS randomness | Present: Svara and IndicF5 use the configured candidate seed; Svara temperature/top-p/repetition penalty and IndicF5 NFE are configured. | Retained. These are generation seeds, not the organizer's selection seed. |
| Organizer item selection | Missing. Existing `selections.json` is the acoustic candidate reranker's per-sentence winner file, not Appendix A pooled-item sampling. | Added `select_part2_items` and CLI. It requires the actual organizer pooled manifest, official team ID, and released seed. |
| Hash sorting and tie-break | Missing. | Added SHA-256 unsigned-integer ordering and ASCII ID byte tie-break; no random library used. |
| Part 2 bootstrap | Missing; reports said the organizers compute the bootstrap. | Added paired 1,000-replicate bootstrap for a supplied system/baseline score CSV. |
| CI endpoints | Missing. | Explicit zero-based indices 24 and 974, no interpolation. |
| Official inputs | Not in this checkout. | Official selection and CI are **NOT RUN**; no seed, pooled candidate manifest, official baseline scores, or listener ratings were supplied. |
| Frozen snapshot metadata | No `freeze.txt` or `.git` directory found in this local project copy. | Cannot verify whether the official freeze was submitted elsewhere. Do not replace an already-submitted freeze; this addition is post-freeze code unless the organizers direct otherwise. |
| Submission report length | Existing local report is 19 pages; guideline allows 8 main pages plus at most 4 appendix pages, references excluded. | **Noncompliant as currently packaged**; it must be shortened/reformatted for End-Term. |
| Required Part 2 evaluation inputs | Local scores are on the team's own development sentences/speakers; End-Term Part 2 uses pooled items from other teams. | **Not an official End-Term evaluation**; no pooled input set is present. |
| Output artifacts and fixed architecture | Both engines generate the configured candidates; the fixed reranker selects and writes one final WAV per input. | Preserved per the user's explicit architecture decision. Intermediate candidates remain separate from the final-output set. |
| Official scoring and baseline | Local scorecard has no judge-baseline outputs, pooled item set, or human ratings. | Official system-minus-baseline confidence intervals and End-Term points are **not available** from the local scorecard. |
| Immutable model revisions and hashes | The refactored config pins Hub commit IDs and models.yaml lists the observed revisions. Historical per-file checkpoint hashes and the official frozen commit are not present. | Revision pins are now explicit. Generate byte hashes from the exact downloaded snapshots with scripts/hash_checkpoints.py; historical frozen IDs remain unavailable and are not inferred. |

## Reproduction commands

Run the focused tests with the project environment:

```bash
pytest -q tests/test_reproducibility.py
```

After the organizers release the pooled manifest and seed, generate the Part 2
item set:

```bash
python scripts/appendix_a_part2.py select \
  --manifest /path/to/organizer_part2_manifest.csv \
  --seed ORGANIZER_SEED --team-id OFFICIAL_TEAM_ID \
  --output outputs/part2_selected_items.csv
```

For each of the four Part 2 measures, provide one paired score row per selected
item with columns `item_id,language,system_value,baseline_value`, then run:

```bash
python scripts/appendix_a_part2.py bootstrap \
  --scores /path/to/paired_scores.csv --seed ORGANIZER_SEED \
  --measure speaker_similarity \
  --output outputs/part2_speaker_similarity_bootstrap.json
```

The bootstrap input must represent the eligible selected evaluation items, not
the project's 36 self-authored development sentences. Human naturalness and
pronunciation intervals cannot be produced until judge scores are provided.

## Freeze-specific cautions

- The guidelines give a freeze deadline of 30 November 2026 and release the
  organizer seed and pooled inputs after that. The current date is 2 December
  2026; ask the team to locate its already-submitted freeze and frozen commit.
- This reproducibility utility was added after the official freeze date. Keep
  the submitted code/hash immutable. Treat this as a post-freeze correction or
  next snapshot unless the organizers explicitly authorize replacing the
  frozen implementation.
- The exact official team ID, released seed, pooled item manifest, frozen
  commit SHA, model checkpoint revisions/hashes, outputs hash, and judged
  listener data are not available in the local checkout. They must be filled
  from authoritative records; none are inferred here.
- The End-Term package also requires an 8-page double-column main report plus
  at most 4 appendix pages, pinned code matching the frozen commit, outputs and
  evaluation evidence, manifests/data provenance, and the other files listed
  in the guidelines. This audit has not certified the complete submission ZIP.
- The user explicitly directed that the two-engine ensemble and reranker remain
  the fixed Part 2 architecture. This refactor preserves it and writes one final
  output per input; it does not rewrite or relabel the historical output lock.

## Verification

The regression suite checks the Appendix A worked example (seed 123,
`facts_and_names`, first three positions `0, 8, 1`), seeded item selection,
own-team exclusion, paired-language sampling, replicate count, and the exact CI
indices. Actual organizer-data reproduction remains pending for the missing
inputs listed above.
