# Full FineWeb pretraining campaign

Submitted December 4, 2026 (America/New_York).

- Preparation: **9247775**, CPU `normal_q`, 1 CPU, 16 GB RAM, 24-hour limit.
- Training: **9247776**, `a100_normal_q`, exactly 1 A100, 8 CPUs, 64 GB RAM,
  48-hour limit. Dependency: successful completion of 9247775; invalid
  dependency cancels the training job without allocating a GPU.
- Remote campaign: `/projects/will_taggart_mcll/rogue/campaigns/fineweb10bt-20261204`.
- Frozen source: commit recorded in `source-provenance.json`, with every
  source-file SHA-256. Subsequent edits to the ordinary checkout do not change
  this run. The existing installed environment is reused; do not modify its
  packages during the campaign.

## Training specification

Fresh 98,100,224-parameter initialization, seed 42; sequence 1024, microbatch
32, accumulation 1 (32,768 input tokens/optimizer step), BF16, AdamW, initial
peak learning rate 0.0003 with the released warm-up/cosine schedule. No CAA
is applied during pretraining.

The full pinned FineWeb `sample-10BT` is streamed with no token cap. One
percent of documents is reserved for validation. Ten percent of the rest
is common warm-up; the remainder is deterministically routed across four
worker streams with no extra overlap beyond common warm-up. Fractions are
approximate by token count. Dataset and tokenizer revisions are in
`campaign.json`. Data and checkpoints stay in persistent project storage.

After preparation, checksums and file lengths are verified and the exact
phase budgets are written to `training-plan.json`. Each phase uses
`floor((stream_tokens - 1) / 32768)` optimizer steps. This approximates one
pass and excludes a small remainder. The pipeline refuses the earlier 10M
benchmark corpus. Warm-up starts from scratch, never from benchmark weights.

All shared components and workers train during warm-up. Context/head then
freeze, and workers 0–3 train **sequentially on the same GPU**, each from the
same completed warm-up export. Validation runs over all 15 nonempty subsets
on 16 held-out batches after warm-up and again after merging. Reports must
have finite NLLs; this is a numerical check, not a language-quality guarantee.
An incomplete or failed phase stops progression. Losses are checked for
nonfinite values.

Training checkpoints are saved every 1,000 steps (about 14 minutes during
warm-up and 2.4 minutes for a worker at benchmark speed). The driver also
retains `previous.pt` at the next observed step following a save. A handled
signal requests a checkpoint and prevents advancement to the next phase.
The scheduler requests USR1 180 seconds before the limit; abrupt failures
may still lose work since the last complete checkpoint.

The sequence-1024 benchmark implies about 18.2 GPU-hours of training steps
for a nominal 1B + 9B token schedule, approximately 2,112 SUs at 116 SU/hour.
Preparation, validation, checkpointing and other overhead are additional.
The GPU job's hard ceiling is 5,568 SUs if it runs its full 48 hours; it exits
when done. Queue wait does not consume an allocated GPU.

## Monitor from an ARC terminal

```bash
cd /projects/will_taggart_mcll/rogue/campaigns/fineweb10bt-20261204
squeue -j 9247775,9247776
cat preparation-status.json
cat training-plan.json
cat status.json
tail -f logs/prepare-9247775.out
# After the training job starts:
tail -f logs/train-9247776.out
```

The JSON files appear when their stage starts. Preparation reports approximate
written-token progress every 30 seconds; buffers can make the count lag.
Final authoritative counts/hashes are in `data/manifest.json`. Training
progress is updated every 100 steps in `status.json`; detailed metrics are
in `runs/warmup/metrics.jsonl` and `runs/branch-N/metrics.jsonl`.

Final assembled model: `runs/merged`. Validation reports:
`runs/validation-warmup.json`, `runs/validation-merged.json`.
Use the completed merged export for app inference; do not point the app at
an export still being written.

## Recovery

Do not submit a second copy while an existing campaign job is running. After
a stopped/failed **training** job, inspect the reason and checkpoints, then
resubmit the same frozen script from this campaign directory:

```bash
sbatch train.sbatch
```

The driver skips complete phases and resumes an incomplete phase from
`latest.pt` with the unchanged target budget and corpus identity. It exits
nonzero on an interrupted phase so a partial export cannot advance training.
`previous.pt` is a fallback for manual recovery, not an automatically selected
checkpoint. A numerical failure requires inspection before retrying.

Preparation is not resumable: if it fails before creating a complete
manifest, preserve/rename the partial `data` directory and restart preparation
into a new `data` directory. Then submit a **new** training job dependent on
that successful preparation. The original dependent job may have been
cancelled because of its failed prerequisite.

To stop the whole campaign, cancel the pending training job and then request
preparation cancellation (or cancel whichever stage is active):

```bash
scancel 9247776 9247775
```

Cancellation can stop data preparation without a complete manifest. Project
storage is not automatically backed up; keep an external copy of important
completed exports.
