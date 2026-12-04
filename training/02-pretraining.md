# 2. Corpus preparation and pretraining

Run preparation and training on allocated nodes. The commands below assume the variables from [installation](01-install.md), an active Python environment and the repository as current directory. The app generates equivalent Slurm scripts.

## FineWeb preparation

The source is `HuggingFaceFW/fineweb`, configuration `sample-10BT`, pinned to the verified dataset commit below. The GPT-2 tokenizer is pinned in `configs/rogue-100m.json`; only tokenizer assets are downloaded, not GPT-2 model weights.

Begin with a small corpus smoke test, using a different output path from the full corpus:

```bash
python -m rogue.cli prepare --config configs/rogue-100m.json \
  --revision 9bb295ddab0e05d785b879661af7260fed5140fc \
  --max-tokens 10000000 --output "$ROGUE_DATA-smoke"
```

Then prepare the full sample in a sufficiently long allocation:

```bash
python -m rogue.cli prepare --config configs/rogue-100m.json \
  --revision 9bb295ddab0e05d785b879661af7260fed5140fc \
  --max-tokens 0 --output "$ROGUE_DATA" --overlap 0
```

Preparation is streaming, with a bounded in-memory document. It appends EOS to each document and writes six uint16 streams: `validation.bin`, `warmup.bin`, and `branch-0.bin` through `branch-3.bin`. The output directory must not exist. An interrupted preparation has **no valid completed manifest**: remove or rename that partial directory and restart into a new one. Preparation is not resumable in v0.1.

Document text plus the seed determines its split. Approximately 1% goes to held-out validation; 10% of the remaining documents go to common warm-up; the rest route evenly among four workers. Counts are approximately balanced by documents, **not guaranteed equal by tokens**. Identical text routes together, but this does not perform additional deduplication or detect near-duplicates. FineWeb's upstream filtering/deduplication remains relevant. EOS-separated documents are packed into contiguous causal blocks; cross-document attention is allowed across EOS in this initial implementation.

All branches already overlap through warm-up. `--overlap 0.1` additionally places about 10% of independent-phase documents in every branch. This increases stored tokens and training exposure; inspect `manifest.json` rather than assuming an unchanged 10BT budget. Validation never joins training streams. Local JSONL is supported via `--input FILE_OR_DIRECTORY --text-column text`; no Hugging Face download then occurs.

## Benchmark first

Submit a short 100-step job against the smoke corpus:

```bash
python scripts/arc_job.py --account "$ROGUE_ACCOUNT" --root "$ROGUE_ROOT" \
  --time 01:00:00 --output "$ROGUE_ROOT/benchmark.sbatch" \
  -- train --config "$ROGUE_ROOT/source/configs/rogue-100m.json" \
  --data "$ROGUE_DATA-smoke/warmup.bin" --output "$ROGUE_ROOT/runs/benchmark" \
  --steps 100 --seq 256 --batch 1 --accum 1 --device cuda --bf16
cd "$ROGUE_ROOT"
sbatch benchmark.sbatch
```

If the virtual environment requires a module at runtime, pass `--module EXACT_MODULE_NAME` to the script generator. Logs appear at the submission working directory as `rogue-JOBID.out`. Use the measured `tokens_per_second`, step loss, and `peak_gpu_bytes` in `metrics.jsonl`. Exclude initial warm-up steps when projecting throughput. This implementation does not claim a measured TFLOP/s figure: unique parameter count alone cannot accurately account for repeated head and worker computation.

Increase batch/accumulation only after checking memory. Effective input tokens per optimizer step = `seq × batch × accum`; warm-up gives each branch those tokens, while the corpus is consumed once. Default BF16 autocast retains FP32 master weights and optimizer state. Decoder computation is performed branch by branch to avoid retaining four vocabulary-sized logit tensors simultaneously.

## Choose the full token budget

The paper's nominal plan is roughly 1B shared warm-up tokens and 2.25B independent tokens per worker, adjusted for holdout and actual stream counts. Choose optimizer steps using the **actual manifest**. For approximately one pass, floor `(tokens − 1) / (seq × batch × accum)`; this omits a small remainder. The stream sampler permutes blocks deterministically and cycles if asked for more steps than a pass.

```bash
python - "$ROGUE_DATA/manifest.json" <<'PY'
import json,sys
m=json.load(open(sys.argv[1]));per_step=256*1*32
for name,n in m['tokens'].items():
    print(name, 'tokens=',n, 'steps=',max(0,(n-1)//per_step))
PY
```

Use the printed warm-up step count as `WARMUP_STEPS`. The numerical example uses accumulation 32 (8,192 tokens/optimizer step); choose it based on your benchmark. Do not use this high accumulation for the tiny corpus.

```bash
cd "$ROGUE_ROOT/source"
python scripts/arc_job.py --account "$ROGUE_ACCOUNT" --root "$ROGUE_ROOT" \
  --time 24:00:00 --output "$ROGUE_ROOT/warmup.sbatch" \
  -- train --config "$ROGUE_ROOT/source/configs/rogue-100m.json" \
  --data "$ROGUE_DATA/warmup.bin" --output "$ROGUE_ROOT/runs/warmup" \
  --steps WARMUP_STEPS --seq 256 --batch 1 --accum 32 --device cuda --bf16 --save-every 100
cd "$ROGUE_ROOT"
sbatch warmup.sbatch
```

Replace `WARMUP_STEPS` with an integer and confirm the partition's permitted wall time. A 24-hour job limit is not a completion estimate.

## Independently train workers

After the warm-up reaches its target, its immutable initial interface is in `runs/warmup/export`. Run each worker against that **same export**, with its own data and output directory. Repeat for worker IDs 0, 1, 2, 3, substituting that stream's step count:

```bash
cd "$ROGUE_ROOT/source"
python scripts/arc_job.py --account "$ROGUE_ACCOUNT" --root "$ROGUE_ROOT" \
  --time 24:00:00 --output "$ROGUE_ROOT/branch-0.sbatch" \
  -- train --config "$ROGUE_ROOT/source/configs/rogue-100m.json" \
  --data "$ROGUE_DATA/branch-0.bin" --output "$ROGUE_ROOT/runs/branch-0" \
  --init "$ROGUE_ROOT/runs/warmup/export" --branch 0 \
  --steps BRANCH_0_STEPS --seq 256 --batch 1 --accum 32 --device cuda --bf16
cd "$ROGUE_ROOT"
sbatch branch-0.sbatch
```

The optimizer updates only the selected worker. Context, embedding, head, and all other workers are frozen. You can run the workers sequentially on one A100 or request separate jobs. Four concurrent jobs consume four GPUs and charge accordingly. An interrupted warm-up export must not be mistaken for the completed warm-up; check `progress.json`.

## Interruption and recovery

`latest.pt` is atomically replaced after each configured checkpoint interval and on a handled SIGUSR1, SIGTERM or SIGINT, at an optimizer-step boundary. Slurm scripts request an early signal 120 seconds before the time limit. A hard kill, node loss or insufficient grace period can still lose work since the last successful checkpoint.

To resume, re-submit the **same** command with:

```text
--resume /projects/YOUR_GROUP/rogue/runs/RUN/latest.pt
```

Keep total `--steps`, sequence/batch/accumulation, learning rate, seed, dataset, phase and initialization unchanged. Checkpoint identity verifies these and the token-file SHA-256. The checkpoint includes optimizer, learning-rate position (derived from step), RNG state, model and data position. It does not promise bitwise CUDA reproducibility across different hardware or library versions. Use only checkpoints you created or trust; component distribution uses safetensors instead.

This release does not automatically requeue jobs. Monitor `squeue` and `sacct`, inspect the exit reason, then submit the resume script. Keep at least one offline backup of a known-good checkpoint. Move retained exports off scratch before purge, and never rely on `$TMPDIR` for the only checkpoint copy.

## Merge after all four workers finish

Inside an allocation:

```bash
python -m rogue.cli merge --base "$ROGUE_ROOT/runs/warmup/export" \
  --workers "0=$ROGUE_ROOT/runs/branch-0/export" "1=$ROGUE_ROOT/runs/branch-1/export" \
            "2=$ROGUE_ROOT/runs/branch-2/export" "3=$ROGUE_ROOT/runs/branch-3/export" \
  --output "$ROGUE_ROOT/runs/merged"
```

Merge verifies that the shared context and decoder are unchanged before taking each selected worker. Keep run metadata alongside the result. Do not serve from an export directory while a training job is rewriting it; copy a completed export to an immutable deployment directory.
