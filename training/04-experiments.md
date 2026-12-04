# 4. CAA and evaluation

## Calibration

Provide a JSON array of matched contrastive text pairs:

```json
[
  {"positive": "I felt hopeful about the future.", "negative": "I felt hopeless about the future."},
  {"positive": "She greeted the news with joy.", "negative": "She greeted the news with sadness."}
]
```

The repository includes four **illustrative, unvalidated** pairs at `configs/contrastive-pairs.json`. Design a larger matched set appropriate to the behavior you want to study. Keep evaluation prompts separate. Calibrate only after assembling the final workers:

```bash
python -m rogue.cli calibrate --model "$ROGUE_ROOT/runs/merged" \
  --pairs configs/contrastive-pairs.json --device cuda \
  --output "$ROGUE_ROOT/runs/caa.json"
```

For each worker, calibration extracts the last-token output, averages positive-minus-negative differences, and normalizes the vector to unit RMS. It records model version, injection site and calibration-file hash. A different artifact version rejects the basis. This is a fresh worker-output implementation inspired by [AFFECTOR-ARC](https://huggingface.co/will-taggart/AFFECTOR-ARC) and [Rimsky et al., ACL 2024](https://aclanthology.org/2024.acl-long.828/); it does not load AFFECTOR's emotion atlas or internal Qwen hooks.

The decoder applies `delta = strength × RMS(hidden) × direction`, caps its RMS at `budget × RMS(hidden)`, and adds it before shared normalization and projection. Strength zero returns the original hidden tensor. Negative strength reverses direction. A budget of 0 also bypasses steering. Defaults are strength 0 and budget 0.2; accepted controls are finite strength −10…10 and budget 0…2. Bounds protect numerical operation, not quality. The first release has one axis per basis, no temporal inertia, and one global strength/budget applied to per-worker vectors.

## Compare generation

```bash
python -m rogue.cli generate --model "$ROGUE_ROOT/runs/merged" --device cuda \
  --prompt 'The purpose of scientific research is' --max-tokens 64
python -m rogue.cli generate --model "$ROGUE_ROOT/runs/merged" --device cuda \
  --prompt 'The purpose of scientific research is' --max-tokens 64 \
  --basis "$ROGUE_ROOT/runs/caa.json" --strength 0.2 --budget 0.2
```

Repeat with 0 and −0.2 using the same prompt. Decode is greedy and reproducible within the same numerical runtime; an untrained model's text is not evidence of efficacy. Inference steers only the current last-token worker output, including the first continuation prediction. Offline NLL evaluation steers every teacher-forced position being scored; note this distinction in comparisons.

## Worker-subset NLL

```bash
python -m rogue.cli evaluate --model "$ROGUE_ROOT/runs/merged" --device cuda \
  --data "$ROGUE_DATA/validation.bin" --seq 256 --batches 100 \
  --output "$ROGUE_ROOT/runs/evaluation-baseline.json"
python -m rogue.cli evaluate --model "$ROGUE_ROOT/runs/merged" --device cuda \
  --data "$ROGUE_DATA/validation.bin" --seq 256 --batches 100 \
  --basis "$ROGUE_ROOT/runs/caa.json" --strength 0.2 --budget 0.2 \
  --output "$ROGUE_ROOT/runs/evaluation-caa-positive.json"
```

Each report evaluates all 15 nonempty subsets of four workers on the same held-out token blocks. Compare mean and worst NLL by surviving worker count. `--method logit` is an ablation against the default arithmetic probability mixture. Perplexity is `exp(NLL)` when numerically meaningful. The report is a descriptive evaluation, not a significance test.

The TLS `request` command also supports `--method ranked`: instant runoff over the union of each worker's top 32 candidates, with deterministic token-ID tie-breaking. This is **not full-vocabulary ranked-choice voting** and does not supply a normalized distribution for NLL evaluation. Changing the candidate cutoff would change the experiment.

## Recommended experiment record

Record source commit, config, model manifest/version, dataset/tokenizer revisions, exact token exposure, seed, dependency lock, GPU type, Slurm job/account, training phase, loss, throughput, peak memory, checkpoints and exit status. For steering include basis hash, held-out prompts, signed strength, budget, displacement RMS and semantic-quality judgments. TLS reports add participating worker IDs, failures and per-token latency. Run positive/negative/zero controls and repeated training seeds before drawing conclusions about resilience, diversity or steering.

No v0.1 release test establishes Internet performance, GPU throughput, general reasoning ability, benchmark competitiveness, emotional accuracy or security against malicious workers. The automated checks establish implementation properties on small fixtures.

## Held-out next-token accuracy

Each subset report includes `correct_tokens`, `tokens`, `next_token_accuracy` (a fraction from 0 to 1), `nll`, and `perplexity`. Multiply accuracy by 100 for a percentage. Singleton rows score each worker; `[0, 1, 2, 3]` scores the complete probability-averaging ensemble. Predictions are compared with the actual next token using the true preceding tokens (teacher forcing), not sampled generations. Every position, including EOS, is counted; equal maxima select the lowest token ID. All subsets use the same deterministic token blocks. This is token prediction accuracy, not question-answering accuracy.

Use `--method probability` for the standard ensemble. Evaluation rejects requests that would repeat held-out blocks. Record the corpus manifest with reports; comparisons require the same tokenizer, token file, sequence length and sample. The currently running campaign uses its frozen evaluator; accuracy is evaluated separately from completed exports without modifying training.
