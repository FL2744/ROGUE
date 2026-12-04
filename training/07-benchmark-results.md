# Sequence-1024 A100 benchmark — December 4, 2026

Job **9245866 completed, exit 0:0**, on one NVIDIA A100-SXM4-80GB at
TinkerCliffs. Total allocation time: **25m 47s (1,547 seconds)**. The live
allocation billing rate was 116 SU/hour (one A100, 8 CPUs, 64 GB host RAM),
for approximately **49.85 SUs**. This is calculated usage, not a ledger receipt.

The model has 98,100,224 unique parameters. Tests used BF16, sequence length
1,024, accumulation 1, PyTorch 2.6.0+cu124 and the unchanged released trainer.
Each sweep trial measured at least 90 seconds after skipping the first 20
steps. Selected batch sizes then received a five-minute confirmation.

| Phase | Batch | Input tokens/s | Peak allocated GiB |
|---|---:|---:|---:|
| warmup-b8 | 8 | 34,486 | 9.71 |
| warmup-b16 | 16 | 36,978 | 17.73 |
| warmup-b32 | 32 | 38,630 | 33.78 |
| warmup-b64 | 64 | 39,644 | 65.92 |
| warmup-b128 | 128 | CUDA out of memory | — |
| warmup-b32-confirm | 32 | 38,590 | 33.78 |
| worker0-b8 | 8 | 211,102 | 6.65 |
| worker0-b16 | 16 | 221,413 | 12.79 |
| worker0-b32 | 32 | 226,900 | 25.05 |
| worker0-b64 | 64 | 229,366 | 49.59 |
| worker0-b128 | 128 | CUDA out of memory | — |
| worker0-b32-confirm | 32 | 227,011 | 25.05 |

## Recommended starting configuration

Use **microbatch 32, sequence 1024, BF16** for both phases on this A100 80GB.
Shared warm-up sustained **38,590 tokens/s** at **33.8 GiB** allocated memory;
worker-only training sustained **227,011 tokens/s** at **25.1 GiB**. Batch 64
roughly doubled memory for only a small throughput gain. Batch 128 exhausted
GPU memory in both phases; the runner caught this and continued to confirmation.
The overall job succeeded.

This recommendation concerns microbatch throughput and memory headroom.
Choose gradient accumulation and learning-rate schedule separately for the
desired effective batch. With accumulation 1, batch 32 is 32,768 input tokens
per optimizer step. The sweep is not a controlled comparison of convergence
or downstream quality: different batch sizes process different token counts
and numbers of updates within a fixed duration.

For the nominal 1B shared warm-up plus 9B total independent-worker token
presentations, the confirmed step rates imply **18.2 GPU-hours**, or about
**2,112 SUs**, before checkpointing, evaluation, preparation, scheduling and
other overhead. End-to-end rates during the confirmation processes were
37,302 and 220,307 tokens/s respectively. Four independent workers are assumed
to run sequentially on one GPU; worker 0 is the measured representative.
Additional overlap increases compute if it increases token presentations.

The timing corpus is a reused 10M-token FineWeb subset. Training cycles through
it repeatedly; benchmark checkpoints are not full pretrained models. The
benchmarks do not establish language quality, CAA effectiveness or distributed
TLS performance. GPU memory means PyTorch peak allocated bytes, not reserved
memory or all device allocations. These rates are not measured TFLOP/s.

[Machine-readable summary](benchmark-1024.json) includes the exact model
configuration, dataset revision/hashes, hardware, software and every trial.
The reproducible driver is `scripts/benchmark_arc_1024.py`; it requires one
allocated A100, existing prepared data, an existing warm-up export for worker
initialization and a fresh output directory.

The earlier sequence-256 benchmark (job 9245383) also verified a deliberate
checkpoint interruption and resume. Full pretraining has **not** been started.
