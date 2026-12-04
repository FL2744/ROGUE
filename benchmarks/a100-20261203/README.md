# First ARC A100 benchmark

Job: `9245383`, account `will_taggart_mcll`, partition `a100_normal_q`.
Allocation: one A100, 8 CPUs, 64 GB RAM, maximum wall time one hour.
Live Slurm billing weight: 116 SU/hour. Initially scheduled on `tc-dgx002`.

Remote workspace: `/projects/will_taggart_mcll/rogue`.
Pinned source revision: `6dee9f7bb9b5b54cfa784bdb719e5105a8608d7e` from Hugging Face.
The additional benchmark driver and its test are copied from this local workspace; the released model/trainer are unchanged.
Python module: `Python/3.12.3-GCCcore-13.3.0`.

The job installs the CUDA environment, runs tests, prepares a maximum 10M-token FineWeb sample, then measures:

- Shared warm-up: batch 1, sequence 256, 40 optimizer steps.
- Shared warm-up: batch 8, sequence 256, 120 steps, with a deliberate SIGUSR1 checkpoint stop near step 20 and a resume to the original target.
- Independent worker 0: batch 8, sequence 256, 100 steps against frozen context/head.

The summary uses total measured tokens divided by total measured step time, excludes the first ten steps and the first ten after resume, and reports peak allocated GPU memory. It separately records process wall times, which include initialization/checkpoint/export overhead. Data are for timing and recovery checks, not language-quality claims.

No full pretraining was launched. Final logs, environment versions, Slurm accounting, and summary are saved alongside this report.


## Completed results

Slurm reports **COMPLETED, exit 0:0**, on one NVIDIA A100-SXM4-80GB.
The allocation ran for **518 seconds (8m 38s)**, including installation, tests,
data preparation, checkpointing, and training. At 116 SU/hour, the estimated
charge is **16.69 SUs**; this is calculated from Slurm allocation time, not a
posted allocation-ledger charge. All **12 tests passed** on ARC.

The model has **98,100,224 unique parameters**. Training used BF16,
sequence length 256, and gradient accumulation 1.

| Phase | Batch | Steady-state input tokens/s | Peak allocated GPU memory |
|---|---:|---:|---:|
| Shared warm-up | 1 | 3,295 | 1.97 GiB |
| Shared warm-up | 8 | 22,470 | 4.03 GiB |
| Independent worker 0 | 8 | 138,549 | 2.05 GiB |

Shared warm-up trains the context, all four workers, and decoder. Its token
count is input tokens, not multiplied by the number of workers. Independent
worker training freezes the context and decoder and updates only worker 0.
This explains much of its higher throughput.

A SIGUSR1 interruption at step 20 saved a checkpoint. A new process resumed
and reached step 120, with every step recorded once. This verifies practical
checkpoint recovery; it does not establish bitwise equivalence to an
uninterrupted GPU run. Checkpoints and exports remain on ARC.

The prepared FineWeb subset contains 9,999,951 source tokens, including a
held-out validation split. This timing run uses disjoint worker splits
(overlap=0), not the proposed final overlapping corpus. It executes 460,800
training input-token presentations across the three runs; preparing 10M
tokens does not mean all 10M were trained on.

### Interpretation and next step

For an illustrative schedule of 1B shared warm-up tokens plus 9B total
independent-worker token presentations, these rates imply **30.4 GPU-hours**
of training steps, or about **3,527 SUs** at the same allocation size.
This assumes workers run sequentially on one GPU at the same speed as worker
0. Overlap adds training presentations if it expands the token budget.

This is a short throughput measurement, not a full-run duration guarantee.
It excludes checkpoint, evaluation, setup, and other overhead; sequence
length 1024 has not been benchmarked. Worker timing covers only 90 measured
steps (1.33 seconds), so a longer confirmation run at the intended context
length and batch size is warranted before budgeting full pretraining.
Peak memory is PyTorch allocated memory, not all memory used on the GPU.
These are measured token rates, not measured TFLOP/s. No inference-service
network latency or TLS overhead was measured. Losses were finite, but
language quality was not evaluated.

### Reusing the installation

- Source: `/projects/will_taggart_mcll/rogue/source`
- Python environment: `/projects/will_taggart_mcll/rogue/venv`
- Results/checkpoints: `/projects/will_taggart_mcll/rogue/runs/a100-benchmark-9245383`
- Tokenized timing corpus: `/scratch/wtaggart/rogue-benchmark-10mt`

Load `Python/3.12.3-GCCcore-13.3.0` and activate the environment before
running commands. Use Slurm for GPU work. The saved submission script is
an exact record of this first run: do not rerun it unchanged, because data
preparation intentionally refuses an existing output directory. For a repeat,
reuse the existing data with the benchmark driver inside a new one-GPU
allocation and choose a fresh output directory.

Evidence: `summary.json`, `rogue-9245383.out`, `environment-lock.txt`,
`slurm-accounting.txt`, `benchmark.sbatch`, and `source-sha256.txt`.
The benchmark additions and results are saved locally; they have not been
published to the Hugging Face repository.
