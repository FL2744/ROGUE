#!/bin/bash
#SBATCH --job-name=rogue-1024-sweep
#SBATCH --account=will_taggart_mcll
#SBATCH --partition=a100_normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=/projects/will_taggart_mcll/rogue/benchmarks/rogue-1024-%j.out
set -euo pipefail
export TERM=dumb
module load Python/3.12.3-GCCcore-13.3.0
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
root=/projects/will_taggart_mcll/rogue
cd "$root/source"
scontrol show job "$SLURM_JOB_ID"
srun "$root/venv/bin/python" scripts/benchmark_arc_1024.py \
 --data-dir /scratch/wtaggart/rogue-benchmark-10mt \
 --init "$root/runs/a100-benchmark-9245383/warmup-b8/export" \
 --output "$root/runs/a100-seq1024-$SLURM_JOB_ID"
