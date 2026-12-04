#!/bin/bash
#SBATCH --job-name=rogue-accuracy
#SBATCH --account=will_taggart_mcll
#SBATCH --partition=a100_normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=/projects/will_taggart_mcll/rogue/campaigns/fineweb10bt-20261204/logs/accuracy-%j.out
set -euo pipefail
module load Python/3.12.3-GCCcore-13.3.0
campaign=/projects/will_taggart_mcll/rogue/campaigns/fineweb10bt-20261204
cd "$campaign/accuracy-evaluation/source"
export PYTHONPATH="$PWD"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=8
export PYTHONUNBUFFERED=1
mkdir -p "$campaign/accuracy-evaluation/results"
for stage in warmup merged; do
    model="$campaign/runs/merged"
    if [ "$stage" = warmup ]; then model="$campaign/runs/warmup/export"; fi
    srun /projects/will_taggart_mcll/rogue/venv/bin/python -m rogue.cli evaluate \
      --model "$model" --data "$campaign/data/validation.bin" \
      --seq 1024 --batches 128 --method probability --device cuda --threads 8 \
      --output "$campaign/accuracy-evaluation/results/$stage-$SLURM_JOB_ID.json"
done
