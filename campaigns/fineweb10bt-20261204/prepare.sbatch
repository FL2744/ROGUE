#!/bin/bash
#SBATCH --job-name=rogue-full-prepare
#SBATCH --account=will_taggart_mcll
#SBATCH --partition=normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=/projects/will_taggart_mcll/rogue/campaigns/fineweb10bt-20261204/logs/prepare-%j.out
set -euo pipefail
export TERM=dumb
module load Python/3.12.3-GCCcore-13.3.0
campaign=/projects/will_taggart_mcll/rogue/campaigns/fineweb10bt-20261204
cd "$campaign/source"
export PYTHONPATH="$campaign/source"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export HF_HOME=/scratch/wtaggart/rogue-cache/huggingface
export TOKENIZERS_PARALLELISM=false
scontrol show job "$SLURM_JOB_ID"
srun /projects/will_taggart_mcll/rogue/venv/bin/python scripts/prepare_full.py --campaign "$campaign"
