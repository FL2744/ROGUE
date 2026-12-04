#!/bin/bash
#SBATCH --job-name=rogue-full-train
#SBATCH --account=will_taggart_mcll
#SBATCH --partition=a100_normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=/projects/will_taggart_mcll/rogue/campaigns/fineweb10bt-20261204/logs/train-%j.out
#SBATCH --gres=gpu:1
#SBATCH --signal=USR1@180
set -euo pipefail
export TERM=dumb
module load Python/3.12.3-GCCcore-13.3.0
campaign=/projects/will_taggart_mcll/rogue/campaigns/fineweb10bt-20261204
cd "$campaign/source"
export PYTHONPATH="$campaign/source"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8
export HF_HOME=/scratch/wtaggart/rogue-cache/huggingface
export TOKENIZERS_PARALLELISM=false
scontrol show job "$SLURM_JOB_ID"
srun /projects/will_taggart_mcll/rogue/venv/bin/python scripts/full_pretrain.py --campaign "$campaign"
