#!/bin/bash
#SBATCH --job-name=rogue-scratch
#SBATCH --account=will_taggart_mcll
#SBATCH --partition=a100_normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=120:00:00
#SBATCH --signal=B:USR1@180
set -euo pipefail
umask 077
module load Python/3.12.3-GCCcore-13.3.0
: "${1:?Pass a new project experiment directory}" "${2:?Pass entry script, e.g. train.py}"
# exec lets the runner receive Slurm's pre-timeout signal and forward it to srun.
exec /projects/will_taggart_mcll/rogue/venv/bin/python /projects/will_taggart_mcll/rogue/tools/arc-scratch-v1/run.py "$1" "$2"
