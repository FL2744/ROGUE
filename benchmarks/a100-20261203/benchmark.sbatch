#!/bin/bash
#SBATCH --job-name=rogue-a100-bench
#SBATCH --account=will_taggart_mcll
#SBATCH --partition=a100_normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --signal=USR1@120
#SBATCH --output=/projects/will_taggart_mcll/rogue/benchmarks/rogue-%j.out
set -euo pipefail
export TERM=dumb
module load Python/3.12.3-GCCcore-13.3.0
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8
export HF_HOME=/scratch/wtaggart/rogue-cache/huggingface
export PIP_CACHE_DIR=/scratch/wtaggart/rogue-cache/pip
root=/projects/will_taggart_mcll/rogue
corpus=/scratch/wtaggart/rogue-benchmark-10mt
cd "$root/source"
printf '\nROGUE_STAGE=setup\n'
date -u
hostname
scontrol show job "$SLURM_JOB_ID"
bash scripts/bootstrap_arc.sh "$root"
py="$root/venv/bin/python"
printf '\nROGUE_STAGE=tests\n'
srun "$py" -m pytest -q
printf '\nROGUE_STAGE=prepare_10M_tokens\n'
if [ -e "$corpus" ]; then
  echo 'Benchmark corpus path already exists; refusing to replace it.' >&2
  exit 1
fi
srun "$py" -m rogue.cli prepare --config configs/rogue-100m.json \
  --revision 9bb295ddab0e05d785b879661af7260fed5140fc \
  --max-tokens 10000000 --output "$corpus"
printf '\nROGUE_STAGE=benchmark\n'
srun "$py" scripts/benchmark_arc.py --data-dir "$corpus" \
  --output "$root/runs/a100-benchmark-$SLURM_JOB_ID"
printf '\nROGUE_STAGE=complete\n'
date -u
