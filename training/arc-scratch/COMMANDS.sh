#!/bin/bash
# Exact validation/deployment commands; no job submission or cancellation.
set -euo pipefail
cd /Users/will/VIBES/ROGUE/training/arc-scratch
python3 test_sync.py
bash -n future-gpu.sbatch
ssh -S /tmp/rogue-arc.p3or4A/control -o BatchMode=yes wtaggart@tinkercliffs1.arc.vt.edu 'mkdir -p /projects/will_taggart_mcll/rogue/tools/arc-scratch-v1'
scp -o ControlPath=/tmp/rogue-arc.p3or4A/control run.py test_sync.py future-gpu.sbatch README.md COMMANDS.sh wtaggart@tinkercliffs1.arc.vt.edu:/projects/will_taggart_mcll/rogue/tools/arc-scratch-v1/
ssh -S /tmp/rogue-arc.p3or4A/control -o BatchMode=yes wtaggart@tinkercliffs1.arc.vt.edu 'cd /projects/will_taggart_mcll/rogue/tools/arc-scratch-v1 && bash -n future-gpu.sbatch && sha256sum run.py test_sync.py future-gpu.sbatch README.md COMMANDS.sh > SHA256SUMS && squeue -j 9338645,9338646,9369041'
