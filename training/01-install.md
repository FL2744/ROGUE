# 1. Install on ARC

## Connect and discover resources

From your Mac:

```bash
ssh YOUR_PID@tinkercliffs1.arc.vt.edu
```

Complete ARC's authentication, Duo and VPN requirements as applicable. On the login host:

```bash
quota
sinfo -o '%P %a %l %G'
sacctmgr show association user="$USER" format=Account,Partition,QOS -n
scontrol show partition a100_normal_q
module spider Python
```

Select an available **Python 3.11 or 3.12** module. Use its exact name in `module load`; module availability changes. The provided bootstrap uses the documented PyTorch 2.6.0 CUDA 12.4 wheel. The local release tests used a newer macOS CPU wheel; Linux/CUDA execution must be verified on ARC. Do not infer compatibility merely from successful installation.

[ARC A100 examples](https://docs.arc.vt.edu/resources/compute/00tinkercliffs.html) · [Slurm options](https://docs.arc.vt.edu/usage/job_scheduling/02_slurm_options.html) · [PyTorch wheel instructions](https://docs.pytorch.org/get-started/previous-versions/)

## Obtain the source

Set these paths for your account. Use the same values in subsequent pages:

```bash
export ROGUE_ROOT=/projects/YOUR_GROUP/rogue
export ROGUE_DATA=/scratch/$USER/rogue-data
export ROGUE_ACCOUNT=YOUR_SLURM_ACCOUNT
mkdir -p "$ROGUE_ROOT"
GIT_LFS_SKIP_SMUDGE=1 git clone https://huggingface.co/will-taggart/ROGUE "$ROGUE_ROOT/source"
cd "$ROGUE_ROOT/source"
git rev-parse HEAD
```

`GIT_LFS_SKIP_SMUDGE=1` avoids downloading the desktop binary and document binaries onto ARC. Source and configuration files remain usable. Record the commit for every experiment. Do not update a checkout being used by running jobs; use a separate versioned checkout instead.

## Allocate a GPU for setup and verification

```bash
salloc --account="$ROGUE_ACCOUNT" --partition=a100_normal_q \
  --nodes=1 --ntasks=1 --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=01:00:00
srun --pty bash -l
module load YOUR_AVAILABLE_PYTHON_MODULE
bash "$ROGUE_ROOT/source/scripts/bootstrap_arc.sh" "$ROGUE_ROOT"
```

The bootstrap creates `$ROGUE_ROOT/venv`, installs dependencies, records `runs/environment-lock.txt`, and checks that CUDA is visible. It does not submit training, download FineWeb, or overwrite an existing source checkout. Package installation requires outbound access from the allocated node. If site policy blocks this, use ARC's documented software/container workflow with staff assistance rather than moving compute onto the login host.

Within the allocated shell:

```bash
source "$ROGUE_ROOT/venv/bin/activate"
cd "$ROGUE_ROOT/source"
python -m pytest -q
python scripts/smoke.py --output "$ROGUE_ROOT/runs/tiny-smoke"
python -c 'import torch; print(torch.cuda.get_device_name()); print(torch.cuda.is_bf16_supported())'
```

The tests and tiny smoke run are deliberately CPU-small; they test mechanics, not model quality. `tiny-smoke` must be a new directory. The smoke workflow prepares synthetic text, trains all phases, merges workers, calibrates CAA, evaluates all worker subsets, and exercises separate TLS services. Local development certificates are generated temporarily and never uploaded.

Exit the compute shell and allocation when done. To rebuild a new environment, use a new path; do not upgrade dependencies while jobs are active. No system-wide packages are changed.
