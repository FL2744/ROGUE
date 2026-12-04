#!/usr/bin/env bash
# Run inside an allocated compute job. Python 3.11/3.12 and git must be loaded.
set -euo pipefail
root=${1:?Usage: bootstrap_arc.sh /absolute/project/rogue}
[[ "$root" = /* ]] || { echo 'An absolute installation path is required.' >&2; exit 1; }
python3 -c 'import sys; assert (3,11)<=sys.version_info[:2]<=(3,12), "Load Python 3.11 or 3.12 for the pinned CUDA wheel"'
mkdir -p "$root"
if [[ ! -e "$root/source" ]]; then
  GIT_LFS_SKIP_SMUDGE=1 git clone https://huggingface.co/will-taggart/ROGUE "$root/source"
else
  echo 'Using existing source checkout; no automatic overwrite or pull.'
fi
python3 -m venv "$root/venv"
"$root/venv/bin/python" -m pip install --upgrade pip
"$root/venv/bin/python" -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
"$root/venv/bin/python" -m pip install -e "$root/source[data,test]"
"$root/venv/bin/python" -m pip check
mkdir -p "$root/runs"
"$root/venv/bin/python" -m pip freeze > "$root/runs/environment-lock.txt"
"$root/venv/bin/python" -c 'import torch,ssl; print(torch.__version__,torch.version.cuda,ssl.OPENSSL_VERSION); print("CUDA available:",torch.cuda.is_available()); assert torch.cuda.is_available(), "Run setup verification inside a GPU allocation"'
