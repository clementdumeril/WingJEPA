#!/bin/bash
# Creates the Python environment used by the job scripts. Run once from the repository root, on the login node:
#   bash cluster/setup_env.sh          # CUDA build of torch (the default Linux wheel)
#   bash cluster/setup_env.sh cpu      # CPU build
# VENV: where to create it (default ~/.venvs/wingjepa). Load a Python >= 3.10 first if the system one is older.
set -euo pipefail
VENV=${VENV:-$HOME/.venvs/wingjepa}

python3 -m venv "$VENV"
source "$VENV/bin/activate"
python -m pip install --upgrade pip
if [ "${1:-}" = cpu ]; then
    python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
fi
python -m pip install --no-cache-dir -e ".[dev]"
mkdir -p runs/slurm                    # Slurm opens the log file before the script starts
python -c "import torch; print('torch', torch.__version__, '| CUDA build', torch.version.cuda)"
