#!/bin/bash
# Flight generation, one shard per array task: <data config> <set> <number of shards> [--out <directory>]
#   sbatch --array=0-19 cluster/gen_data.sbatch configs/data_advanced.yaml train 20
#   sbatch --array=0-3  cluster/gen_data.sbatch configs/data_advanced.yaml test_long 4
#SBATCH --job-name=wingjepa-data
#SBATCH --cpus-per-task=1
#SBATCH --time=02:00:00
#SBATCH --output=runs/slurm/%x-%A_%a.out
set -euo pipefail
source "${VENV:-$HOME/.venvs/wingjepa}/bin/activate"
export OMP_NUM_THREADS=1
python scripts/generate_flights.py --config "$1" --set "$2" --shard "$SLURM_ARRAY_TASK_ID" --n-shards "$3" \
    "${@:4}"
