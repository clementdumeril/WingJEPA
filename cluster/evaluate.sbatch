#!/bin/bash
# Command response, sensor noise and MPPI flights of trained models.
#   sbatch cluster/evaluate.sbatch advh_main_s0 runs/mlp_advh_s0 runs/jepapi_advh_s0
# Writes command_response.json and eval_skyjepa_test_long_robust.json in each run directory, and
# runs/closed_loop/<first argument>.json: 100 in-range and 100 extreme aircraft, 60 s each, with TECS as reference.
#SBATCH --job-name=wingjepa-eval
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --output=runs/slurm/%x-%j.out
set -euo pipefail
source cluster/compiler.sh
source "${VENV:-$HOME/.venvs/wingjepa}/bin/activate"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
DATA=${DATA:-data/data_advanced}
OUT=runs/closed_loop/$1.json
shift
python scripts/closed_loop.py --controllers tecs "$@" --out "$OUT" --n-train 100 --n-test 100 --duration 60 --seed 1 \
    --samples 512 --horizon 20
python scripts/command_response.py --data-dir "$DATA" --models "$@"
python scripts/eval_skyjepa.py --data-dir "$DATA" --models "$@" --tag _robust --noise-kinds gauss colored bias \
    --noise-levels 0 0.1 0.25 0.5 1 2 --realistic-noise 1
