#!/bin/bash
# Trains one model, then runs its open-loop evaluation. The arguments after the run name go to scripts/train_a.py:
#   sbatch cluster/train.sbatch mlp_advh_s0 --mode mlp_direct --seed 0
# Writes runs/<name>/ (model.pt, config.json, log.json, eval_skyjepa_test_long.json).
# If the time limit stops the job, submit the same command again: it continues from runs/<name>/resume.pt.
#SBATCH --job-name=wingjepa-train
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --output=runs/slurm/%x-%j.out
set -euo pipefail
source "${VENV:-$HOME/.venvs/wingjepa}/bin/activate"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
DATA=${DATA:-data/data_advanced}
NAME=$1
shift
# architecture and schedule shared by every model (docs/METHOD.md)
COMMON="--H 11 --channels 8,8,16 --dilations 1,2,4 --z-dim 24 --aircraft-input 0 --action-encoder 1 --T 20
        --batch 2048 --warmup 4000 --steps1 24000 --steps2 20000 --sigreg-steps 20 --device auto"
python scripts/train_a.py --data-dir "$DATA" --out "runs/$NAME" $COMMON "$@"
python scripts/eval_skyjepa.py --data-dir "$DATA" --models "runs/$NAME"
