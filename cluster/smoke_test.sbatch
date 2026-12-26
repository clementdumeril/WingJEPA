#!/bin/bash
# End-to-end check in a few minutes: 12 short flights, a few training steps of each kind of model, then the evaluation and
# a tiny closed loop. Nothing in runs/smoke is meaningful. Also runs without Slurm: bash cluster/smoke_test.sbatch
#SBATCH --job-name=wingjepa-smoke
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --output=runs/slurm/%x-%j.out
set -euo pipefail
source "${VENV:-$HOME/.venvs/wingjepa}/bin/activate"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
S=runs/smoke
rm -rf $S
python scripts/generate_flights.py --config configs/data_advanced.yaml --set smoke --shard 0 --n-shards 1 --out $S/data
D="--data-dir $S/data/data_advanced"
T="python scripts/train_a.py $D --set smoke --H 11 --channels 8,8,16 --dilations 1,2,4 --z-dim 24 --aircraft-input 0
   --action-encoder 1 --T 10 --steps1 20 --steps2 20 --warmup 5 --batch 64 --eval-every 10 --val-windows 128"
PRIOR=configs/priors/advanced_plane_nul.json
$T --out $S/mlp --mode mlp_direct
$T --out $S/predictive --mode a0
$T --out $S/jepa --mode jepa
$T --out $S/wingjepa --mode c_jepa --prior $PRIOR --trunk $S/jepa
M="$S/mlp $S/predictive $S/jepa $S/wingjepa"
python scripts/eval_skyjepa.py $D --set smoke --models $M --horizon-s 2 --max-rollouts 16
python scripts/command_response.py $D --set smoke --models $M --max-rollouts 16
python scripts/closed_loop.py --controllers tecs $M --out $S/closed_loop.json --n-train 2 --n-test 2 --duration 2 \
    --samples 16 --horizon 10 --device cpu
echo "smoke test passed"
