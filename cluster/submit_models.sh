#!/bin/bash
# Submits the main models: one training job per model and seed, then one evaluation job per seed. The run names are those
# read by scripts/collect_results.py. Run from the repository root once the data exist:
#   bash cluster/submit_models.sh            # seeds 0 1 2
#   bash cluster/submit_models.sh 0          # one seed
set -euo pipefail
mkdir -p runs/slurm
PHYSICS="--prior configs/priors/advanced_plane_nul.json"

for s in ${@:-0 1 2}; do
    train() { sbatch --parsable ${AFTER:+-d afterok:$AFTER} cluster/train.sbatch "$1_advh_s$s" --seed "$s" "${@:2}"; }
    mlp=$(train mlp --mode mlp_direct)
    a0=$(train a0 --mode a0)
    jepa=$(train jepa --mode jepa)
    # heads on a frozen trunk start when the trunk is trained
    jepapi=$(AFTER=$jepa train jepapi --mode c_jepa $PHYSICS --trunk "runs/jepa_advh_s$s")
    a0pi=$(AFTER=$a0 train a0pi --mode c_jepa $PHYSICS --trunk "runs/a0_advh_s$s")
    # state-command head: the residual head without the latent (the trunk is loaded but not read)
    jepressu=$(AFTER=$jepa train jepressu --mode c_jepa --head-kind residual --head-inputs su --trunk "runs/jepa_advh_s$s")
    sbatch -d "afterok:$mlp:$jepapi:$a0pi:$jepressu" cluster/evaluate.sbatch "advh_main_s$s" \
        runs/{mlp,a0,jepa,jepapi,a0pi,jepressu}_advh_s"$s"
done
