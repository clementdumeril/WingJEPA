#!/bin/bash
# Retraining after the vertical-speed fix (wingjepa/data/windows.py: backward difference, as measured in flight,
# instead of the central difference that put h_{k+1} in step k). Run ONCE, from the repository root on the login
# node; it only submits jobs (job ids in runs/advh_jobs.txt). Runs are named <model>_advh_s<seed>:
#   mlpT1, mlp        plain MLP on states, training unroll T = 1 and T = 20
#   pred, a0          latent model, state prediction loss, T = 1 and T = 20
#   jepaT1, jepa      latent model, JEPA loss, T = 1 and T = 20
#   jepahyb01, jepahyb1   hybrid JEPA (--lambda-pred 0.1 and 1): JEPA loss + state error through the trunk, T = 20
#   jepapi            physics head on the frozen trunk of jepa (SkyJEPA's physics probe)
#   jepaphys          physics-informed JEPA: JEPA loss + 0.1 * state error of the physics head (Newton-Euler), which
#                     also trains the latent in stage 1; then the physics head is refit on the frozen trunk
# Each run is evaluated (scripts/eval_skyjepa.py); then, per seed, closed-loop MPPI (same settings as the unroll
# sweep) of every finished model, and one command-response job on all the runs.
#   bash cluster/launch_hdot_fix.sh
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/slurm runs/closed_loop
DA=/global/scratch/users/$USER/WingJEPA/data/data_advanced
PR=configs/priors/advanced_plane_nul.json
S="--H 11 --channels 8,8,16 --dilations 1,2,4 --z-dim 24 --aircraft-input 0 --action-encoder 1 --T 20 --batch 2048 --warmup 4000 --steps1 24000 --sigreg-steps 20 --device cuda"
GW="-A ic_piml --partition=savio3_gpu --qos=a40_gpu3_ica --gres=gpu:A40:1 -c 8 --time=08:00:00 --exclude=n0214.savio3,n0215.savio3,n0262.savio3,n0263.savio3,n0264.savio3"
GPUENV="source cluster/compiler.sh; source /global/scratch/users/$USER/venvs/wingjepa-gpu/bin/activate"
CL="python scripts/closed_loop.py --config configs/data_advanced.yaml --n-train 100 --n-test 100 --duration 60 --seed 1 --samples 512 --horizon 20 --params-from runs/closed_loop/mppi_best.json --noise-std-from runs/mlp_adv_s0"
LOG=runs/advh_jobs.txt
[ -f runs/closed_loop/mppi_best.json ] || { echo "missing runs/closed_loop/mppi_best.json: run this from the WingJEPA directory on Savio"; exit 1; }
echo "== $(date) hdot fix, commit $(git rev-parse --short HEAD)" >> $LOG

sub() {
    local id
    id=$(sbatch --parsable "$@") || { echo "SUBMISSION FAILED: $*" | tee -a $LOG >&2; return 1; }
    echo "$id"
}

# run NAME DEPENDENCY TRAIN_A OPTIONS...: train + evaluate; physics heads get a retry job if the 8 h limit stopped
# them. Sets LAST = the job that ends the run.
run() {
    local n=$1 dep=$2
    shift 2
    local tr="python scripts/train_a.py --data-dir $DA --set train --out runs/$n $*"
    local evc="python scripts/eval_skyjepa.py --data-dir $DA --models runs/$n"
    local j
    j=$(sub $GW $dep -J $n -o runs/slurm/$n-%j.out --wrap "$GPUENV && $tr && $evc") || return
    LAST=$j
    if [[ "$*" == *"--mode c_"* || "$*" == *"--prior"* ]]; then
        LAST=$(sub $GW -J $n-retry --dependency=afterany:$j -o runs/slurm/$n-retry-%j.out \
            --wrap "$GPUENV && if [ -f runs/$n/resume.pt ]; then $tr && $evc; else echo already finished; fi") || return
    fi
    echo "$n $j $LAST" >> $LOG
}

# closed loop of the models of one seed that have a model.pt when the job starts (a failed run is skipped)
cl() {
    local s=$1 tag=$2 dep=$3
    shift 3
    local j
    j=$(sub $GW --time=03:00:00 --dependency=afterany:$dep -J cl-$tag-s$s -o runs/slurm/cl-$tag-s$s-%j.out \
        --wrap "$GPUENV && M=''; for r in $*; do [ -f runs/\${r}_advh_s$s/model.pt ] && M=\"\$M runs/\${r}_advh_s$s\"; done; $CL --controllers tecs \$M --out runs/closed_loop/advh_${tag}_s$s.json") || return
    echo "cl-$tag-s$s $j" >> $LOG
}

ALL=""
for s in 0 1 2; do
    O="--seed $s $S"
    MAIN=""
    run mlpT1_advh_s$s "" --mode mlp_direct $O --mlp-hidden 50,50 --T 1 --T-max 1; MAIN="$MAIN:$LAST"
    run mlp_advh_s$s "" --mode mlp_direct $O --mlp-hidden 50,50; MAIN="$MAIN:$LAST"
    run pred_advh_s$s "" --mode a0 $O --T 1 --T-max 1; MAIN="$MAIN:$LAST"
    run a0_advh_s$s "" --mode a0 $O; MAIN="$MAIN:$LAST"
    run jepaT1_advh_s$s "" --mode jepa $O --T 1 --T-max 1; MAIN="$MAIN:$LAST"
    run jepa_advh_s$s "" --mode jepa $O; J=$LAST; MAIN="$MAIN:$LAST"
    run jepahyb01_advh_s$s "" --mode jepa $O --lambda-pred 0.1; MAIN="$MAIN:$LAST"
    run jepahyb1_advh_s$s "" --mode jepa $O --lambda-pred 1; MAIN="$MAIN:$LAST"
    run jepapi_advh_s$s "--dependency=afterok:$J" --mode c_jepa $O --prior $PR --trunk runs/jepa_advh_s$s; PI=$LAST
    run jepaphys_advh_s$s "" --mode jepa $O --lambda-pred 0.1 --prior $PR; PI="$PI:$LAST"
    cl $s main "${MAIN#:}" mlpT1 mlp pred a0 jepaT1 jepa jepahyb01 jepahyb1
    cl $s pi "$PI" jepapi jepaphys
    ALL="$ALL:${MAIN#:}:$PI"
done

j=$(sub $GW --time=03:00:00 --dependency=afterany:${ALL#:} -J cr-advh -o runs/slurm/cr-advh-%j.out \
    --wrap "$GPUENV && M=''; for d in runs/*_advh_s[0-2]; do [ -f \$d/model.pt ] && M=\"\$M \$d\"; done; python scripts/command_response.py --data-dir $DA --config configs/data_advanced.yaml --models \$M")
echo "cr-advh $j" >> $LOG
echo "submitted: see $LOG; queue: $(squeue -u $USER -h | wc -l) jobs"
