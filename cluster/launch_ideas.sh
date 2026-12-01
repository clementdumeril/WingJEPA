#!/bin/bash
# Five ideas against the deafness of the JEPA world model to its commands (elevator -> pitch rate 6 % of the true
# response, rudder -> sideslip 1 %), on top of the hdot-fix runs (cluster/launch_hdot_fix.sh). Run ONCE, from the
# repository root on the login node; it only submits jobs (job ids in runs/ideas_jobs.txt). Runs are named
# <name>_advh_s<seed>, seeds 0 1 2, same settings S as the hdot-fix runs:
#   jepainv     jepa + inverse-dynamics loss (--lambda-inv 1): u_k read back from the encoder latents of the true
#               windows ending at k and k+1 and from u_{k-1}
#   jepainv01   the same with --lambda-inv 0.1
#   jepaaff     jepa with the control-affine predictor z' = z + f(z, w) + B(z) a (--predictor affine), ~ GRU size
#   jepatw2     jepa whose targets encode the last 2 states only (--target-window 2), less overlap with the context
#   jeparesid   residual head (no Newton-Euler, no prior) on the frozen trunk of jepa_advh: what the physics head
#               gains from bypassing the latent with (s_k, u_k), separated from what it gains from the physics
#   jepainvpi   physics head (null prior, as jepapi) on the frozen trunk of jepainv (waits for jepainv)
# Not launched: the identification head (--correction param) needs a fitted advanced_plane prior, and only the
# null prior exists (configs/priors/advanced_plane_nul.json), with which the coefficients cannot move.
# Each run is evaluated (scripts/eval_skyjepa.py); then, per seed, one closed-loop MPPI job (same settings as the
# hdot-fix runs, TECS included) on the new models and the references mlp, a0, jepa, jepapi of the same seed, in one
# json (runs/closed_loop/advh_ideas_s<seed>.json); and one command-response job on all the new runs.
# Expected A40 time: ~1 h per JEPA run (x 12), ~0.5 h per residual head (x 3), ~6 h per physics head (x 3, up to 16 h
# with its retry job), closed loop <= 6 h per seed, command response <= 3 h: about 40 GPU-hours in all.
#   DRY=1 bash cluster/launch_ideas.sh     # prints every sbatch command, submits nothing
#   bash cluster/launch_ideas.sh
set -uo pipefail
cd "$(dirname "$0")/.."
DRY=${DRY:-0}
DA=/global/scratch/users/$USER/WingJEPA/data/data_advanced
PR=configs/priors/advanced_plane_nul.json
S="--H 11 --channels 8,8,16 --dilations 1,2,4 --z-dim 24 --aircraft-input 0 --action-encoder 1 --T 20 --batch 2048 --warmup 4000 --steps1 24000 --sigreg-steps 20 --device cuda"
GW="-A ic_piml --partition=savio3_gpu --qos=a40_gpu3_ica --gres=gpu:A40:1 -c 8 --time=08:00:00 --exclude=n0214.savio3,n0215.savio3,n0262.savio3,n0263.savio3,n0264.savio3"
GPUENV="source cluster/compiler.sh; source /global/scratch/users/$USER/venvs/wingjepa-gpu/bin/activate"
CL="python scripts/closed_loop.py --config configs/data_advanced.yaml --n-train 100 --n-test 100 --duration 60 --seed 1 --samples 512 --horizon 20 --params-from runs/closed_loop/mppi_best.json --noise-std-from runs/mlp_adv_s0"
LOG=runs/ideas_jobs.txt
NEW="jepainv jepainv01 jepaaff jepatw2 jeparesid jepainvpi"
REF="mlp a0 jepa jepapi"

# refuse to run outside the repository root on Savio, or before the trunks of jeparesid exist
[ -f runs/closed_loop/mppi_best.json ] && [ -d "$DA" ] || {
    echo "missing runs/closed_loop/mppi_best.json or $DA: run this from the WingJEPA directory on Savio"; exit 1; }
for s in 0 1 2; do
    [ -f runs/jepa_advh_s$s/model.pt ] && [ ! -f runs/jepa_advh_s$s/resume.pt ] || {
        echo "runs/jepa_advh_s$s is missing or unfinished (trunk of jeparesid_advh_s$s): run cluster/launch_hdot_fix.sh first"
        exit 1; }
done
if [ "$DRY" = 1 ]; then
    echo "DRY run: nothing is submitted"
else
    mkdir -p runs/slurm runs/closed_loop
    echo "== $(date) ideas, commit $(git rev-parse --short HEAD)" >> $LOG
fi

logl() { [ "$DRY" = 1 ] || echo "$*" >> $LOG; }

# sbatch, or with DRY=1 the command printed and <job name> returned in place of the job id
sub() {
    local id
    if [ "$DRY" = 1 ]; then
        local name="" prev=""
        for x in "$@"; do [ "$prev" = "-J" ] && name=$x; prev=$x; done
        { printf 'sbatch --parsable'; printf ' %q' "$@"; printf '\n\n'; } >&2
        echo "<$name>"
        return 0
    fi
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
    logl "$n $j $LAST"
}

# closed loop of the models of one seed that have a model.pt when the job starts (a failed run is skipped); more
# models than a launch_hdot_fix.sh job, two of them physics heads: 6 h instead of 3 h
cl() {
    local s=$1 tag=$2 dep=$3
    shift 3
    local j
    j=$(sub $GW --time=06:00:00 --dependency=afterany:$dep -J cl-$tag-s$s -o runs/slurm/cl-$tag-s$s-%j.out \
        --wrap "$GPUENV && M=''; for r in $*; do [ -f runs/\${r}_advh_s$s/model.pt ] && M=\"\$M runs/\${r}_advh_s$s\"; done; $CL --controllers tecs \$M --out runs/closed_loop/advh_${tag}_s$s.json") || return
    logl "cl-$tag-s$s $j"
}

ALL=""
for s in 0 1 2; do
    O="--seed $s $S"
    D=""
    run jepainv_advh_s$s "" --mode jepa $O --lambda-inv 1; JI=$LAST; D="$D:$LAST"
    run jepainv01_advh_s$s "" --mode jepa $O --lambda-inv 0.1; D="$D:$LAST"
    run jepaaff_advh_s$s "" --mode jepa $O --predictor affine; D="$D:$LAST"
    run jepatw2_advh_s$s "" --mode jepa $O --target-window 2; D="$D:$LAST"
    run jeparesid_advh_s$s "" --mode c_jepa $O --head-kind residual --trunk runs/jepa_advh_s$s; D="$D:$LAST"
    run jepainvpi_advh_s$s "--dependency=afterok:$JI" --mode c_jepa $O --prior $PR --trunk runs/jepainv_advh_s$s
    D="$D:$LAST"
    cl $s ideas "${D#:}" $REF $NEW
    ALL="$ALL$D"
done

j=$(sub $GW --time=03:00:00 --dependency=afterany:${ALL#:} -J cr-ideas -o runs/slurm/cr-ideas-%j.out \
    --wrap "$GPUENV && M=''; for r in $NEW; do for s in 0 1 2; do d=runs/\${r}_advh_s\$s; [ -f \$d/model.pt ] && M=\"\$M \$d\"; done; done; python scripts/command_response.py --data-dir $DA --config configs/data_advanced.yaml --models \$M")
logl "cr-ideas $j"
if [ "$DRY" = 1 ]; then
    echo "DRY run done: nothing submitted"
else
    echo "submitted: see $LOG; queue: $(squeue -u $USER -h | wc -l) jobs"
fi
