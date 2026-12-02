#!/bin/bash
# Training as on real flight logs: is the JEPA more useful when the true state is never known? The past AND the
# training targets carry the realistic sensor noise and offset of a small autopilot (wingjepa/data/sensors.py,
# train_a.py --noisy-targets 1); the state losses are graded on measurements, the JEPA targets encode measured windows.
# Evaluation against the clean simulator truth. Run ONCE, from the repository root on the login node; it only
# submits jobs (ids in runs/noisy_targets_jobs.txt):
#   DRY=1 bash cluster/launch_noisy_targets.sh     # print the sbatch commands, submit nothing
#   bash cluster/launch_noisy_targets.sh
# Runs <model>_advnt_s<seed>, seeds 0-2, settings S of launch_hdot_fix.sh:
#   mlp     plain MLP on states            a0      latent model, state prediction loss
#   jepa    latent model, JEPA loss        jepapi  physics head on the frozen jepa_advnt trunk
# Each run: default evaluation, then the open-loop robustness test of launch_robustness.sh plus the realistic-sensor
# test (eval_skyjepa.py --realistic-noise 1), same units (std of runs/mlp_advh_s0). The existing clean-trained runs
# (mlp, mlpn, a0, jepa, jepapi, jepaphys _advh) get the same open-loop tests, for the comparison. Closed loop (MPPI,
# settings of launch_robustness.sh, 50 extreme aircraft) of the new runs in 3 conditions already flown by the
# clean-trained runs: clean, Gaussian noise 0.5, severe turbulence -> runs/closed_loop/robust_<cond>_s<seed>_nt.json.
# Tables: python scripts/robustness_table.py --open-loop
# Cost: ~0.3 (mlp) + 0.3 (a0) + ~1 (jepa) + ~6.5 (jepapi) GPU-h per seed, closed loop ~1 GPU-h per seed: ~25 GPU-h.
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd -P)
if [ "$(pwd -P)" != "$ROOT" ] || [ ! -f scripts/closed_loop.py ] || [ ! -f scripts/train_a.py ]; then
    echo "run this from the repository root: cd $ROOT && bash cluster/launch_noisy_targets.sh" >&2
    exit 1
fi
DRY=${DRY:-0}
DA=/global/scratch/users/$USER/WingJEPA/data/data_advanced
PR=configs/priors/advanced_plane_nul.json
REF=runs/mlp_advh_s0
S="--H 11 --channels 8,8,16 --dilations 1,2,4 --z-dim 24 --aircraft-input 0 --action-encoder 1 --T 20 --batch 2048 --warmup 4000 --steps1 24000 --sigreg-steps 20 --device cuda"
GW="-A ic_piml --partition=savio3_gpu --qos=a40_gpu3_ica --gres=gpu:A40:1 -c 8 --time=08:00:00 --exclude=n0214.savio3,n0215.savio3,n0262.savio3,n0263.savio3,n0264.savio3"
C="-A ic_piml -p savio4_htc -c 8 --mem=64G -t 04:00:00 --exclude=n0036.savio4,n0064.savio4,n0150.savio4,n0232.savio4"
GPUENV="source cluster/compiler.sh; source /global/scratch/users/$USER/venvs/wingjepa-gpu/bin/activate"
CPUENV="source cluster/compiler.sh; source /global/scratch/users/$USER/venvs/wingjepa/bin/activate"
CL="python scripts/closed_loop.py --config configs/data_advanced.yaml --n-train 0 --n-test 50 --duration 60 --seed 1 --samples 512 --horizon 20 --params-from runs/closed_loop/mppi_best.json --noise-std-from $REF"
OL="--set test_long --noise-kinds gauss colored bias --noise-levels 0 0.1 0.25 0.5 1 2 --std-from $REF --realistic-noise 1 --tag _robust"
LOG=runs/noisy_targets_jobs.txt

missing=0
for f in runs/closed_loop/mppi_best.json $REF/config.json; do
    [ -f $f ] || { echo "missing $f: run this from the WingJEPA directory on Savio" >&2; missing=1; }
done
if [ $missing = 1 ]; then
    [ "$DRY" = 1 ] && echo "(DRY=1: printing the commands anyway)" >&2 || exit 1
fi
if [ "$DRY" != 1 ]; then
    mkdir -p runs/slurm runs/closed_loop
    echo "== $(date) noisy targets, commit $(git rev-parse --short HEAD 2>/dev/null)" >> $LOG
fi

log() { [ "$DRY" = 1 ] || echo "$*" >> $LOG; }
sub() {                                   # sbatch; DRY=1: print the command, return DRY:<job name> as its id
    if [ "$DRY" = 1 ]; then
        local x prev="" name=job
        for x in "$@"; do [ "$prev" = -J ] && name=$x; prev=$x; done
        { printf 'sbatch --parsable'; printf ' %q' "$@"; echo; echo; } >&2
        echo "DRY:$name"
        return 0
    fi
    local id
    id=$(sbatch --parsable "$@") || { echo "SUBMISSION FAILED: $*" | tee -a $LOG >&2; return 1; }
    echo "$id"
}

# run NAME DEPENDENCY TRAIN_A OPTIONS...: train + default evaluation, physics head with a retry job, then the
# open-loop robustness + realistic-sensor tests on the CPU. Sets LAST = the job that ends the training.
run() {
    local n=$1 dep=$2
    shift 2
    local tr="python scripts/train_a.py --data-dir $DA --set train --out runs/$n $*"
    local evc="python scripts/eval_skyjepa.py --data-dir $DA --models runs/$n"
    local j
    j=$(sub $GW $dep -J $n -o runs/slurm/nt-$n-%j.out --wrap "$GPUENV && $tr && $evc") || return
    LAST=$j
    if [[ "$*" == *"--mode c_"* ]]; then
        LAST=$(sub $GW -J $n-retry --dependency=afterany:$j -o runs/slurm/nt-$n-retry-%j.out \
            --wrap "$GPUENV && if [ -f runs/$n/resume.pt ]; then $tr && $evc; else echo already finished; fi") || return
    fi
    log "$n $j $LAST"
    j=$(sub $C --dependency=afterany:$LAST -J ol-$n -o runs/slurm/nt-ol-$n-%j.out \
        --wrap "$CPUENV && [ -f runs/$n/model.pt ] && python scripts/eval_skyjepa.py --data-dir $DA --models runs/$n $OL") || return
    log "ol-$n $j"
}

for s in 0 1 2; do
    O="--seed $s $S --noisy-targets 1"
    DEPS=""
    run mlp_advnt_s$s "" --mode mlp_direct $O --mlp-hidden 50,50; DEPS="$DEPS:$LAST"
    run a0_advnt_s$s "" --mode a0 $O; DEPS="$DEPS:$LAST"
    run jepa_advnt_s$s "" --mode jepa $O; J=$LAST; DEPS="$DEPS:$LAST"
    run jepapi_advnt_s$s "--dependency=afterok:$J" --mode c_jepa $O --prior $PR --trunk runs/jepa_advnt_s$s
    DEPS="$DEPS:$LAST"
    body="M=''; for r in mlp a0 jepa jepapi; do [ -f runs/\${r}_advnt_s$s/model.pt ] && M=\"\$M runs/\${r}_advnt_s$s\"; done;"
    body="$body [ -n \"\$M\" ] || { echo 'no trained model'; exit 1; };"
    for c in clean gauss0.5 turb-severe; do
        case $c in
            clean) ca="" ;;
            gauss0.5) ca="--noise 0.5 --noise-kind gauss" ;;
            turb-severe) ca="--turbulence severe" ;;
        esac
        out=runs/closed_loop/robust_${c}_s${s}_nt.json
        body="$body if [ -f $out ]; then echo 'exists: $out'; else $CL --controllers \$M --out $out $ca || echo 'FAILED $c'; fi;"
    done
    j=$(sub $GW --time=05:00:00 --dependency=afterany${DEPS} -J nt-cl-s$s -o runs/slurm/nt-cl-s$s-%j.out \
        --wrap "$GPUENV && $body") || continue
    log "nt-cl-s$s $j"
done

# the clean-trained runs, same open-loop tests (their _robust file is rewritten with the realistic test added)
for r in mlp mlpn a0 jepa jepapi jepaphys; do
    for s in 0 1 2; do
        n=${r}_advh_s$s
        [ "$DRY" = 1 ] || [ -f runs/$n/model.pt ] || { echo "note: runs/$n/model.pt missing, skipped" >&2; continue; }
        j=$(sub $C -J ol-real-$n -o runs/slurm/nt-ol-real-$n-%j.out \
            --wrap "$CPUENV && python scripts/eval_skyjepa.py --data-dir $DA --models runs/$n $OL") || continue
        log "ol-real-$n $j"
    done
done
[ "$DRY" = 1 ] || echo "submitted: see $LOG; queue: $(squeue -u $USER -h | wc -l) jobs"
