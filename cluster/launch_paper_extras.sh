#!/bin/bash
# Short runs for the workshop paper, all after the vertical-speed fix, settings S of launch_hdot_fix.sh, seeds 0-2.
# Run ONCE, from the repository root on the login node; it only submits jobs (ids in runs/extras_jobs.txt):
#   DRY=1 bash cluster/launch_paper_extras.sh     # print the sbatch commands, submit nothing
#   bash cluster/launch_paper_extras.sh
# Runs (<name>_s<seed>):
#   a0T10_advh, jepaT10_advh       training unroll T = 10 (SkyJEPA trains its state-loss baseline at T = 10, the
#                                  JEPA at T = 20): the earlier T = 10 runs predate the fix
#   mlp_advh25pc, a0_advh25pc, jepa_advh25pc, and the same at 50pc
#                                  25 % and 50 % of the training flights (--train-frac, nested subsets), same number
#                                  of steps: is the model short of data? (100 % = the *_advh runs)
#   jepanosig_advh                 JEPA without SIGReg (--lambda-sig 0): ablation of the anti-collapse term
#   a0n_advh, jepan_advh           noisy past states in training (--input-noise 0.5, as mlpn_advh): every model gets
#                                  the same augmentation as the noise-trained MLP
# Each run: default evaluation (eval_skyjepa.py). The input-noise runs also get the open-loop robustness and
# realistic-sensor tests of launch_noisy_targets.sh (CPU). Closed loop (MPPI, settings of launch_hdot_fix.sh, TECS
# included), per seed: runs/closed_loop/advh_extras_s<seed>.json (every new run, 100 + 100 aircraft); and the
# input-noise runs on 50 extreme aircraft as launch_robustness.sh, clean, Gaussian 0.5, 1, 2 and severe turbulence:
# runs/closed_loop/robust_<cond>_s<seed>_in.json (compare with mlpn_advh in robust_<cond>_s<seed>_ctrl.json).
# Then the command response of every new run (command_response.py).
# Cost: 33 trainings of 15-25 min (~11 GPU-h), closed loop ~2 GPU-h per seed, 6 CPU jobs.
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd -P)
if [ "$(pwd -P)" != "$ROOT" ] || [ ! -f scripts/closed_loop.py ] || [ ! -f scripts/train_a.py ]; then
    echo "run this from the repository root: cd $ROOT && bash cluster/launch_paper_extras.sh" >&2
    exit 1
fi
DRY=${DRY:-0}
DA=/global/scratch/users/$USER/WingJEPA/data/data_advanced
REF=runs/mlp_advh_s0
S="--H 11 --channels 8,8,16 --dilations 1,2,4 --z-dim 24 --aircraft-input 0 --action-encoder 1 --T 20 --batch 2048 --warmup 4000 --steps1 24000 --sigreg-steps 20 --device cuda"
GW="-A ic_piml --partition=savio3_gpu --qos=a40_gpu3_ica --gres=gpu:A40:1 -c 8 --time=08:00:00 --exclude=n0214.savio3,n0215.savio3,n0262.savio3,n0263.savio3,n0264.savio3"
C="-A ic_piml -p savio4_htc -c 8 --mem=64G -t 04:00:00 --exclude=n0036.savio4,n0064.savio4,n0150.savio4,n0232.savio4"
GPUENV="source cluster/compiler.sh; source /global/scratch/users/$USER/venvs/wingjepa-gpu/bin/activate"
CPUENV="source cluster/compiler.sh; source /global/scratch/users/$USER/venvs/wingjepa/bin/activate"
CLMAIN="python scripts/closed_loop.py --config configs/data_advanced.yaml --n-train 100 --n-test 100 --duration 60 --seed 1 --samples 512 --horizon 20 --params-from runs/closed_loop/mppi_best.json --noise-std-from runs/mlp_adv_s0"
CLROB="python scripts/closed_loop.py --config configs/data_advanced.yaml --n-train 0 --n-test 50 --duration 60 --seed 1 --samples 512 --horizon 20 --params-from runs/closed_loop/mppi_best.json --noise-std-from $REF"
OL="--set test_long --noise-kinds gauss colored bias --noise-levels 0 0.1 0.25 0.5 1 2 --std-from $REF --realistic-noise 1 --tag _robust"
LOG=runs/extras_jobs.txt

missing=0
for f in runs/closed_loop/mppi_best.json $REF/config.json runs/mlp_adv_s0/config.json; do
    [ -f $f ] || { echo "missing $f: run this from the WingJEPA directory on Savio" >&2; missing=1; }
done
if [ $missing = 1 ]; then
    [ "$DRY" = 1 ] && echo "(DRY=1: printing the commands anyway)" >&2 || exit 1
fi
if [ "$DRY" != 1 ]; then
    mkdir -p runs/slurm runs/closed_loop
    echo "== $(date) paper extras, commit $(git rev-parse --short HEAD 2>/dev/null)" >> $LOG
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

# run NAME TRAIN_A OPTIONS...: train + default evaluation. Sets LAST = the training job. A run that already has a
# model.pt is skipped (LAST empty), so the launcher can be rerun after a failure.
run() {
    local n=$1
    shift
    LAST=""
    if [ "$DRY" != 1 ] && [ -f runs/$n/model.pt ]; then echo "exists: runs/$n" >&2; return 0; fi
    local tr="python scripts/train_a.py --data-dir $DA --set train --out runs/$n $*"
    local evc="python scripts/eval_skyjepa.py --data-dir $DA --models runs/$n"
    LAST=$(sub $GW -J $n -o runs/slurm/ex-$n-%j.out --wrap "$GPUENV && $tr && $evc") || { LAST=""; return; }
    log "$n $LAST"
}

# deps J1 J2 ...: "--dependency=afterany:J1:J2" over the non-empty ids, or nothing
deps() {
    local d="" j
    for j in "$@"; do [ -n "$j" ] && d="$d:$j"; done
    [ -n "$d" ] && echo "--dependency=afterany$d"
}

ALL=""
for s in 0 1 2; do
    O="--seed $s $S"
    SEED_JOBS=""
    NOISE_JOBS=""
    run a0T10_advh_s$s --mode a0 $O --T 10 --T-max 10; SEED_JOBS="$SEED_JOBS $LAST"
    run jepaT10_advh_s$s --mode jepa $O --T 10 --T-max 10; SEED_JOBS="$SEED_JOBS $LAST"
    for f in 25 50; do
        F="--train-frac 0.$f"
        run mlp_advh${f}pc_s$s --mode mlp_direct $O --mlp-hidden 50,50 $F; SEED_JOBS="$SEED_JOBS $LAST"
        run a0_advh${f}pc_s$s --mode a0 $O $F; SEED_JOBS="$SEED_JOBS $LAST"
        run jepa_advh${f}pc_s$s --mode jepa $O $F; SEED_JOBS="$SEED_JOBS $LAST"
    done
    run jepanosig_advh_s$s --mode jepa $O --lambda-sig 0; SEED_JOBS="$SEED_JOBS $LAST"
    for r in a0n jepan; do
        [ $r = a0n ] && md=a0 || md=jepa
        run ${r}_advh_s$s --mode $md $O --input-noise 0.5; SEED_JOBS="$SEED_JOBS $LAST"; NOISE_JOBS="$NOISE_JOBS $LAST"
        j=$(sub $C $(deps $LAST) -J ol-${r}_advh_s$s -o runs/slurm/ex-ol-${r}_advh_s$s-%j.out \
            --wrap "$CPUENV && [ -f runs/${r}_advh_s$s/model.pt ] && python scripts/eval_skyjepa.py --data-dir $DA --models runs/${r}_advh_s$s $OL") && log "ol-${r}_advh_s$s $j"
    done
    ALL="$ALL $SEED_JOBS"

    # closed loop of every new run of this seed that has a model.pt when the job starts
    NEW="a0T10_advh jepaT10_advh mlp_advh25pc a0_advh25pc jepa_advh25pc mlp_advh50pc a0_advh50pc jepa_advh50pc jepanosig_advh a0n_advh jepan_advh"
    out=runs/closed_loop/advh_extras_s$s.json
    j=$(sub $GW --time=05:00:00 $(deps $SEED_JOBS) -J ex-cl-s$s -o runs/slurm/ex-cl-s$s-%j.out \
        --wrap "$GPUENV && M=''; for r in $NEW; do [ -f runs/\${r}_s$s/model.pt ] && M=\"\$M runs/\${r}_s$s\"; done; [ -n \"\$M\" ] || { echo 'no trained model'; exit 1; }; if [ -f $out ]; then echo 'exists: $out'; else $CLMAIN --controllers tecs \$M --out $out; fi") && log "ex-cl-s$s $j"

    # input-noise runs in the noise and turbulence conditions of launch_robustness.sh
    body="M=''; for r in a0n jepan; do [ -f runs/\${r}_advh_s$s/model.pt ] && M=\"\$M runs/\${r}_advh_s$s\"; done; [ -n \"\$M\" ] || { echo 'no trained model'; exit 1; };"
    for c in clean gauss0.5 gauss1 gauss2 turb-severe; do
        case $c in
            clean) ca="" ;;
            gauss*) ca="--noise ${c#gauss} --noise-kind gauss" ;;
            turb-severe) ca="--turbulence severe" ;;
        esac
        o=runs/closed_loop/robust_${c}_s${s}_in.json
        body="$body if [ -f $o ]; then echo 'exists: $o'; else $CLROB --controllers \$M --out $o $ca || echo 'FAILED $c'; fi;"
    done
    j=$(sub $GW --time=05:00:00 $(deps $NOISE_JOBS) -J ex-rob-s$s -o runs/slurm/ex-rob-s$s-%j.out \
        --wrap "$GPUENV && $body") && log "ex-rob-s$s $j"
done

# command response (elevator, throttle, aileron) of every new run that finished
NEWGLOB="a0T10_advh jepaT10_advh mlp_advh25pc a0_advh25pc jepa_advh25pc mlp_advh50pc a0_advh50pc jepa_advh50pc jepanosig_advh a0n_advh jepan_advh"
j=$(sub $GW --time=03:00:00 $(deps $ALL) -J ex-cr -o runs/slurm/ex-cr-%j.out \
    --wrap "$GPUENV && M=''; for r in $NEWGLOB; do for s in 0 1 2; do [ -f runs/\${r}_s\$s/model.pt ] && M=\"\$M runs/\${r}_s\$s\"; done; done; python scripts/command_response.py --data-dir $DA --config configs/data_advanced.yaml --models \$M") && log "ex-cr $j"

if [ "$DRY" = 1 ]; then
    echo "DRY=1: nothing submitted" >&2
else
    echo "submitted: see $LOG; queue: $(squeue -u $USER -h | wc -l) jobs"
fi
