#!/bin/bash
# Robustness search: is there a condition where the JEPA + physics head (jepapi, jepaphys) flies or predicts better than
# the plain MLP (mlp)? Sensor noise, turbulence and gusts, on extreme aircraft only, with the control runs needed to
# make such a claim fair. Run ONCE, from the repository root on the login node; it only submits jobs (ids in
# runs/robust_jobs.txt):
#   DRY=1 bash cluster/launch_robustness.sh          # print the sbatch commands, submit nothing (works anywhere)
#   bash cluster/launch_robustness.sh                # every part
#   bash cluster/launch_robustness.sh cl ol          # some parts only
# Parts (GPU time on the A40; closed-loop figures assume ~3 min per MLP / latent controller and ~6 min per physics-head
# controller for 50 aircraft x 70 s, warm-up and model loading included: check the first job and rescale):
#   cl    closed loop (MPPI, settings of launch_hdot_fix.sh) of the existing runs mlp, a0, jepa, jepapi, jepaphys
#         (seeds 0-2, those with a model.pt) + TECS (seed-0 file only: it has no training seed), 50 extreme aircraft,
#         flight seed 1, 15 conditions: clean; Gaussian noise 0.25, 0.5, 1, 2; colored noise (AR(1), rho 0.95)
#         0.1, 0.25, 0.5, 1; Dryden turbulence light, moderate, severe; (1 - cos) gusts up to 2, 4, 6 m/s per axis.
#         Noise in std of runs/mlp_advh_s0 (the training std of every compared run). One JSON per condition and seed:
#         runs/closed_loop/robust_<cond>_s<seed>.json. 12 jobs (4 condition families x 3 seeds): ~16 GPU-h
#   ol    open-loop robustness (eval_skyjepa.py, CPU): Gaussian, colored and bias noise at 0, 0.1, 0.25, 0.5, 1, 2 std
#         on the past states, median normalized state error over 1 s, same unit; one CPU job per run:
#         runs/<run>/eval_skyjepa_test_long_robust.json. 0 GPU-h (~15 CPU jobs of < 1 h)
#   ctrl  control runs (names <name>_advh_s<seed>, seeds 0-2, settings S of launch_hdot_fix.sh), each evaluated (default
#         eval + the ol test), then flown in the same 15 conditions (robust_<cond>_s<seed>_ctrl.json) once trained
#         (their ol test and closed loop are part of ctrl, whatever other parts are asked):
#           mlpac    plain MLP + the true mass and inertias as input (--aircraft-input 1): the physics heads' privilege
#           mlpn     plain MLP trained with noisy past states (--input-noise 0.5, as launch_followups.sh): is a noise
#                    win of the physics head more than what plain data augmentation gives?
#           cdirect  physics head trained end to end with the trunk, no JEPA (c_direct): does the JEPA trunk add anything?
#           a0pi     physics head on the frozen a0 trunk (c_jepa --trunk a0): JEPA trunk vs state-loss trunk, same head
#         training ~0.25 + 0.25 + ~6.5 + ~4.2 GPU-h per seed (physics heads uncompiled, as jepapi / jepaphys) =
#         ~34 GPU-h; closed loop 12 jobs, ~14 GPU-h
# Total: ~16 (cl) + ~48 (ctrl) = ~64 GPU-h; without ctrl ~16 GPU-h. Aggregation: python scripts/robustness_table.py
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd -P)
if [ "$(pwd -P)" != "$ROOT" ] || [ ! -f scripts/closed_loop.py ] || [ ! -f scripts/train_a.py ]; then
    echo "run this from the repository root: cd $ROOT && bash cluster/launch_robustness.sh" >&2
    exit 1
fi
DRY=${DRY:-0}
DA=/global/scratch/users/$USER/WingJEPA/data/data_advanced
PR=configs/priors/advanced_plane_nul.json
REF=runs/mlp_advh_s0                      # noise unit: its training std = that of every *_advh_* run
S="--H 11 --channels 8,8,16 --dilations 1,2,4 --z-dim 24 --aircraft-input 0 --action-encoder 1 --T 20 --batch 2048 --warmup 4000 --steps1 24000 --sigreg-steps 20 --device cuda"
GW="-A ic_piml --partition=savio3_gpu --qos=a40_gpu3_ica --gres=gpu:A40:1 -c 8 --time=08:00:00 --exclude=n0214.savio3,n0215.savio3,n0262.savio3,n0263.savio3,n0264.savio3"
C="-A ic_piml -p savio4_htc -c 8 --mem=64G -t 02:00:00 --exclude=n0036.savio4,n0064.savio4,n0150.savio4,n0232.savio4"
GPUENV="source cluster/compiler.sh; source /global/scratch/users/$USER/venvs/wingjepa-gpu/bin/activate"
CPUENV="source cluster/compiler.sh; source /global/scratch/users/$USER/venvs/wingjepa/bin/activate"
CL="python scripts/closed_loop.py --config configs/data_advanced.yaml --n-train 0 --n-test 50 --duration 60 --seed 1 --samples 512 --horizon 20 --params-from runs/closed_loop/mppi_best.json --noise-std-from $REF"
OL="--set test_long --noise-kinds gauss colored bias --noise-levels 0 0.1 0.25 0.5 1 2 --std-from $REF --tag _robust"
MAIN_RUNS="mlp a0 jepa jepapi jepaphys"
CTRL_RUNS="mlpac mlpn cdirect a0pi"
declare -A FAM=([gauss]="clean gauss0.25 gauss0.5 gauss1 gauss2" [colored]="colored0.1 colored0.25 colored0.5 colored1"
                [turb]="turb-light turb-moderate turb-severe" [gust]="gust2 gust4 gust6")
FAMS="gauss colored turb gust"
PARTS=" ${*:-cl ol ctrl} "
LOG=runs/robust_jobs.txt
want() { [[ "$PARTS" == *" $1 "* ]]; }

# closed_loop.py options of a condition
cond_args() {
    case $1 in
        clean) echo "" ;;
        gauss*) echo "--noise ${1#gauss} --noise-kind gauss" ;;
        colored*) echo "--noise ${1#colored} --noise-kind colored --noise-rho 0.95" ;;
        turb-*) echo "--turbulence ${1#turb-}" ;;
        gust*) echo "--gust ${1#gust}" ;;
        *) echo "unknown condition $1" >&2; exit 1 ;;
    esac
}

missing=0
for f in runs/closed_loop/mppi_best.json $REF/config.json; do
    [ -f $f ] || { echo "missing $f: run this from the WingJEPA directory on Savio" >&2; missing=1; }
done
for s in 0 1 2; do
    for r in $MAIN_RUNS; do [ -f runs/${r}_advh_s$s/model.pt ] || echo "note: runs/${r}_advh_s$s/model.pt missing, skipped" >&2; done
done
if [ $missing = 1 ]; then
    [ "$DRY" = 1 ] && echo "(DRY=1: printing the commands anyway)" >&2 || exit 1
fi
if want ctrl && [ "$DRY" != 1 ]; then
    for s in 0 1 2; do
        [ -f runs/a0_advh_s$s/model.pt ] || { echo "missing runs/a0_advh_s$s/model.pt (trunk of a0pi_advh_s$s)" >&2; exit 1; }
    done
fi
if [ "$DRY" != 1 ]; then
    mkdir -p runs/slurm runs/closed_loop
    echo "== $(date) robustness, parts:$PARTS commit $(git rev-parse --short HEAD 2>/dev/null)" >> $LOG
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

# run NAME TRAIN_A OPTIONS...: train + default evaluation (as launch_hdot_fix.sh), physics heads with a retry job,
# then the open-loop robustness test on the CPU. Sets LAST = the job that ends the training.
run() {
    local n=$1
    shift
    local tr="python scripts/train_a.py --data-dir $DA --set train --out runs/$n $*"
    local evc="python scripts/eval_skyjepa.py --data-dir $DA --models runs/$n"
    local j
    j=$(sub $GW -J $n -o runs/slurm/rb-$n-%j.out --wrap "$GPUENV && $tr && $evc") || return
    LAST=$j
    if [[ "$*" == *"--mode c_"* || "$*" == *"--prior"* ]]; then
        LAST=$(sub $GW -J $n-retry --dependency=afterany:$j -o runs/slurm/rb-$n-retry-%j.out \
            --wrap "$GPUENV && if [ -f runs/$n/resume.pt ]; then $tr && $evc; else echo already finished; fi") || return
    fi
    log "$n $j $LAST"
    j=$(sub $C --dependency=afterany:$LAST -J ol-$n -o runs/slurm/rb-ol-$n-%j.out \
        --wrap "$CPUENV && [ -f runs/$n/model.pt ] && python scripts/eval_skyjepa.py --data-dir $DA --models runs/$n $OL") || return
    log "ol-$n $j"
}

# cl SEED PART DEPENDENCY RUNS...: closed loop of the runs of one seed that have a model.pt when the job starts, one
# job per condition family, one JSON per condition; a JSON already written is kept (a resubmitted job only adds the
# missing conditions). PART main: robust_<cond>_s<seed>.json (+ TECS for seed 0); ctrl: robust_<cond>_s<seed>_ctrl.json
cl() {
    local s=$1 part=$2 dep=$3
    shift 3
    local sfx="" tecs="" fam c out body j
    [ $part = ctrl ] && sfx=_ctrl
    [ $part = main ] && [ $s = 0 ] && tecs=tecs
    for fam in $FAMS; do
        body="M=''; for r in $*; do [ -f runs/\${r}_advh_s$s/model.pt ] && M=\"\$M runs/\${r}_advh_s$s\"; done;"
        [ -z "$tecs" ] && body="$body [ -n \"\$M\" ] || { echo 'no trained model'; exit 1; };"
        for c in ${FAM[$fam]}; do
            out=runs/closed_loop/robust_${c}_s$s$sfx.json
            body="$body if [ -f $out ]; then echo 'exists: $out'; else $CL --controllers $tecs \$M --out $out $(cond_args $c) || echo 'FAILED $c'; fi;"
        done
        j=$(sub $GW --time=05:00:00 $dep -J rb-$fam-s$s$sfx -o runs/slurm/rb-cl-$fam-s$s$sfx-%j.out \
            --wrap "$GPUENV && $body") || return
        log "rb-$fam-s$s$sfx $j"
    done
}

if want cl; then
    for s in 0 1 2; do cl $s main "" $MAIN_RUNS; done
fi

if want ol; then                          # existing runs: one CPU job each
    for s in 0 1 2; do
        for r in $MAIN_RUNS; do
            n=${r}_advh_s$s
            j=$(sub $C -J ol-$n -o runs/slurm/rb-ol-$n-%j.out \
                --wrap "$CPUENV && [ -f runs/$n/model.pt ] && python scripts/eval_skyjepa.py --data-dir $DA --models runs/$n $OL") || continue
            log "ol-$n $j"
        done
    done
fi

if want ctrl; then
    for s in 0 1 2; do
        O="--seed $s $S"
        DEP=""
        run mlpac_advh_s$s --mode mlp_direct $O --mlp-hidden 50,50 --aircraft-input 1; DEP="$DEP:$LAST"
        run mlpn_advh_s$s --mode mlp_direct $O --mlp-hidden 50,50 --input-noise 0.5; DEP="$DEP:$LAST"
        run cdirect_advh_s$s --mode c_direct $O --prior $PR; DEP="$DEP:$LAST"
        run a0pi_advh_s$s --mode c_jepa $O --prior $PR --trunk runs/a0_advh_s$s; DEP="$DEP:$LAST"
        cl $s ctrl "--dependency=afterany:${DEP#:}" $CTRL_RUNS
    done
fi

if [ "$DRY" = 1 ]; then
    echo "DRY=1: nothing submitted" >&2
else
    echo "submitted: see $LOG; queue: $(squeue -u $USER -h | wc -l) jobs"
fi
