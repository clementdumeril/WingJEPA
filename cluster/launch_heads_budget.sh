#!/bin/bash
# Two questions left after launch_paper_final.sh, settings S of launch_hdot_fix.sh, seeds 0-2. Run ONCE, from the
# repository root on the login node; it only submits jobs (ids in runs/heads_jobs.txt):
#   DRY=1 bash cluster/launch_heads_budget.sh      # print the sbatch commands, submit nothing
#   bash cluster/launch_heads_budget.sh
# A. State-error budget. The MLP and the Predictive model fit the state error with all their weights for 44,000
#    steps; the JEPA readouts (MLP decoder, physics head) fit it for 20,000 steps only, on a frozen trunk. Here the
#    MLP and the Predictive models (T = 20 and SkyJEPA's T = 10) get 20,000 steps in all (--steps1 10000 --steps2
#    10000: same schedule, shorter): mlps20k, a0s20k, a0T10s20k.
# B. What makes the physics head fly: reading the commands, reading the state, or the equations? The residual head
#    (jeparesid: z, carried state, commands; no equations) already matches the physics head. Its inputs are taken
#    out one at a time, on the same frozen trunks (jepa_advh), 20,000 steps:
#      jepamlpu   MLP decoder of the JEPA that also reads the commands: state_{k+1} = MLP(z_{k+1}, u_k)
#      jepreszs   residual head without the commands (they reach it through the latent only)
#      jepreszu   residual head that does not read the carried state (still integrated from the measured one)
#      jepressu   residual head without the latent: a one-step state model, the JEPA unused
# Each new run: default eval, open-loop robustness, command response (clean, Gaussian 0.5, realistic x1 and x4),
# flights on 100 + 100 aircraft (runs/closed_loop/advh_hb<group>_s<seed>.json) and on the 50 extreme aircraft
# (clean, Gaussian 1 and 2, severe turbulence, realistic x1, x2, x4: robust_<cond>_s<seed>_hb<group>.json).
# Cost: 21 short trainings (5-15 min on A40), 21 CPU robustness jobs, 4 command-response jobs, 18 flight jobs.
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd -P)
if [ "$(pwd -P)" != "$ROOT" ] || [ ! -f scripts/closed_loop.py ] || [ ! -f scripts/train_a.py ]; then
    echo "run this from the repository root: cd $ROOT && bash cluster/launch_heads_budget.sh" >&2
    exit 1
fi
DRY=${DRY:-0}
DA=/global/scratch/users/$USER/WingJEPA/data/data_advanced
REF=runs/mlp_advh_s0
S="--H 11 --channels 8,8,16 --dilations 1,2,4 --z-dim 24 --aircraft-input 0 --action-encoder 1 --T 20 --batch 2048 --warmup 4000 --steps1 24000 --sigreg-steps 20 --device cuda"
GW="-A ic_piml --partition=savio3_gpu --qos=a40_gpu3_ica --gres=gpu:A40:1 -c 8 --time=08:00:00 --exclude=n0214.savio3,n0215.savio3,n0262.savio3,n0263.savio3,n0264.savio3"
C="-A ic_piml -p savio4_htc -c 8 --mem=64G -t 04:00:00 --exclude=n0036.savio4,n0064.savio4,n0150.savio4,n0232.savio4"
GPUENV="source cluster/compiler.sh; set +euo pipefail; source /global/scratch/users/$USER/venvs/wingjepa-gpu/bin/activate"
CPUENV="source cluster/compiler.sh; set +euo pipefail; source /global/scratch/users/$USER/venvs/wingjepa/bin/activate"
CLMAIN="python scripts/closed_loop.py --config configs/data_advanced.yaml --n-train 100 --n-test 100 --duration 60 --seed 1 --samples 512 --horizon 20 --params-from runs/closed_loop/mppi_best.json --noise-std-from runs/mlp_adv_s0"
CLROB="python scripts/closed_loop.py --config configs/data_advanced.yaml --n-train 0 --n-test 50 --duration 60 --seed 1 --samples 512 --horizon 20 --params-from runs/closed_loop/mppi_best.json --noise-std-from $REF"
OL="--set test_long --noise-kinds gauss colored bias --noise-levels 0 0.1 0.25 0.5 1 2 --std-from $REF --realistic-noise 1 --tag _robust"
CR="python scripts/command_response.py --data-dir $DA --config configs/data_advanced.yaml"
LOG=runs/heads_jobs.txt

missing=0
for f in runs/closed_loop/mppi_best.json $REF/config.json runs/mlp_adv_s0/config.json; do
    [ -f $f ] || { echo "missing $f: run this from the WingJEPA directory on Savio" >&2; missing=1; }
done
for s in 0 1 2; do
    [ -f runs/jepa_advh_s$s/model.pt ] && [ ! -f runs/jepa_advh_s$s/resume.pt ] \
        || { echo "missing or unfinished runs/jepa_advh_s$s (trunk of the part B heads)" >&2; missing=1; }
done
grep -q "mlpu" scripts/train_a.py || { echo "scripts/train_a.py lacks --head-kind mlpu: upload the new code" >&2; missing=1; }
if [ $missing = 1 ]; then
    [ "$DRY" = 1 ] && echo "(DRY=1: printing the commands anyway)" >&2 || exit 1
fi
if [ "$DRY" != 1 ]; then
    mkdir -p runs/slurm runs/closed_loop
    echo "== $(date) heads and budget, commit $(git rev-parse --short HEAD 2>/dev/null)" >> $LOG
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
deps() {                                  # deps J1 J2 ...: "--dependency=afterany:J1:J2" over the non-empty ids
    local d="" j
    for j in "$@"; do [ -n "$j" ] && d="$d:$j"; done
    [ -n "$d" ] && echo "--dependency=afterany$d"
}
# models LIST: shell snippet that sets M to the run directories of LIST (full names) that have a model.pt
models() { echo "M=''; for r in $*; do [ -f runs/\$r/model.pt ] && M=\"\$M runs/\$r\"; done; [ -n \"\$M\" ] || { echo 'no trained model'; exit 1; };"; }

# run NAME TRAIN_A OPTIONS...: train + default evaluation, then the open-loop robustness tests on the CPU.
# Sets LAST = the training job. Skips a finished run.
run() {
    local n=$1
    shift
    LAST=""
    if [ "$DRY" != 1 ] && [ -f runs/$n/model.pt ] && [ ! -f runs/$n/resume.pt ]; then echo "exists: runs/$n" >&2; return 0; fi
    local tr="python scripts/train_a.py --data-dir $DA --set train --out runs/$n $*"
    local evc="python scripts/eval_skyjepa.py --data-dir $DA --models runs/$n"
    local j
    j=$(sub $GW --time=02:00:00 -J hb-$n -o runs/slurm/hb-$n-%j.out --wrap "$GPUENV && $tr && $evc") || return
    LAST=$j
    log "$n $j"
    j=$(sub $C --dependency=afterany:$LAST -J hb-ol-$n -o runs/slurm/hb-ol-$n-%j.out \
        --wrap "$CPUENV && [ -f runs/$n/model.pt ] && python scripts/eval_skyjepa.py --data-dir $DA --models runs/$n $OL") \
        && log "ol-$n $j"
}

TRAIN=""
ALL=""
declare -A GROUPJOBS
for s in 0 1 2; do
    O="--seed $s $S"
    # ---- A. 20,000 steps of state error for the MLP and the Predictive models
    run mlps20k_advh_s$s --mode mlp_direct $O --mlp-hidden 50,50 --steps1 10000 --steps2 10000; A1=$LAST
    run a0s20k_advh_s$s --mode a0 $O --steps1 10000 --steps2 10000; A2=$LAST
    run a0T10s20k_advh_s$s --mode a0 $O --T 10 --T-max 10 --steps1 10000 --steps2 10000; A3=$LAST
    # ---- B. inputs of the readout, on the frozen trunk of jepa_advh_s<seed>
    run jepamlpu_advh_s$s --mode c_jepa $O --head-kind mlpu --trunk runs/jepa_advh_s$s; B1=$LAST
    run jepressu_advh_s$s --mode c_jepa $O --head-kind residual --head-inputs su --trunk runs/jepa_advh_s$s; B2=$LAST
    run jepreszs_advh_s$s --mode c_jepa $O --head-kind residual --head-inputs zs --trunk runs/jepa_advh_s$s; B3=$LAST
    run jepreszu_advh_s$s --mode c_jepa $O --head-kind residual --head-inputs zu --trunk runs/jepa_advh_s$s; B4=$LAST
    GROUPJOBS[a$s]="$A1 $A2 $A3"
    GROUPJOBS[b$s]="$B1 $B2"
    GROUPJOBS[c$s]="$B3 $B4"
    TRAIN="$TRAIN $A1 $A2 $A3 $B1 $B2 $B3 $B4"
    ALL="$ALL mlps20k_advh_s$s a0s20k_advh_s$s a0T10s20k_advh_s$s jepamlpu_advh_s$s jepressu_advh_s$s jepreszs_advh_s$s jepreszu_advh_s$s"
done

# ---- command response: clean, then with a noisy measured past
for c in clean gauss0.5 real1 real4; do
    case $c in
        clean) ca="" ;;
        gauss*) ca="--noise-kind gauss --noise ${c#gauss} --std-from $REF --tag _$c" ;;
        real*) ca="--noise-kind realistic --noise ${c#real} --tag _$c" ;;
    esac
    j=$(sub $GW --time=04:00:00 $(deps $TRAIN) -J hb-cr-$c -o runs/slurm/hb-cr-$c-%j.out \
        --wrap "$GPUENV && $(models $ALL) $CR --models \$M $ca") && log "hb-cr-$c $j"
done

# ---- flights, per seed and per group of models (a: budget, b: mlpu + no latent, c: no commands + no state)
for s in 0 1 2; do
    for g in a b c; do
        case $g in
            a) L="mlps20k_advh_s$s a0s20k_advh_s$s a0T10s20k_advh_s$s" ;;
            b) L="jepamlpu_advh_s$s jepressu_advh_s$s" ;;
            c) L="jepreszs_advh_s$s jepreszu_advh_s$s" ;;
        esac
        out=runs/closed_loop/advh_hb${g}_s$s.json
        j=$(sub $GW $(deps ${GROUPJOBS[$g$s]}) -J hb-cl-$g-s$s -o runs/slurm/hb-cl-$g-s$s-%j.out \
            --wrap "$GPUENV && $(models $L) if [ -f $out ]; then echo 'exists: $out'; else $CLMAIN --controllers \$M --out $out; fi") \
            && log "hb-cl-$g-s$s $j"
        body="$(models $L)"
        for c in clean gauss1 gauss2 turb-severe real1 real2 real4; do
            case $c in
                clean) ca="" ;;
                gauss*) ca="--noise ${c#gauss} --noise-kind gauss" ;;
                turb-severe) ca="--turbulence severe" ;;
                real*) ca="--noise ${c#real} --noise-kind realistic" ;;
            esac
            o=runs/closed_loop/robust_${c}_s${s}_hb$g.json
            body="$body if [ -f $o ]; then echo 'exists: $o'; else $CLROB --controllers \$M --out $o $ca || echo 'FAILED $c'; fi;"
        done
        j=$(sub $GW $(deps ${GROUPJOBS[$g$s]}) -J hb-rob-$g-s$s -o runs/slurm/hb-rob-$g-s$s-%j.out --wrap "$GPUENV && $body") \
            && log "hb-rob-$g-s$s $j"
    done
done

if [ "$DRY" = 1 ]; then
    echo "DRY=1: nothing submitted" >&2
else
    echo "submitted: see $LOG; queue: $(squeue -u $USER -h | wc -l) jobs"
fi
