#!/bin/bash
# Last runs for the workshop paper: the gaps found by the audit. All after the vertical-speed fix, settings S of
# launch_hdot_fix.sh, seeds 0-2. Run ONCE, from the repository root on the login node; it only submits jobs
# (ids in runs/final_jobs.txt):
#   DRY=1 bash cluster/launch_paper_final.sh      # print the sbatch commands, submit nothing
#   bash cluster/launch_paper_final.sh
# A. Equal training budget. The MLP and the Predictive model train all their weights for 44,000 steps; the JEPA
#    trunk only for 24,000 (then 20,000 for its readout). jepaL_advh: JEPA trunk trained 44,000 steps (+ 20,000 for
#    its MLP decoder); jepapiL_advh: physics head on that trunk. Default eval, open-loop robustness, command
#    response, flights on 100 + 100 aircraft with TECS (runs/closed_loop/advh_final_s<seed>.json).
# B. Open-loop robustness (Gaussian, colored, bias, realistic sensors) of the runs that never had it: pred (T=1),
#    a0T10, jepaT10 (SkyJEPA's setting), jepaaff (control-affine), jeparesid (residual head, no physics).
# C. Persistence baseline (every future state = the last measured one): default eval and robustness tests,
#    runs/hold_advh (eval_skyjepa.py --hold-out).
# D. Command response with a noisy measured past (command_response.py --noise-kind): Gaussian 0.5 std, realistic
#    sensors x1 and x4, every main run, files command_response_<tag>.json.
# E. Flights on the 50 extreme aircraft of launch_robustness.sh:
#    E1 clean, Gaussian 0.5 / 1 / 2 std, severe turbulence for a0T10, jepaaff, jeparesid, jepaL, jepapiL:
#       runs/closed_loop/robust_<cond>_s<seed>_fin.json
#    E2 realistic sensors x1, x2, x4 (closed_loop.py --noise-kind realistic), TECS and every main run, the
#       input-noise and noisy-log runs: robust_real<m>_s<seed>_fin.json, physics heads in robust_real<m>_s<seed>_finpi.json
# Cost: 3 JEPA trunks (~30 min) + 3 physics heads (~4 h) on A40, ~25 flight jobs (1-5 h), ~22 CPU jobs.
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd -P)
if [ "$(pwd -P)" != "$ROOT" ] || [ ! -f scripts/closed_loop.py ] || [ ! -f scripts/train_a.py ]; then
    echo "run this from the repository root: cd $ROOT && bash cluster/launch_paper_final.sh" >&2
    exit 1
fi
DRY=${DRY:-0}
DA=/global/scratch/users/$USER/WingJEPA/data/data_advanced
PR=configs/priors/advanced_plane_nul.json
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
LOG=runs/final_jobs.txt

missing=0
for f in runs/closed_loop/mppi_best.json $REF/config.json runs/mlp_adv_s0/config.json $PR; do
    [ -f $f ] || { echo "missing $f: run this from the WingJEPA directory on Savio" >&2; missing=1; }
done
for s in 0 1 2; do
    for r in mlp a0 jepa jepapi jepaphys a0T10 jepaaff jeparesid pred jepaT10 mlpn a0n jepan; do
        [ -f runs/${r}_advh_s$s/model.pt ] || echo "note: runs/${r}_advh_s$s/model.pt missing, skipped where used" >&2
    done
done
if [ $missing = 1 ]; then
    [ "$DRY" = 1 ] && echo "(DRY=1: printing the commands anyway)" >&2 || exit 1
fi
if [ "$DRY" != 1 ]; then
    mkdir -p runs/slurm runs/closed_loop
    echo "== $(date) paper final, commit $(git rev-parse --short HEAD 2>/dev/null)" >> $LOG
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

# run NAME DEPENDENCY TRAIN_A OPTIONS...: train + default evaluation (physics head with a retry job), then the
# open-loop robustness tests on the CPU. Sets LAST = the job that ends the training. Skips a finished run.
run() {
    local n=$1 dep=$2
    shift 2
    LAST=""
    if [ "$DRY" != 1 ] && [ -f runs/$n/model.pt ] && [ ! -f runs/$n/resume.pt ]; then echo "exists: runs/$n" >&2; return 0; fi
    local tr="python scripts/train_a.py --data-dir $DA --set train --out runs/$n $*"
    local evc="python scripts/eval_skyjepa.py --data-dir $DA --models runs/$n"
    local j
    j=$(sub $GW $dep -J fin-$n -o runs/slurm/fin-$n-%j.out --wrap "$GPUENV && $tr && $evc") || return
    LAST=$j
    if [[ "$*" == *"--mode c_"* ]]; then
        LAST=$(sub $GW -J fin-$n-retry --dependency=afterany:$j -o runs/slurm/fin-$n-retry-%j.out \
            --wrap "$GPUENV && if [ -f runs/$n/resume.pt ]; then $tr && $evc; else echo already finished; fi") || return
    fi
    log "$n $j $LAST"
    j=$(sub $C --dependency=afterany:$LAST -J fin-ol-$n -o runs/slurm/fin-ol-$n-%j.out \
        --wrap "$CPUENV && [ -f runs/$n/model.pt ] && python scripts/eval_skyjepa.py --data-dir $DA --models runs/$n $OL") \
        && log "ol-$n $j"
}

# ---- A. equal training budget
TRAIN=""
declare -A SEEDJOBS
for s in 0 1 2; do
    O="--seed $s $S"
    run jepaL_advh_s$s "" --mode jepa $O --steps1 44000; J=$LAST
    dep=""; [ -n "$J" ] && dep="--dependency=afterok:$J"
    run jepapiL_advh_s$s "$dep" --mode c_jepa $O --prior $PR --trunk runs/jepaL_advh_s$s; P=$LAST
    SEEDJOBS[$s]="$J $P"
    TRAIN="$TRAIN $J $P"
    out=runs/closed_loop/advh_final_s$s.json
    j=$(sub $GW --time=05:00:00 $(deps $J $P) -J fin-cl-s$s -o runs/slurm/fin-cl-s$s-%j.out \
        --wrap "$GPUENV && $(models jepaL_advh_s$s jepapiL_advh_s$s) if [ -f $out ]; then echo 'exists: $out'; else $CLMAIN --controllers tecs \$M --out $out; fi") \
        && log "fin-cl-s$s $j"
done
j=$(sub $GW --time=03:00:00 $(deps $TRAIN) -J fin-cr -o runs/slurm/fin-cr-%j.out \
    --wrap "$GPUENV && $(models jepaL_advh_s0 jepaL_advh_s1 jepaL_advh_s2 jepapiL_advh_s0 jepapiL_advh_s1 jepapiL_advh_s2) $CR --models \$M") \
    && log "fin-cr $j"

# ---- B. open-loop robustness of the runs that never had it
for r in pred a0T10 jepaT10 jepaaff jeparesid; do
    for s in 0 1 2; do
        n=${r}_advh_s$s
        [ "$DRY" = 1 ] || [ -f runs/$n/model.pt ] || continue
        j=$(sub $C -J fin-ol-$n -o runs/slurm/fin-ol-$n-%j.out \
            --wrap "$CPUENV && python scripts/eval_skyjepa.py --data-dir $DA --models runs/$n $OL") && log "ol-$n $j"
    done
done

# ---- C. persistence baseline
j=$(sub $C -J fin-hold -o runs/slurm/fin-hold-%j.out \
    --wrap "$CPUENV && python scripts/eval_skyjepa.py --data-dir $DA --models $REF --hold-out runs/hold_advh && python scripts/eval_skyjepa.py --data-dir $DA --models $REF --hold-out runs/hold_advh $OL") \
    && log "fin-hold $j"

# ---- D. command response with a noisy past
ALLCR=""
for s in 0 1 2; do
    for r in mlp a0 a0T10 jepa jepapi jepaphys jepaaff jeparesid mlpn a0n jepan jepaL jepapiL; do ALLCR="$ALLCR ${r}_advh_s$s"; done
    for r in mlp a0 jepa jepapi; do ALLCR="$ALLCR ${r}_advnt_s$s"; done
done
for c in gauss0.5 real1 real4; do
    case $c in
        gauss*) ca="--noise-kind gauss --noise ${c#gauss} --std-from $REF" ;;
        real*) ca="--noise-kind realistic --noise ${c#real}" ;;
    esac
    j=$(sub $GW --time=06:00:00 $(deps $TRAIN) -J fin-cr-$c -o runs/slurm/fin-cr-$c-%j.out \
        --wrap "$GPUENV && $(models $ALLCR) $CR --models \$M $ca --tag _$c") && log "fin-cr-$c $j"
done

# ---- E. flights on 50 extreme aircraft
for s in 0 1 2; do
    # E1: missing models in the conditions of launch_robustness.sh
    NEWROB="a0T10_advh_s$s jepaaff_advh_s$s jeparesid_advh_s$s jepaL_advh_s$s jepapiL_advh_s$s"
    body="$(models $NEWROB)"
    for c in clean gauss0.5 gauss1 gauss2 turb-severe; do
        case $c in
            clean) ca="" ;;
            gauss*) ca="--noise ${c#gauss} --noise-kind gauss" ;;
            turb-severe) ca="--turbulence severe" ;;
        esac
        o=runs/closed_loop/robust_${c}_s${s}_fin.json
        body="$body if [ -f $o ]; then echo 'exists: $o'; else $CLROB --controllers \$M --out $o $ca || echo 'FAILED $c'; fi;"
    done
    j=$(sub $GW $(deps ${SEEDJOBS[$s]}) -J fin-rob-s$s -o runs/slurm/fin-rob-s$s-%j.out --wrap "$GPUENV && $body") \
        && log "fin-rob-s$s $j"

    # E2: realistic sensors in flight, fast models and physics heads in separate jobs
    FAST="mlp_advh_s$s a0_advh_s$s a0T10_advh_s$s jepa_advh_s$s jepaaff_advh_s$s jeparesid_advh_s$s mlpn_advh_s$s a0n_advh_s$s jepan_advh_s$s jepaL_advh_s$s mlp_advnt_s$s a0_advnt_s$s jepa_advnt_s$s"
    PHYS="jepapi_advh_s$s jepaphys_advh_s$s jepapiL_advh_s$s jepapi_advnt_s$s"
    for m in 1 2 4; do
        for grp in fin finpi; do
            if [ $grp = fin ]; then L="$FAST"; TC="tecs"; else L="$PHYS"; TC=""; fi
            o=runs/closed_loop/robust_real${m}_s${s}_$grp.json
            j=$(sub $GW $(deps ${SEEDJOBS[$s]}) -J fin-real$m-$grp-s$s -o runs/slurm/fin-real$m-$grp-s$s-%j.out \
                --wrap "$GPUENV && $(models $L) if [ -f $o ]; then echo 'exists: $o'; else $CLROB --controllers $TC \$M --out $o --noise $m --noise-kind realistic; fi") \
                && log "fin-real$m-$grp-s$s $j"
        done
    done
done

if [ "$DRY" = 1 ]; then
    echo "DRY=1: nothing submitted" >&2
else
    echo "submitted: see $LOG; queue: $(squeue -u $USER -h | wc -l) jobs"
fi
