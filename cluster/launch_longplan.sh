#!/bin/bash
# Long-horizon planning in storms: does a JEPA trained on long rollouts, read by the physics head, become useful when
# MPPI plans far ahead? The first test (launch_mppi_horizon.sh) kept models trained on 1 s and MPPI settings tuned
# for 1 s. Here the models are trained on 5 s (unroll 20 -> 100 steps, curriculum over the first half of the
# training) and the MPPI settings are tuned again at EACH planning horizon, the 1 s reference included, with the
# same grid. Run from the repository root on the login node:
#   DRY=1 bash cluster/launch_longplan.sh             # print the sbatch commands, submit nothing
#   SEEDS=0 bash cluster/launch_longplan.sh           # pilot: one seed
#   SEEDS="1 2" bash cluster/launch_longplan.sh       # the other seeds, once the pilot is done (default: 0 1 2)
# Submit a seed once: its jobs must have left the queue before running the same line again (finished work is skipped).
#
# Models (lt = storm data, trained on 5 s; r = radar). Same size, batch and number of steps as launch_storm.sh:
#   ltmlp / ltmlpr        MLP
#   ltjepa / ltjepar      JEPA + MLP decoder
#   ltjepapi / ltjepapir  physics head on the frozen JEPA trunk
#   ltjepasu              control without the latent: residual head that reads the state and the commands only
# Open loop: eval_skyjepa_test_long.json (5 s) and _h20.json (20 s); command_response_h5.json (blind models, calm
# air, response after 1, 3 and 5 s), also for the models trained on 1 s.
# MPPI tuning: 12 settings per horizon (temperature, noise size, noise smoothness) on ltmlp_s0 and ltjepapi_s0, flight
# seed 0 -> runs/closed_loop/mppi_storm_h<steps>.json, then frozen for every model.
# Flights (flight seed 1, 100 + 100 aircraft, 60 s, 1024 samples), planning 1, 5 and 10 s ahead, two tasks:
#   steps  new altitude, speed and bank targets every 10 s, as in all the earlier flights
#   hold   constant altitude, wings level: only the cells disturb the flight
#   -> runs/closed_loop/longplan_<task>_h<steps>_s<seed>.json, with the models trained on 1 s (st*) at 1 and 5 s.
# Cost per seed, estimated from the 1 s runs: about 40 GPU-h of training (physics heads about 15 h each, cut into
# jobs of 8 h that resume) and 12 GPU-h of flights; tuning about 4 GPU-h, once.
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd -P)
if [ "$(pwd -P)" != "$ROOT" ] || [ ! -f scripts/closed_loop.py ] || [ ! -f scripts/train_a.py ]; then
    echo "run this from the repository root: cd $ROOT && bash cluster/launch_longplan.sh" >&2
    exit 1
fi
DRY=${DRY:-0}
SEEDS=${SEEDS:-0 1 2}
BASE=/global/scratch/users/${USER:-user}
DA=$BASE/WingJEPA/data/data_storm
DC=$BASE/WingJEPA/data/data_advanced
PR=configs/priors/advanced_plane_nul.json
S="--H 11 --channels 8,8,16 --dilations 1,2,4 --z-dim 24 --aircraft-input 0 --action-encoder 1 --T 20 --T-max 100 --batch 2048 --warmup 4000 --steps1 24000 --sigreg-steps 20 --device cuda"
GW="-A ic_piml --partition=savio3_gpu --qos=a40_gpu3_ica --gres=gpu:A40:1 -c 8 --time=08:00:00 --exclude=n0214.savio3,n0215.savio3,n0262.savio3,n0263.savio3,n0264.savio3"
C="-A ic_piml -p savio4_htc -c 8 --mem=64G -t 04:00:00 --exclude=n0036.savio4,n0064.savio4,n0150.savio4,n0232.savio4"
GPUENV="source cluster/compiler.sh; set +euo pipefail; source $BASE/venvs/wingjepa-gpu/bin/activate"
CPUENV="source cluster/compiler.sh; set +euo pipefail; source $BASE/venvs/wingjepa/bin/activate"
CL="python scripts/closed_loop.py --config configs/data_storm.yaml --storm-prob 1 --noise-std-from runs/mlp_adv_s0"
CR="python scripts/command_response.py --data-dir $DC --horizon-s 5 --times 0.5 1 3 5 --tag _h5"
LOG=runs/longplan_jobs.txt

missing=0
for f in runs/mlp_adv_s0/config.json $PR; do
    [ -f $f ] || { echo "missing $f: run this from the WingJEPA directory on Savio" >&2; missing=1; }
done
for s in $SEEDS; do
    for r in stmlp stmlpr stjepa stjepapi stjepapir; do
        [ -f runs/${r}_s$s/model.pt ] || { echo "missing runs/${r}_s$s/model.pt (launch_storm.sh)" >&2; missing=1; }
    done
done
n_tr=$(ls $DA/train_shard*.npz 2>/dev/null | wc -l)
n_te=$(ls $DA/test_long_shard*.npz 2>/dev/null | wc -l)
[ "$n_tr" = 20 ] && [ "$n_te" = 4 ] || { echo "data_storm incomplete: $n_tr/20 train and $n_te/4 test_long shards" >&2; missing=1; }
[ "$(ls $DC/test_long_shard*.npz 2>/dev/null | wc -l)" -ge 2 ] || { echo "missing $DC/test_long shards" >&2; missing=1; }
grep -q '"--chunk"' scripts/closed_loop.py && grep -q '"--times"' scripts/command_response.py \
    || { echo "the scripts are old: pull the new code" >&2; missing=1; }
if [[ " $SEEDS " != *" 0 "* ]]; then       # the tuning flies the models of seed 0
    for h in 20 100 200; do
        [ -f runs/closed_loop/mppi_storm_h$h.json ] || { echo "missing mppi_storm_h$h.json: run SEEDS=0 first" >&2; missing=1; }
    done
fi
if [ $missing = 1 ]; then
    [ "$DRY" = 1 ] && echo "(DRY=1: printing the commands anyway)" >&2 || exit 1
fi
if [ "$DRY" != 1 ]; then
    mkdir -p runs/slurm runs/closed_loop/tune_storm
    echo "== $(date) long-horizon planning, seeds $SEEDS, commit $(git rev-parse --short HEAD 2>/dev/null)" >> $LOG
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
done_() { [ -f runs/$1/model.pt ] && [ ! -f runs/$1/resume.pt ]; }            # trained to the end
# models LIST: shell snippet that sets M to the runs of LIST trained to the end
models() { echo "M=''; for r in $*; do [ -f runs/\$r/model.pt ] && [ ! -f runs/\$r/resume.pt ] && M=\"\$M runs/\$r\"; done; [ -n \"\$M\" ] || { echo 'no trained model'; exit 1; };"; }

# run NAME LINKS DEPENDENCIES TRAIN_A OPTIONS...: training, then the open-loop evaluations, as LINKS jobs in a row
# (each one resumes the previous from resume.pt, or ends at once when nothing is left). Sets LAST = the last job.
run() {
    local n=$1 links=$2 dep=$3 j k
    shift 3
    LAST=""
    if [ "$DRY" != 1 ] && done_ $n && [ -f runs/$n/eval_skyjepa_test_long_h20.json ] \
        && { [[ $n == *r_s* ]] || [ -f runs/$n/command_response_h5.json ]; }; then echo "exists: runs/$n" >&2; return 0; fi
    local R=runs/$n trunk="" x prev=""
    for x in "$@"; do [ "$prev" = --trunk ] && trunk=$x; prev=$x; done
    local w="$GPUENV"
    [ -n "$trunk" ] && w="$w && { [ -f $trunk/model.pt ] && [ ! -f $trunk/resume.pt ] || { echo 'trunk not trained: $trunk'; exit 1; }; }"
    w="$w && { { [ -f $R/model.pt ] && [ ! -f $R/resume.pt ]; } || python scripts/train_a.py --data-dir $DA --set train --out $R $*; }"
    w="$w && { [ -f $R/eval_skyjepa_test_long.json ] || python scripts/eval_skyjepa.py --data-dir $DA --models $R; }"
    w="$w && { [ -f $R/eval_skyjepa_test_long_h20.json ] || python scripts/eval_skyjepa.py --data-dir $DA --models $R --horizon-s 20 --tag _h20; }"
    # the calm set has no radar channels: command response of the blind models only
    [[ $n == *r_s* ]] || w="$w && { [ -f $R/command_response_h5.json ] || $CR --models $R; }"
    for k in $(seq $links); do
        j=$(sub $GW $(deps $dep) -J lp-$n-$k -o runs/slurm/lp-$n-$k-%j.out --wrap "$w") || return
        log "$n (part $k/$links) $j"
        dep=$j
    done
    LAST=$j
}

TUNE=""
for s in $SEEDS; do
    O="--seed $s $S"
    run ltmlp_s$s 1 "" --mode mlp_direct $O --mlp-hidden 50,50; D1=$LAST
    run ltmlpr_s$s 1 "" --mode mlp_direct $O --mlp-hidden 50,50 --env radar; D2=$LAST
    run ltjepa_s$s 1 "" --mode jepa $O; J1=$LAST
    run ltjepar_s$s 1 "" --mode jepa $O --env radar; J2=$LAST
    run ltjepasu_s$s 1 "$J1" --mode c_jepa $O --head-kind residual --head-inputs su --trunk runs/ltjepa_s$s; P0=$LAST
    run ltjepapi_s$s 3 "$J1" --mode c_jepa $O --prior $PR --trunk runs/ltjepa_s$s; P1=$LAST
    run ltjepapir_s$s 3 "$J2" --mode c_jepa $O --prior $PR --trunk runs/ltjepar_s$s; P2=$LAST

    if [ $s = 0 ]; then                   # MPPI settings, one job per planning horizon
        for h in 20 100 200; do
            best=runs/closed_loop/mppi_storm_h$h.json
            [ "$DRY" != 1 ] && [ -f $best ] && { echo "exists: $best" >&2; continue; }
            cmds=""
            for lam in 0.03 0.1 0.3; do
                for sm in 0.8 0.95; do
                    for sc in 0.5 1; do
                        case $sc in 0.5) sig="0.02 0.02 0.015 0.04" ;; 1) sig="0.04 0.04 0.03 0.08" ;; esac
                        o=runs/closed_loop/tune_storm/h${h}_lam${lam}_sm${sm}_sig$sc.json
                        cmds="$cmds { [ -f $o ] || $CL --controllers runs/ltmlp_s0 runs/ltjepapi_s0 --n-train 20 --n-test 20 --duration 40 --seed 0 --samples 1024 --horizon $h --lam $lam --sigma $sig --smooth $sm --w-du 0.05 --out $o; } &&"
                    done
                done
            done
            j=$(sub $GW $(deps $D1 $P1) -J lp-tune-h$h -o runs/slurm/lp-tune-h$h-%j.out \
                --wrap "$GPUENV && $cmds python scripts/pick_mppi.py runs/closed_loop/tune_storm/h${h}_*.json --out $best") \
                && { log "tune h$h $j"; TUNE="$TUNE $j"; }
        done
    fi

    for ref in steps hold; do
        for h in 20 100 200; do
            out=runs/closed_loop/longplan_${ref}_h${h}_s$s.json
            [ "$DRY" != 1 ] && [ -f $out ] && { echo "exists: $out" >&2; continue; }
            L="ltmlp_s$s ltmlpr_s$s ltjepa_s$s ltjepasu_s$s ltjepapi_s$s ltjepapir_s$s"
            [ $h = 200 ] || L="$L stmlp_s$s stmlpr_s$s stjepapi_s$s stjepapir_s$s"
            T=""; [ $h = 20 ] && T="tecs"
            K=""; [ $h = 200 ] && K="--chunk 50"     # 200 aircraft x 1024 samples x 200 steps do not fit in 48 GB
            j=$(sub $GW $(deps $D1 $D2 $J1 $P0 $P1 $P2 $TUNE) -J lp-$ref-h$h-s$s -o runs/slurm/lp-$ref-h$h-s$s-%j.out \
                --wrap "$GPUENV && $(models $L) [ -f runs/closed_loop/mppi_storm_h$h.json ] || { echo 'MPPI not tuned at h$h'; exit 1; }; $CL --n-train 100 --n-test 100 --duration 60 --seed 1 --samples 1024 --horizon $h $K --refs $ref --params-from runs/closed_loop/mppi_storm_h$h.json --controllers $T \$M --out $out") \
                && log "flights $ref h$h s$s $j"
        done
    done

    # command response after 1, 3 and 5 s of the models trained on 1 s, for comparison
    o=runs/stjepapi_s$s/command_response_h5.json
    if [ "$DRY" = 1 ] || [ ! -f $o ]; then
        j=$(sub $C -J lp-cr1s-s$s -o runs/slurm/lp-cr1s-s$s-%j.out \
            --wrap "$CPUENV && $CR --models runs/stmlp_s$s runs/stjepa_s$s runs/stjepapi_s$s") && log "response 1 s models s$s $j"
    fi
done

if [ "$DRY" = 1 ]; then
    echo "DRY=1: nothing submitted" >&2
else
    echo "submitted: see $LOG; queue: $(squeue -u $USER -h | wc -l) jobs"
fi
