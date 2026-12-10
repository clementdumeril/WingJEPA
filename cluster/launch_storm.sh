#!/bin/bash
# Storm cells and onboard radar (configs/data_storm.yaml, wingjepa/sim/storm.py): does a model that sees the radar
# predict and fly better through the cells, and does the JEPA latent help there? Settings S of launch_hdot_fix.sh,
# seeds 0-2, every model blind (no radar) and with the radar (--env radar). Run ONCE, from the repository root on the
# login node, after the data generation (data/data_storm: train_shard000-019, test_long_shard000-003); it only
# submits jobs (ids in runs/storm_jobs.txt):
#   DRY=1 bash cluster/launch_storm.sh      # print the sbatch commands, submit nothing
#   bash cluster/launch_storm.sh
# Runs (st = storm data, r = radar):
#   stmlp / stmlpr        MLP (Nagabandi): the last radar image is an input, held over the rollout
#   sta0 / sta0r          Predictive, T = 20: radar encoder joined to the state encoder, trained on the state error
#   stjepa / stjepar      JEPA + MLP decoder: the JEPA targets encode each target step's own radar image
#   stjepapi / stjepapir  physics head on the frozen JEPA trunk (it reads z, so it sees the radar through it)
# Each run: default evaluation on test_long (error inside the cells and in calm air: "storm" key of
# eval_skyjepa_test_long.json). Flights per seed, every aircraft in a storm (--storm-prob 1), 100 + 100 aircraft,
# TECS as the classical reference: runs/closed_loop/storm_{direct,latent}_s<seed>.json.
# Cost: 24 trainings (MLP and Predictive under 1 h, JEPA about 1 h, physics heads about 4 h on A40), 6 flight jobs.
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd -P)
if [ "$(pwd -P)" != "$ROOT" ] || [ ! -f scripts/closed_loop.py ] || [ ! -f scripts/train_a.py ]; then
    echo "run this from the repository root: cd $ROOT && bash cluster/launch_storm.sh" >&2
    exit 1
fi
DRY=${DRY:-0}
DA=/global/scratch/users/$USER/WingJEPA/data/data_storm
PR=configs/priors/advanced_plane_nul.json
S="--H 11 --channels 8,8,16 --dilations 1,2,4 --z-dim 24 --aircraft-input 0 --action-encoder 1 --T 20 --batch 2048 --warmup 4000 --steps1 24000 --sigreg-steps 20 --device cuda"
GW="-A ic_piml --partition=savio3_gpu --qos=a40_gpu3_ica --gres=gpu:A40:1 -c 8 --time=08:00:00 --exclude=n0214.savio3,n0215.savio3,n0262.savio3,n0263.savio3,n0264.savio3"
GPUENV="source cluster/compiler.sh; set +euo pipefail; source /global/scratch/users/$USER/venvs/wingjepa-gpu/bin/activate"
CL="python scripts/closed_loop.py --config configs/data_storm.yaml --storm-prob 1 --n-train 100 --n-test 100 --duration 60 --seed 1 --samples 512 --horizon 20 --params-from runs/closed_loop/mppi_best.json --noise-std-from runs/mlp_adv_s0"
LOG=runs/storm_jobs.txt

missing=0
for f in runs/closed_loop/mppi_best.json runs/mlp_adv_s0/config.json $PR; do
    [ -f $f ] || { echo "missing $f: run this from the WingJEPA directory on Savio" >&2; missing=1; }
done
n_tr=$(ls $DA/train_shard*.npz 2>/dev/null | wc -l)
n_te=$(ls $DA/test_long_shard*.npz 2>/dev/null | wc -l)
[ "$n_tr" = 20 ] && [ "$n_te" = 4 ] || { echo "data_storm incomplete: $n_tr/20 train and $n_te/4 test_long shards" >&2; missing=1; }
grep -q "env_features" scripts/train_a.py || { echo "scripts/train_a.py lacks --env: pull the new code" >&2; missing=1; }
if [ $missing = 1 ]; then
    [ "$DRY" = 1 ] && echo "(DRY=1: printing the commands anyway)" >&2 || exit 1
fi
if [ "$DRY" != 1 ]; then
    mkdir -p runs/slurm runs/closed_loop
    echo "== $(date) storm cells and radar, commit $(git rev-parse --short HEAD 2>/dev/null)" >> $LOG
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
# models LIST: shell snippet that sets M to the run directories of LIST that have a model.pt
models() { echo "M=''; for r in $*; do [ -f runs/\$r/model.pt ] && M=\"\$M runs/\$r\"; done; [ -n \"\$M\" ] || { echo 'no trained model'; exit 1; };"; }

# run NAME DEPENDENCY TRAIN_A OPTIONS...: train + default evaluation. Sets LAST = the job. Skips a finished run.
run() {
    local n=$1 dep=$2
    shift 2
    LAST=""
    if [ "$DRY" != 1 ] && [ -f runs/$n/model.pt ] && [ ! -f runs/$n/resume.pt ]; then echo "exists: runs/$n" >&2; return 0; fi
    local tr="python scripts/train_a.py --data-dir $DA --set train --out runs/$n $*"
    local evc="python scripts/eval_skyjepa.py --data-dir $DA --models runs/$n"
    local j
    j=$(sub $GW $dep -J st-$n -o runs/slurm/st-$n-%j.out --wrap "$GPUENV && $tr && $evc") || return
    LAST=$j
    log "$n $j"
}

for s in 0 1 2; do
    O="--seed $s $S"
    run stmlp_s$s "" --mode mlp_direct $O --mlp-hidden 50,50; D1=$LAST
    run stmlpr_s$s "" --mode mlp_direct $O --mlp-hidden 50,50 --env radar; D2=$LAST
    run sta0_s$s "" --mode a0 $O; D3=$LAST
    run sta0r_s$s "" --mode a0 $O --env radar; D4=$LAST
    run stjepa_s$s "" --mode jepa $O; J1=$LAST
    run stjepar_s$s "" --mode jepa $O --env radar; J2=$LAST
    run stjepapi_s$s "$([ -n "$J1" ] && echo --dependency=afterok:$J1)" --mode c_jepa $O --prior $PR --trunk runs/stjepa_s$s; P1=$LAST
    run stjepapir_s$s "$([ -n "$J2" ] && echo --dependency=afterok:$J2)" --mode c_jepa $O --prior $PR --trunk runs/stjepar_s$s; P2=$LAST
    for g in direct latent; do
        case $g in
            direct) L="stmlp_s$s stmlpr_s$s sta0_s$s sta0r_s$s"; C="tecs"; dj="$D1 $D2 $D3 $D4" ;;
            latent) L="stjepa_s$s stjepar_s$s stjepapi_s$s stjepapir_s$s"; C=""; dj="$J1 $J2 $P1 $P2" ;;
        esac
        out=runs/closed_loop/storm_${g}_s$s.json
        j=$(sub $GW $(deps $dj) -J st-cl-$g-s$s -o runs/slurm/st-cl-$g-s$s-%j.out \
            --wrap "$GPUENV && $(models $L) if [ -f $out ]; then echo 'exists: $out'; else $CL --controllers $C \$M --out $out; fi") \
            && log "st-cl-$g-s$s $j"
    done
done

if [ "$DRY" = 1 ]; then
    echo "DRY=1: nothing submitted" >&2
else
    echo "submitted: see $LOG; queue: $(squeue -u $USER -h | wc -l) jobs"
fi
