#!/bin/bash
# MPPI horizon: does planning further than 1 s help, and does it give the radar or the JEPA latent a use? Flights
# only, no training: the storm models of launch_storm.sh fly the same aircraft, storms and references as in
# runs/closed_loop/storm_{direct,latent}_s<seed>.json (horizon 20 = 1 s, not flown again), with MPPI planning over
# 40, 60 and 100 steps (2, 3 and 5 s). Every other setting is unchanged (512 samples, mppi_best.json, tuned at 1 s).
# Run ONCE, from the repository root on the login node:
#   DRY=1 bash cluster/launch_mppi_horizon.sh      # print the sbatch commands, submit nothing
#   bash cluster/launch_mppi_horizon.sh
# Models: MLP and physics head, blind and with the radar; JEPA + MLP decoder (blind) as a control.
# Writes runs/closed_loop/storm_mppi_h<steps>_s<seed>.json. 9 GPU jobs (one per horizon and seed).
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd -P)
if [ "$(pwd -P)" != "$ROOT" ] || [ ! -f scripts/closed_loop.py ]; then
    echo "run this from the repository root: cd $ROOT && bash cluster/launch_mppi_horizon.sh" >&2
    exit 1
fi
DRY=${DRY:-0}
GW="-A ic_piml --partition=savio3_gpu --qos=a40_gpu3_ica --gres=gpu:A40:1 -c 8 --time=03:00:00 --exclude=n0214.savio3,n0215.savio3,n0262.savio3,n0263.savio3,n0264.savio3"
GPUENV="source cluster/compiler.sh; set +euo pipefail; source /global/scratch/users/$USER/venvs/wingjepa-gpu/bin/activate"
CL="python scripts/closed_loop.py --config configs/data_storm.yaml --storm-prob 1 --n-train 100 --n-test 100 --duration 60 --seed 1 --samples 512 --params-from runs/closed_loop/mppi_best.json --noise-std-from runs/mlp_adv_s0"
LOG=runs/mppi_horizon_jobs.txt
MODELS="stmlp stmlpr stjepapi stjepapir stjepa"

missing=0
for f in runs/closed_loop/mppi_best.json runs/mlp_adv_s0/config.json; do
    [ -f $f ] || { echo "missing $f: run this from the WingJEPA directory on Savio" >&2; missing=1; }
done
for s in 0 1 2; do
    for r in $MODELS; do [ -f runs/${r}_s$s/model.pt ] || { echo "missing runs/${r}_s$s/model.pt" >&2; missing=1; }; done
done
if [ $missing = 1 ]; then
    [ "$DRY" = 1 ] && echo "(DRY=1: printing the commands anyway)" >&2 || exit 1
fi
if [ "$DRY" != 1 ]; then
    mkdir -p runs/slurm runs/closed_loop
    echo "== $(date) MPPI horizon, commit $(git rev-parse --short HEAD 2>/dev/null)" >> $LOG
fi

for s in 0 1 2; do
    M=""
    for r in $MODELS; do M="$M runs/${r}_s$s"; done
    for h in 40 60 100; do
        out=runs/closed_loop/storm_mppi_h${h}_s$s.json
        [ -f $out ] && { echo "exists: $out" >&2; continue; }
        args=($GW -J mh-h$h-s$s -o runs/slurm/mh-h$h-s$s-%j.out
              --wrap "$GPUENV && $CL --horizon $h --controllers$M --out $out")
        if [ "$DRY" = 1 ]; then
            { printf 'sbatch --parsable'; printf ' %q' "${args[@]}"; echo; echo; } >&2
        else
            j=$(sbatch --parsable "${args[@]}") && echo "mh-h$h-s$s $j" >> $LOG \
                || echo "SUBMISSION FAILED: h$h s$s" | tee -a $LOG >&2
        fi
    done
done

if [ "$DRY" = 1 ]; then
    echo "DRY=1: nothing submitted" >&2
else
    echo "submitted: see $LOG; queue: $(squeue -u $USER -h | wc -l) jobs"
fi
