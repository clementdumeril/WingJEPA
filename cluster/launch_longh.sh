#!/bin/bash
# Long-horizon open loop, SkyJEPA's own claim (arXiv 2606.23444, Sec. VI-A): models trained on T = 20 steps (1 s),
# judged far past it. Evaluation only, no training: every model already trained is rolled out 20 s (400 steps, 20x
# the training unroll) on the 60 s test flights, with the compounding ratio, the error growth, the persistence
# baseline (last state held) and the mean predictor (state_rmse_norm_mean_predictor), in calm air (data_advanced)
# and in the storm cells (data_storm). Run ONCE, from the repository root on the login node:
#   DRY=1 bash cluster/launch_longh.sh      # print the sbatch commands, submit nothing
#   bash cluster/launch_longh.sh
# Writes runs/<run>/eval_skyjepa_test_long_h20.json (the 5 s evaluation files are untouched) and
# runs/hold_advh_h20, runs/hold_storm_h20. One CPU job per data set and seed (several models per job), plus the
# two persistence baselines: 8 jobs, about 1 h each.
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd -P)
if [ "$(pwd -P)" != "$ROOT" ] || [ ! -f scripts/eval_skyjepa.py ]; then
    echo "run this from the repository root: cd $ROOT && bash cluster/launch_longh.sh" >&2
    exit 1
fi
DRY=${DRY:-0}
DATA=/global/scratch/users/$USER/WingJEPA/data
C="-A ic_piml -p savio4_htc -c 8 --mem=64G -t 03:00:00 --exclude=n0036.savio4,n0064.savio4,n0150.savio4,n0232.savio4"
CPUENV="source cluster/compiler.sh; set +euo pipefail; source /global/scratch/users/$USER/venvs/wingjepa/bin/activate"
EV="python scripts/eval_skyjepa.py --set test_long --horizon-s 20 --tag _h20"
LOG=runs/longh_jobs.txt
# calm air: persistence, MLP, Predictive T = 10 and 20, JEPA + MLP decoder, physics heads, state + commands head
CALM="mlp_advh a0T10_advh a0_advh jepa_advh jepapi_advh jepaphys_advh jepreszs_advh"
STORM="stmlp stmlpr sta0 sta0r stjepa stjepar stjepapi stjepapir"

missing=0
grep -q "state_rmse_norm_mean_predictor" scripts/eval_skyjepa.py || { echo "scripts/eval_skyjepa.py is old: pull the new code" >&2; missing=1; }
for d in data_advanced data_storm; do
    [ "$(ls $DATA/$d/test_long_shard*.npz 2>/dev/null | wc -l)" -ge 2 ] || { echo "missing $DATA/$d/test_long shards" >&2; missing=1; }
done
for r in mlp_advh_s0 stmlp_s0; do
    [ -f runs/$r/model.pt ] || { echo "missing runs/$r/model.pt: run this from the WingJEPA directory on Savio" >&2; missing=1; }
done
if [ $missing = 1 ]; then
    [ "$DRY" = 1 ] && echo "(DRY=1: printing the commands anyway)" >&2 || exit 1
fi
if [ "$DRY" != 1 ]; then
    mkdir -p runs/slurm
    echo "== $(date) long horizon 20 s, commit $(git rev-parse --short HEAD 2>/dev/null)" >> $LOG
fi

log() { [ "$DRY" = 1 ] || echo "$*" >> $LOG; }
sub() {                                   # sbatch; DRY=1: print the command
    if [ "$DRY" = 1 ]; then
        { printf 'sbatch --parsable'; printf ' %q' "$@"; echo; echo; } >&2
        return 0
    fi
    local id
    id=$(sbatch --parsable "$@") || { echo "SUBMISSION FAILED: $*" | tee -a $LOG >&2; return 1; }
    echo "$id"
}
# job NAME DATASET RUN...: one evaluation job over the runs of the list that have a model.pt
job() {
    local name=$1 d=$2 r M=""
    shift 2
    for r in "$@"; do
        if [ "$DRY" = 1 ] || [ -f runs/$r/model.pt ]; then M="$M runs/$r"; else echo "skipped (not trained): $r" >&2; fi
    done
    [ -n "$M" ] || return 0
    local j
    j=$(sub $C -J lh-$name -o runs/slurm/lh-$name-%j.out --wrap "$CPUENV && $EV --data-dir $DATA/$d --models$M") \
        && log "lh-$name $j"
}

for s in 0 1 2; do
    job calm-s$s data_advanced $(for r in $CALM; do echo ${r}_s$s; done)
    job storm-s$s data_storm $(for r in $STORM; do echo ${r}_s$s; done)
done
# persistence baselines (units and window length of the seed-0 MLP of each data set)
j=$(sub $C -J lh-hold -o runs/slurm/lh-hold-%j.out --wrap "$CPUENV && \
$EV --data-dir $DATA/data_advanced --models runs/mlp_advh_s0 --hold-out runs/hold_advh_h20 && \
$EV --data-dir $DATA/data_storm --models runs/stmlp_s0 --hold-out runs/hold_storm_h20") && log "lh-hold $j"

if [ "$DRY" = 1 ]; then
    echo "DRY=1: nothing submitted" >&2
else
    echo "submitted: see $LOG; queue: $(squeue -u $USER -h | wc -l) jobs"
fi
