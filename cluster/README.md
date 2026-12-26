# Cluster jobs

Slurm scripts for the data, the trainings and the evaluations. Run everything from the repository root.

```bash
export SBATCH_ACCOUNT=<account> SBATCH_PARTITION=<partition>        # and SBATCH_QOS if the cluster needs one
export VENV=~/.venvs/wingjepa DATA=data/data_advanced               # defaults; use scratch space if home is small

bash cluster/setup_env.sh                                           # once, on the login node
sbatch cluster/smoke_test.sbatch                                    # every step on a tiny case
sbatch --array=0-19 cluster/gen_data.sbatch configs/data_advanced.yaml train 20
sbatch --array=0-3  cluster/gen_data.sbatch configs/data_advanced.yaml test_long 4
bash cluster/submit_models.sh                                       # 6 models x 3 seeds, then their evaluation

python scripts/collect_results.py --runs runs                        # rewrites the tables of results/ from your own runs
```

| File | Job |
| --- | --- |
| `gen_data.sbatch` | one shard of simulated flights per array task, CPU |
| `train.sbatch` | one model (`scripts/train_a.py`) and its open-loop evaluation, one GPU |
| `evaluate.sbatch` | command response, sensor noise and MPPI flights of trained models, one GPU |
| `submit_models.sh` | the main models of the study, with their dependencies |
| `smoke_test.sbatch` | small end-to-end check, also runs without Slurm |
| `compiler.sh`, `setup_env.sh` | compiler module and Python environment |

Run names, as read by `scripts/collect_results.py`:

| Run | Model |
| --- | --- |
| `mlp_advh_s<seed>` | MLP |
| `a0_advh_s<seed>` | Predictive + MLP head |
| `jepa_advh_s<seed>` | JEPA + MLP head, and the trunk of WingJEPA |
| `jepapi_advh_s<seed>` | WingJEPA |
| `a0pi_advh_s<seed>` | Predictive + physics head |
| `jepressu_advh_s<seed>` | State-command head |

To keep the data outside the repository, add `--out <dir>` to the `gen_data.sbatch` lines and set
`DATA=<dir>/data_advanced`. A training job stopped by the time limit continues where it was when the same command is
submitted again.
