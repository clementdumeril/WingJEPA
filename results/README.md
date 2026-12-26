# Result tables

One row per model and test condition, with the mean and the sample standard deviation over three training seeds. The
page to read first is [docs/RESULTS.md](../docs/RESULTS.md).

| File | Content | Raw results from |
| --- | --- | --- |
| `prediction.csv` | Open-loop errors at 1, 3 and 5 s | `scripts/eval_skyjepa.py` |
| `noise.csv` | Open-loop errors with noisy measurements | `scripts/eval_skyjepa.py --realistic-noise 1` |
| `command_response.csv` | Predicted effect of each command, main models | `scripts/command_response.py` |
| `variants.csv` | Position error, command response and share kept for 36 variants | `scripts/plot_results.py --collect` |
| `closed_loop.csv` | MPPI flights in the training simulator | `scripts/closed_loop.py` |
| `planning_horizon.csv` | Flights through storm cells, planning 1 to 5 s ahead | `scripts/closed_loop.py --storm-prob 1` |
| `planning_horizon_retuned.csv` | The same at 1 and 5 s with MPPI retuned at each horizon, one seed | `scripts/closed_loop.py --storm-prob 1` |
| `px4_gazebo.csv` | One 120 s circuit per aircraft and controller in PX4/Gazebo | [px4_gazebo_logs/](px4_gazebo_logs/README.md) |
| `tsweep.csv` | Errors against the training rollout length, one row per seed | `scripts/plot_tsweep.py --collect` |

`scripts/collect_results.py` builds every table except `variants.csv`, `tsweep.csv` and `planning_horizon_retuned.csv` from
the evaluation files of the runs, which are too large for the repository. `variants.csv` needs all 36 variants;
`cluster/submit_models.sh` trains the six main models.

## Models

| Name | `run` | Description |
| --- | --- | --- |
| MLP | `mlp` | Last 0.5 s of states and commands to the next state, trained on 20-step rollouts (`mlpT1`: one step) |
| Predictive + MLP head | `a0` | Latent trained to predict the true state |
| Predictive + physics head | `a0pi` | Physics head trained on the frozen `a0` latent (`cdirect`: trained end-to-end) |
| JEPA + MLP head | `jepa` | Latent trained to predict its own future, read by an MLP |
| JEPA + residual head | `jeparesid` | Head on the latent, the state and the commands, no equations of motion |
| WingJEPA | `jepapi` | JEPA latent with a physics head: force and moment coefficients, then the rigid-body equations |
| State-command head | `jepressu` | The residual head without the latent |
| Hold last state | `hold` | Reference: every future state equals the last measured one |
| TECS, PX4 | `tecs` | Classical autopilots: mine, which flew the training data, and the PX4 flight stack |

The suffix `_advh` is the dataset, `configs/data_advanced.yaml`. `_advnt` runs are trained on noisy recordings. `st*`
runs are trained on storm flights (`configs/data_storm.yaml`).

## Definitions

- `in_range`: parameters drawn from the training ranges. `extreme`: every parameter outside them.
- `position_3s_m`, `attitude_3s_deg`: RMS error of the rollout after 3 s.
- `state_error_1s`, `state_error_3s`: error averaged over the 9 states, each divided by its standard deviation in the
  training data. RMS over the rollouts in `prediction.csv`, median in `noise.csv`.
- `compounding_3s`: state error of the rollout divided by the error of a one-step prediction made from the true history.
- `noise`: `white` has a level in standard deviations of each state. `realistic` is a multiple of a sensor suite
  (airspeed 0.5 m/s, gyros 1 deg/s, angles 1 deg, climb rate 0.3 m/s, plus constant offsets). Position errors were not
  computed with white noise.
- `*_pct` in `command_response.csv`: median predicted effect of a command offset after 0.5 s, in % of the median true
  effect. `smallest_pct` is the smaller of elevator and throttle, taken per seed. `elevator_right_sign_pct` is the share
  of windows where the predicted effect has the right sign.
- `kept_pct`: share of aircraft that stay inside the flight envelope for 60 s. The tracking errors of an aircraft stop
  when it is lost, so they mean little for a model that loses most of them.
- `test` in `closed_loop.csv`: 100 aircraft per group, or a separate set of 50 extreme aircraft for the harder conditions.
- `altitude_rmse_in_cells_m`: altitude error where the vertical wind of the storm exceeds 1 m/s, all aircraft pooled.
  `altitude_rmse_m` is the mean over the aircraft of their RMS error.
- `WingJEPA, latent trained through the physics head` in `px4_gazebo.csv`: same architecture, with the state error of the
  physics head added to the JEPA loss. Its two flight logs are not included.
- `lateral_rmse_m`: RMS distance to the 350 x 250 m circuit. `planning_median_ms`: one MPPI step for one aircraft on a
  laptop CPU.
- An empty standard deviation means a single value (TECS and holding the last state have no training seed).

`tsweep.csv` comes from an earlier set of runs, before a fix in how the climb rate is computed from the recorded
altitude. Its 20-step values differ slightly from `prediction.csv` (MLP 2.95 m against 2.92 m, predictive latent 3.62 m
against 3.42 m on extreme aircraft). `mlp_direct` is the MLP, `a0` the predictive latent and `jepa` the JEPA, both with an
MLP head.
