# Results

Learned models of a 1 kg fixed-wing drone (PX4's `advanced_plane`), used by an MPPI controller. WingJEPA is a JEPA
latent read by a physics head. It is compared with models trained on the same set of 20,000 simulated flights (80% of them
for training), with about 11,000 parameters each (5,800 for the state-command head).

- WingJEPA, whose physics head is given the true mass and inertia, keeps 99% of the aircraft outside its training range in
  flight, without fine-tuning. It also flies PX4's aircraft in PX4/Gazebo.
- A plain MLP trained on 20-step rollouts does as well in flight and predicts better without noise. The JEPA latent was
  not necessary here.
- Among the models trained on clean data and tested with realistic sensor noise, WingJEPA has the lowest error on in-range
  aircraft. The Predictive + physics heads were not tested with it.
- The predicted effect of the commands is a much better indicator of whether a model can fly than its prediction error.

Everything is simulated. Values are means over three training seeds; standard deviations, all conditions and
definitions are in [results/](../results/README.md). *In-range* aircraft have parameters drawn from the training
ranges. *Extreme* aircraft have every parameter outside them (mass 20 to 35% from nominal, inertias 30 to 45%).

## Prediction

RMS error after 3 s, from the last 11 samples (0.5 s) of measurements and the commands, 200 test aircraft per group.

| Model | Position, in-range (m) | Attitude, in-range (deg) | Position, extreme (m) |
| --- | ---: | ---: | ---: |
| Hold last state | 10.1 | 34.0 | 9.6 |
| MLP, one-step training | 2.7 | 7.9 | 5.1 |
| **MLP** | **1.9** | **4.7** | **2.9** |
| Predictive + MLP head | 2.3 | 9.9 | 3.4 |
| Predictive + physics head | 2.2 | 6.8 | 3.8 |
| Predictive + physics head, end-to-end | 2.0 | 5.1 | 3.4 |
| JEPA + MLP head | 4.9 | 16.5 | 5.7 |
| WingJEPA | 2.4 | 5.9 | 6.9 |
| State-command head (no latent) | 2.6 | 6.6 | 6.9 |

The physics head halves the position error of the JEPA latent. Most of that gain comes from reading the state and the
commands: a head with these inputs and no equations of motion reaches 2.5 m. On extreme aircraft, WingJEPA extrapolates
worse than the MLP. Source: [prediction.csv](../results/prediction.csv).

## Sensor noise

Position error after 3 s (m) with realistic sensors: airspeed 0.5 m/s, gyros 1 deg/s, angles 1 deg, climb rate 0.3 m/s,
plus constant offsets. "x4" is four times this noise.

| Model | Trained on | In-range, x1 | In-range, x4 | Extreme, x1 | Extreme, x4 |
| --- | --- | ---: | ---: | ---: | ---: |
| MLP | clean data | 5.9 | 22.3 | 6.4 | 22.7 |
| Predictive + MLP head | clean data | 8.5 | 26.0 | 8.9 | 26.1 |
| JEPA + MLP head | clean data | 7.4 | 22.9 | 8.1 | 23.8 |
| State-command head | clean data | 5.1 | 13.7 | 8.7 | 15.7 |
| WingJEPA | clean data | 3.8 | 12.2 | 8.2 | 17.3 |
| MLP | noisy inputs | 3.1 | 9.5 | 4.5 | 10.4 |
| MLP | noisy recordings | 2.4 | 5.2 | 3.8 | 6.1 |
| WingJEPA | noisy recordings | 3.0 | 6.5 | 6.9 | 9.5 |

On extreme aircraft, WingJEPA beats the MLP only from x2 upwards. Training with noise helps more than the choice of
model, and the MLP then has a lower position error than WingJEPA. The missing row, WingJEPA with noisy inputs, was not
trained on this dataset. Source: [noise.csv](../results/noise.csv).

## Closed loop

MPPI flies each aircraft for 60 s, with a new altitude, airspeed and bank target every 10 s. "Kept" is the share of
aircraft that never leave the flight envelope. TECS is the autopilot that flew the training data.

100 extreme aircraft, clean sensors, steady wind, no turbulence:

| Controller | Kept (%) | Altitude RMSE (m) | Airspeed RMSE (m/s) | Bank RMSE (deg) |
| --- | ---: | ---: | ---: | ---: |
| TECS | 100 | 8.6 | 1.23 | 5.2 |
| MLP | 100 | 7.3 | 0.95 | 4.3 |
| Predictive + MLP head | 92 | 7.1 | 1.01 | 4.5 |
| JEPA + MLP head | 0 | lost after 6 s on average | | |
| WingJEPA | 99 | 7.4 | 1.01 | 4.3 |
| State-command head | 100 | 7.3 | 1.01 | 4.5 |

The altitude error is dominated by the steps of the target. Harder conditions, on another 50 extreme aircraft (kept /
altitude RMSE):

| Condition | WingJEPA | Predictive + physics head | Predictive + MLP head | MLP | TECS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean, no turbulence | 100% / 7.7 m | 100% / 7.5 m | 91% / 7.2 m | 100% / 7.4 m | 100% / 8.9 m |
| Realistic sensors x4 | 100% / 9.4 m | not flown | 65% / 9.0 m | 100% / 10.7 m | 100% / 18.7 m |
| White noise, 1 std | 98% / 9.5 m | 100% / 9.0 m | 58% / 9.4 m | 100% / 9.9 m | 100% / 41.5 m |
| Severe turbulence | 95% / 13.4 m | 100% / 11.8 m | 86% / 8.4 m | 100% / 7.9 m | 100% / 10.3 m |

Severe turbulence is the weak point of WingJEPA. Its physics head assumes a constant wind over the prediction, which is
a likely cause that I did not isolate. Source: [closed_loop.csv](../results/closed_loop.csv).

## Command response

One command is offset over the whole future, in the model and in a re-simulation of the same aircraft. The table gives
the predicted effect after 0.5 s in % of the true one (100 is perfect), on extreme aircraft: elevator on pitch rate,
throttle on airspeed.

| Model | Elevator (%) | Throttle (%) | Kept in flight (%) |
| --- | ---: | ---: | ---: |
| MLP | 102 | 105 | 100 |
| Predictive + MLP head | 98 | 91 | 92 |
| JEPA + MLP head | 9 | 26 | 0 |
| WingJEPA | 84 | 85 | 99 |
| State-command head | 82 | 82 | 100 |

![Share of extreme aircraft kept in flight against the position error at 3 s and against the predicted command effect, for 36 model variants](figures/command_response.png)

Over 36 variants (latent, head, training horizon, data, noise), the share of aircraft kept follows the smaller of the
two responses (Spearman 0.88) and not the position error (-0.27). One exception predicts 64% of the effect and keeps no
aircraft: its head reads the commands but not the state. The variants share pretrained networks, so they are not
independent, and the Predictive + physics heads are not among them: their command response was not measured. The effect of
the aileron is within 5% for the main models that fly; that of the rudder is overestimated, by 33% for the MLP and 70% for
WingJEPA. Sources: [command_response.csv](../results/command_response.csv),
[variants.csv](../results/variants.csv).

## PX4/Gazebo

The controller replaces the PX4 flight stack on a 120 s circuit (350 x 250 m) with climbs, descents and gusts. Gazebo is
paused while MPPI plans. The heavy aircraft has +30% mass and +40% inertias. Each circuit was flown once per aircraft
and controller, so small differences are not significant. The training simulator is a port of the equations Gazebo uses, so
these flights test the sensors, the estimator and the integration more than unknown aerodynamics. The physics head is given
the mass and inertia of the heavy aircraft; the other models are not.

| Controller | Lateral, nominal (m) | Altitude, nominal (m) | Bank, nominal (deg) | Lateral, heavy (m) | Altitude, heavy (m) | Bank, heavy (deg) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PX4 | 4.0 | 12.4 | 7.6 | 4.1 | 12.5 | 7.7 |
| MLP | 4.1 | 9.3 | 4.9 | 4.6 | 9.2 | 5.2 |
| Predictive + MLP head | 4.0 | 9.0 | 5.1 | 4.8 | 8.7 | 5.2 |
| JEPA + MLP head | lost at 4.0 s | | | lost at 4.9 s | | |
| WingJEPA | 4.3 | 9.0 | 4.6 | 3.7 | 9.2 | 4.7 |

PX4 follows its own guidance and limits, so it is a reference and not a like-for-like comparison; it also starts 6 m below
the target. On a laptop CPU shared with other jobs, one planning step took about 1 s with WingJEPA and 0.13 s with the MLP,
against a control period of 0.05 s: neither ran in real time during these flights. Sources: [px4_gazebo.csv](../results/px4_gazebo.csv),
[flight logs](../results/px4_gazebo_logs/README.md). How to fly it: [sitl/](../sitl/README.md).

![PX4/Gazebo circuit from above and in altitude: WingJEPA, the MLP and PX4 fly the 120 s, JEPA + MLP head is lost at 4 s](figures/sitl_comparison.gif)

## Planning horizon

100 extreme aircraft fly through storm cells (local downbursts) with models retrained on storm flights. Altitude RMSE
inside the cells (m):

| Model | 1 s | 2 s | 3 s | 5 s |
| --- | ---: | ---: | ---: | ---: |
| MLP | 7.7 | 7.8 | 7.7 | 8.4 |
| WingJEPA | 8.6 | 9.2 | 10.2 | 17.7 |

Planning further ahead did not help. The models were trained on 1 s rollouts and MPPI was tuned at 1 s, which favours the
short horizon: with MPPI retuned at each horizon (one seed), the errors at 5 s are 10.9 m for WingJEPA and 7.8 m for the
MLP, against 8.5 and 7.8 m at 1 s. TECS has 10.0 m. Sources: [planning_horizon.csv](../results/planning_horizon.csv),
[planning_horizon_retuned.csv](../results/planning_horizon_retuned.csv).

The training horizon matters more: from 1-step to 20-step rollouts, the 3 s position error of the MLP on extreme
aircraft goes from 5.1 to 2.9 m and that of the predictive latent from 15.5 to 3.6 m (an earlier set of runs,
[tsweep.csv](../results/tsweep.csv), `scripts/plot_tsweep.py`).

![One-step error and 3 s position error against the training rollout length](figures/tsweep.png)

## Not tested

Real flight, another airframe, repeated Gazebo flights, a physics head without latent, and errors on the mass and
inertia that the physics head is given (the other models do not receive them).
