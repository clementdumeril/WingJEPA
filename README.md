# WingJEPA: learned world models that fly a fixed-wing drone

World models of about 11,000 parameters, trained on simulated flights and used by an MPPI controller. WingJEPA keeps
**99% of the aircraft outside its training range** in flight for 60 s without fine-tuning, and flies PX4's
`advanced_plane` in Gazebo. A plain MLP does as well (100%): what matters is how well a model predicts the effect of the
commands.

[![tests](https://github.com/clementdumeril/WingJEPA/actions/workflows/ci.yml/badge.svg)](https://github.com/clementdumeril/WingJEPA/actions/workflows/ci.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)

![3D view of a small aircraft flown by WingJEPA around a rectangular circuit, with its trail, its altitude target and the gusts](docs/figures/sitl_circuit.gif)

*WingJEPA on a 120 s circuit with five gusts in PX4/Gazebo SITL. Drawn from the flight log, not a Gazebo screenshot:
aircraft 16 times its size, time-lapse x3 to x15. Gazebo waits for the planner at every step.*

Project for *Physics-Inspired Machine Learning*, UC Berkeley, Fall 2026. The question: can a JEPA latent, as in SkyJEPA,
serve as the model of an aircraft in a controller, and does it do better than a plain MLP? I wrote the batched simulator,
the autopilot that flies the training data, the models, the MPPI controller and the ROS 2 node that flies them in PX4. The
airframe is PX4's. Everything here is simulated.

## Results

| Controller | Position error after 3 s, in-range / extreme aircraft | Predicted effect of the commands | Extreme aircraft kept in flight | PX4/Gazebo circuit, nominal aircraft, altitude RMSE |
| --- | ---: | ---: | ---: | ---: |
| Autopilot, no learning (TECS; PX4's own in Gazebo) | | | 100% | 12.4 m |
| MLP | 1.9 / 2.9 m | 102% | 100% | 9.3 m |
| Predictive + MLP head | 2.3 / 3.4 m | 90% | 92% | 9.0 m |
| JEPA + MLP head | 4.9 / 5.7 m | 9% | 0% | lost at 4.0 s |
| **WingJEPA** (JEPA + physics head) | 2.4 / 6.9 m | 83% | 99% | 9.0 m |

*Means over 3 training seeds. "Extreme" aircraft have their mass, inertias, aerodynamics, motor, centre of gravity and
servos all outside the training ranges. Effect of the commands: change predicted 0.5 s after an offset of the elevator (on
pitch rate) or the throttle (on airspeed), in % of the true change; the smaller of the two. Gazebo: one flight each, so
small differences mean nothing; the target altitude jumps by up to 35 m, which makes up most of the error, and PX4 follows
its own guidance, so its 12.4 m is a reference and not a ranking. Sources: [results/](results/README.md).*

- The physics head, which is given the true mass and inertia, turns a JEPA latent that cannot fly into a model that flies
  unseen aircraft.
- The JEPA latent was not necessary. The MLP, trained on 20-step rollouts, predicts better without noise and flies as well.
  So does a head that reads only the state and the commands (100% kept).
- With realistic sensor noise on in-range aircraft, WingJEPA has a lower error than the MLP (3.8 against 5.9 m), but an
  MLP trained on noisy recordings does better still (2.4 m).

![PX4/Gazebo circuit from above and in altitude: WingJEPA, the MLP and PX4 fly the 120 s, JEPA + MLP head is lost at 4 s](docs/figures/sitl_comparison.gif)

Prediction error does not tell which model can fly. The predicted effect of the commands is a much better indicator, over
36 variants of latent, head and training:

![Share of extreme aircraft kept in flight against the position error at 3 s and against the predicted effect of the commands, for 36 model variants](docs/figures/command_response.png)

Noise, turbulence, planning horizon and all the tables: [docs/RESULTS.md](docs/RESULTS.md).

## How it works

![Architecture: state and command encoders, GRU predictor, JEPA target used in training, and the MLP and physics heads](docs/figures/architecture.png)

- **Trunk (blue).** Encodes the last 0.5 s of states into a latent, then rolls it forward with the future commands.
- **JEPA loss (orange), training only.** The predicted latent must match the encoding of the true future. The trunk is
  then frozen and a head is trained on it.
- **Heads.** The MLP head reads the state from the latent. The physics head reads the latent, the
  state and the commands, outputs force and moment coefficients, and integrates the rigid-body equations.
- **Control.** Every 50 ms, MPPI scores 512 command sequences of 1 s with the model and applies the first command.

The MLP baseline has no latent. Inputs, losses, data and controller: [docs/METHOD.md](docs/METHOD.md).

## Run it

The [pretrained models](pretrained/README.md) are in the repository. The examples run on a laptop CPU and save a figure in
`runs/examples/`.

```bash
git clone https://github.com/clementdumeril/WingJEPA && cd WingJEPA
pip install -e ".[dev]"
python examples/predict.py                  # 3 s predictions on an aircraft the models never saw, about 1 min
python examples/fly.py                      # MPPI with the MLP, then TECS, on the same aircraft, about 2 min
python examples/fly.py --model wingjepa     # several minutes, the physics head is slower
python -m pytest -q
```

To train everything, on a Slurm cluster with GPUs ([cluster/README.md](cluster/README.md)):

```bash
bash cluster/setup_env.sh                                                   # Python environment
bash cluster/smoke_test.sbatch                                              # every step on 12 short flights
sbatch --array=0-19 cluster/gen_data.sbatch configs/data_advanced.yaml train 20         # 20,000 flights of 10 s
sbatch --array=0-3  cluster/gen_data.sbatch configs/data_advanced.yaml test_long 4      # 400 flights of 60 s
bash cluster/submit_models.sh                                               # once the data are ready: 6 models x 3 seeds
```

To fly the models in PX4 SITL and Gazebo: [sitl/README.md](sitl/README.md). The logs of the ten flights are in
[results/px4_gazebo_logs/](results/px4_gazebo_logs/README.md).

## Repository layout

| Path | Content |
| --- | --- |
| `wingjepa/` | simulator, autopilot, wind and sensors (`sim`, `data`), models (`models`) |
| `scripts/` | flight generation, training, evaluation, closed loop, figures (`render_*.py`, `plot_*.py`) |
| `examples/`, `pretrained/` | quick start and the four trained models |
| `sitl/` | ROS 2 node and planner for PX4/Gazebo |
| `results/`, `docs/` | tables, flight logs, method and results |
| `tests/`, `tools/` | test suite, check of the simulator against its C++ original |

## Limitations

- Simulation only, on one airframe. Each Gazebo circuit was flown once per aircraft and controller.
- The training simulator is a port of the equations Gazebo uses, so the Gazebo flights test the sensors, the estimator and
  the integration more than unknown aerodynamics.
- In severe turbulence WingJEPA keeps 95% of 50 extreme aircraft with 13.4 m of altitude error; the MLP keeps 100% with
  7.9 m.
- Not real time: during the Gazebo flights, on a laptop CPU shared with other jobs, one 50 ms step took about 1 s to plan with
  WingJEPA and 0.13 s with the MLP.
- The physics head is given the true mass and inertia. The other models are not.

## Credits

- Method: SkyJEPA (Rao et al., [arXiv 2606.23444](https://arxiv.org/abs/2606.23444)), reimplemented without its code; I am
  not one of its authors. SIGReg comes from LeJEPA (Balestriero and LeCun, [arXiv 2511.08544](https://arxiv.org/abs/2511.08544)).
- Equations of the aerodynamics, propeller and servos translated from [gz-sim](https://github.com/gazebosim/gz-sim),
  Apache-2.0 ([NOTICE](NOTICE)).
- Aircraft: `advanced_plane` and its mesh from [PX4-gazebo-models](https://github.com/PX4/PX4-gazebo-models), BSD-3-Clause
  ([assets/mesh](assets/mesh/README.md)).
- The simulator of this repository came first. I then generalised it into
  [wingbatch](https://github.com/clementdumeril/wingbatch), which reads the SDF model and flies N aircraft at once.

Clément Dumeril, [clement.dumeril.net](https://clement.dumeril.net). MIT license, citation in [CITATION.cff](CITATION.cff).
