# Pretrained models

Four world models, seed 0, about 50 kB each, from a set of 20,000 simulated flights of 10 s, 80 % of them for training
(`configs/data_advanced.yaml`).
These are the weights flown in PX4/Gazebo ([sitl/](../sitl/README.md)). Each directory holds `model.pt` and the
`config.json` of its training run.

| Directory | Model | Source run | Parameters | 3 s position error, in range / extreme | Aircraft kept, in range / extreme | Altitude error, extreme | Elevator effect |
|---|---|---|---|---|---|---|---|
| `wingjepa` | WingJEPA (JEPA + physics head) | `jepapi_advh_s0` | 11,542 | 2.4 / 6.9 m | 100 / 97 % | 7.3 m | 86 % |
| `mlp` | MLP | `mlp_advh_s0` | 10,559 | 1.9 / 2.9 m | 100 / 100 % | 7.3 m | 102 % |
| `predictive_mlp` | Predictive + MLP head | `a0_advh_s0` | 10,713 | 2.4 / 3.6 m | 99 / 98 % | 7.1 m | 97 % |
| `jepa_mlp` | JEPA + MLP head | `jepa_advh_s0` | 10,713 | 4.8 / 5.6 m | 0 / 0 % | - | 6 % |
| - | TECS autopilot, for reference | | | | 100 / 100 % | 8.6 m | |

- *In range / extreme*: aircraft drawn inside or outside the training ranges of mass, inertia, aerodynamics, motor, CG
  and servos.
- *Position error*: RMS over about 2,000 open-loop predictions per group.
- *Aircraft kept*: 100 aircraft per group flown for 60 s by MPPI, steady wind, no turbulence. A flight is lost when it leaves the envelope.
- *Elevator effect*: predicted change of pitch rate 0.5 s after an elevator offset, in % of the true one, extreme
  aircraft. `jepa_mlp` barely sees the elevator (6 %), and it cannot fly.

The plain MLP is the most accurate of the four without sensor noise and flies as well as WingJEPA. All the numbers, with
the airspeed and bank errors, are in [metrics.json](metrics.json); they are for this seed;
[results/](../results/README.md) has the means of three.

`mppi.json` holds the controller settings, tuned once on closed-loop flights with another seed (20 in-range and
20 extreme aircraft) and shared by every model: 512 sequences of
20 steps (1 s), exploration noise `sigma` (elevator, aileron, rudder in rad, throttle), temperature `lam`.

```python
from wingjepa.eval.io import load_model
model, config, normalizer = load_model("pretrained/wingjepa")
```

The larger test of `scripts/closed_loop.py` takes the same directories (GPU advised):

```bash
python scripts/closed_loop.py --controllers tecs pretrained/wingjepa pretrained/mlp --params-from pretrained/mppi.json \
    --horizon 20 --samples 512 --n-train 100 --n-test 100 --seed 1 --out runs/closed_loop/pretrained.json
```
