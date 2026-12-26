# Method

What the models read, how they are trained, and how they fly the aircraft. The settings are those of the runs reported
in [`results/`](../results/README.md). Architecture figure: [`figures/architecture.png`](figures/architecture.png), drawn from
[`figures/architecture.tex`](figures/architecture.tex).

## Models

| Name | Latent | Head | Parameters in use |
| --- | --- | --- | --- |
| MLP | none | none: next state from the last 11 states and commands | 10,559 |
| Predictive + MLP head | trained on the state error | MLP on the latent | 10,713 |
| JEPA + MLP head | trained with the JEPA loss, then frozen | MLP on the latent | 10,713 |
| WingJEPA | trained with the JEPA loss, then frozen | physics head | 11,542 |
| Predictive + physics head | trained on the state error, frozen or end to end | physics head | 11,542 |
| State-command head | none | residual MLP on the predicted state and the commands | 5,833 |

Latent models share one trunk of 4,368 parameters: state encoder 1,456, command encoder and predictor 2,912. Code:
`wingjepa/models/jepa.py`, `physics.py` and `mlp_direct.py`.

## Inputs

One step is 50 ms. Each step has 16 quantities, standardized with the mean and standard deviation of the training
flights (`wingjepa/data/windows.py`):

- 9 states: airspeed, angle of attack, sideslip, roll, pitch and yaw rates, bank, pitch, climb rate;
- 4 commands: elevator, aileron, rudder, throttle;
- 3 components of the estimated wind (along the heading, across it, vertical), held at the last value during a prediction.

A model reads the last 11 samples (0.5 s) and the future commands. Heading and position are not inputs: they are
integrated from the predicted states. The physics head also receives the true mass and inertia of the aircraft; the
other models get no aircraft parameter.

## Encoder and predictor

- **State encoder.** Causal temporal convolutions over the 9 states (kernel 3, channels 8, 8, 16, dilations 1, 2, 4,
  GELU, residual connections). The last step gives the latent $z_t$, 24 numbers.
- **Command encoder.** The same network over the 4 commands, with channels 4, 4, 8.
- **Predictor.** A GRU cell whose hidden state is the latent. At each step it receives the encoded commands and the wind:

$$
\hat z_{t+k+1} = \mathrm{GRU}\big(\hat z_{t+k},\ [A_\omega(u_{\le t+k}),\ w_t]\big), \qquad \hat z_t = z_t .
$$

## JEPA loss

The predicted latents must match the encoding of the true future windows, over 20 steps (1 s):

$$
\mathcal L = \frac{1}{TD}\sum_{k=1}^{T} \lVert \hat z_{t+k} - z_{t+k} \rVert^2 + \lambda\ \mathrm{SIGReg}(\hat z),
\qquad T = 20,\ D = 24,\ \lambda = 0.02 .
$$

The targets come from the same encoder, with gradients: there is no moving-average copy and no stop-gradient. SIGReg
([LeJEPA](https://arxiv.org/abs/2511.08544)) prevents collapse by comparing the batch of latents with a standard
Gaussian on 128 random projections (Epps-Pulley statistic), here averaged over the 20 predicted steps.

The predictive models have the same trunk but no latent target: the error of the predicted states trains everything.

## Heads

The **MLP head** (two hidden layers of 64) reads the state directly from each predicted latent.

The **physics head** carries a physical state $x = (u, v, w, p, q, r, \phi, \theta)$, started from the last measurement.
At each step a network with two hidden layers of 64 reads the latent, the current predicted state, the commands and the
wind, and returns six body-axis coefficients. They enter the rigid-body equations, integrated with one RK4 step of 50 ms:

$$
\begin{aligned}
m(\dot v + \omega \times v) &= \bar q S\ (C_X, C_Y, C_Z)^\top + m R^\top g, \\
J\dot\omega + \omega \times J\omega &= \bar q S\ (b C_l,\ \bar c C_m,\ b C_n)^\top .
\end{aligned}
$$

There is no aerodynamic prior: `configs/priors/advanced_plane_nul.json` holds the wing area, span, chord and air density,
with every coefficient at zero. Thrust is part of $C_X$. Gusts are not modelled.

The **residual head** has the same inputs and the same step-by-step integration, but adds a learned increment to the state
instead of solving the equations of motion. Without the latent among its inputs, it is the state-command head.

Loss of the MLP and of every head: mean squared error of the normalized states over the 20 steps. The physics and
residual heads add $10^{-3}$ times the mean square of the network output.

## Data

`configs/data_advanced.yaml`, simulator `wingjepa/sim/advanced_plane.py`: PX4's `advanced_plane` (1 kg, cruise at 15 m/s)
with the equations of Gazebo's AdvancedLiftDrag, propeller and servo models, integrated at 100 Hz.

- Training set: 20,000 flights of 10 s, split 80/10/10 per flight. Test set: 400 flights of 60 s, half in range, half
  extreme.
- Autopilot: TECS with airspeeds of 10 to 22 m/s, turns, multistep excitations and smooth random commands.
- Wind: steady, up to 6 m/s horizontal and 1 m/s vertical. The models read a filtered, biased estimate of it.

Every flight has its own aircraft, each factor drawn independently and uniformly:

| Parameter | In range (training, half of the tests) | Extreme (other half) |
| --- | --- | --- |
| Mass | ±20 % | 20 to 35 % off |
| Moments of inertia | ±30 % | 30 to 45 % |
| Lift / drag coefficients | ±15 % / ±25 % | 15 to 25 % / 25 to 40 % |
| Side force, moments, damping, control effectiveness | ±20 % | 20 to 30 % |
| Motor constant | ±20 % | 20 to 35 % |
| Centre of gravity, in chords | ±0.10 | 0.10 to 0.20 |
| Servo time constant (0.1 s) | ±30 % | 30 to 50 % |

An extreme aircraft is outside the training range for all of these at once.

Other datasets: `data_advanced_turb.yaml` (turbulence and gusts), `data_advanced_upset.yaml` (recoveries from upsets) and
`data_storm.yaml` (local downdrafts, with an onboard radar image as an optional extra input). `scripts/check_dataset.py`
checks a set after its simulation.

## Training

`scripts/train_a.py`: Adam, batches of 2,048 windows, learning rate raised to 0.005 over 4,000 steps then cosine decay to
$10^{-4}$, weight decay $10^{-5}$, gradient norm clipped at 0.5. The JEPA trunk is trained for 24,000 steps, then its head
for 20,000 with the trunk frozen; the MLP and the predictive models are trained for 44,000 steps. The weights with the
lowest error on 8,192 validation windows are kept. Three seeds. Command lines:
[`cluster/submit_models.sh`](../cluster/submit_models.sh).

## Control

`scripts/closed_loop.py` runs the same MPPI controller with every model. Every 50 ms:

1. Draw 512 command sequences of 20 steps (1 s) around the previous plan. The noise is Gaussian, with standard deviations of
   0.04, 0.04 and 0.03 rad on elevator, aileron and rudder and 0.08 on the throttle, and a correlation of 0.8 between steps.
2. Predict the flight of each sequence with the model, from the last 11 measurements.
3. Score each sequence by the mean over its steps of

$$
\Big(\frac{\Delta h}{5\ \mathrm{m}}\Big)^2 + \Big(\frac{\Delta \dot h}{1\ \mathrm{m/s}}\Big)^2
+ \Big(\frac{\Delta V_a}{1\ \mathrm{m/s}}\Big)^2 + \Big(\frac{\Delta \phi}{0.1\ \mathrm{rad}}\Big)^2
+ \Big(\frac{\beta}{0.05\ \mathrm{rad}}\Big)^2 + \ell_{\mathrm{envelope}} + 0.05\ \ell_{\Delta a} .
$$

4. Average the sequences with weights $e^{-(J - J_{\min})/\gamma}$, where $\gamma$ is 0.1 times the gap between the median
   and the lowest cost. Apply the first command and shift the plan by one step.

$\Delta$ is the distance to the target; the target climb rate is $0.25\ \Delta h$, limited to 2.5 m/s, and $\Delta h$ is
clipped at 15 m. The envelope terms penalize angles of attack above 0.17 rad, airspeeds below 9 m/s, bank above 0.9 rad and
pitch above 0.6 rad. These settings were chosen from a grid of 9 on another flight seed (20
in-range and 20 extreme aircraft), with earlier versions of WingJEPA and of the Predictive + MLP head, then used for every
model. The MLP was not part of the tuning.

In PX4/Gazebo ([`sitl/`](../sitl/README.md)) the controller is the same. A course-following law sets the bank target, and
Gazebo is paused while MPPI plans.

## Metrics

- **Position and attitude error** (`scripts/eval_skyjepa.py`): RMS over open-loop rollouts of up to 5 s started every 5 s of
  the test flights. Attitude error is the angle between the true and predicted orientations.
- **State error:** root mean square over the 9 states, each divided by its standard deviation in the training flights.
- **Compounding ratio:** rollout error divided by the error of one-step predictions made from the true history.
- **Command response** (`scripts/command_response.py`): offset one command by ±2 degrees (or ±0.05 of throttle) over the whole
  prediction and compare the change in the predicted states with the change in the simulator. The reported score is the
  median predicted effect divided by the median true effect after 0.5 s: elevator on pitch rate, throttle on airspeed,
  smaller of the two.
- **Aircraft kept in flight** (`scripts/closed_loop.py`): share of 100 aircraft still inside the envelope after 60 s, with new
  targets of altitude, airspeed (11 to 19 m/s) and bank (up to 30 degrees) every 10 s. The envelope is: airspeed 4 to 35 m/s,
  angle of attack -20 to 25 degrees, sideslip 25, bank 75, pitch 80, height above 20 m.
- **Sensor noise:** either white noise in units of the training standard deviations, or a sensor model
  (`wingjepa/data/sensors.py`: 0.5 m/s of airspeed, 1 degree or 1 degree/s on angles and rates, 0.3 m/s of climb rate, plus a
  constant offset of half that size per rollout or flight).

The two animations of the Gazebo flights are drawn from the logs by `scripts/render_sitl.py` and
`scripts/render_comparison.py`. `scripts/probe_information.py` measures which states can be read from a latent.

## References

- SkyJEPA: Rao et al., [arXiv 2606.23444](https://arxiv.org/abs/2606.23444). The latent model, the frozen-trunk physics head
  and the open-loop metrics follow this paper; the code here is a separate implementation.
- LeJEPA (SIGReg): Balestriero and LeCun, [arXiv 2511.08544](https://arxiv.org/abs/2511.08544).
- MPPI: Williams et al., *Information theoretic MPC for model-based reinforcement learning*, ICRA 2017.
- TECS: Lambregts, 1983. Aircraft equations: Beard and McLain, *Small Unmanned Aircraft*, 2012.
- Aircraft model: `advanced_plane` from [PX4-gazebo-models](https://github.com/PX4/PX4-gazebo-models).
