# PX4/Gazebo flight logs

Ten flights of PX4's `advanced_plane` in PX4 SITL + Gazebo: two aircraft, five controllers, one flight each.
Simulation, not a real aircraft. `<aircraft>_<controller>.csv` is the log at 20 Hz, the `.json` next to it holds the
course, the gusts, the model and the planning times.

- `nominal`: PX4's model unchanged. `heavy`: mass +30 %, inertias +40 %.
- `px4`: PX4's own fixed-wing stack (NPFG guidance, TECS). The others are MPPI with a learned model, 512 samples and a
  1 s horizon: `mlp` (MLP), `a0` (Predictive + MLP head), `jepa` (JEPA + MLP head), `jepapi` (WingJEPA, JEPA + physics
  head). None of the models saw Gazebo data; the physics head is given the true mass and inertia.
- Course: 350 x 250 m circuit with altitude steps, 15 m/s, five gusts (force pulses of 3 or 4 N on a 1 kg aircraft).

| Aircraft | Controller | End | Altitude RMS (m) | Airspeed RMS (m/s) | Bank RMS (deg) |
|---|---|---|---|---|---|
| nominal | PX4 | 120 s | 12.38 | 1.36 | 7.63 |
| nominal | MLP | 120 s | 9.31 | 0.31 | 4.88 |
| nominal | Predictive + MLP head | 120 s | 9.02 | 0.34 | 5.11 |
| nominal | JEPA + MLP head | lost at 4.0 s | | | |
| nominal | WingJEPA | 120 s | 9.04 | 0.39 | 4.55 |
| heavy | PX4 | 120 s | 12.46 | 1.18 | 7.70 |
| heavy | MLP | 120 s | 9.21 | 0.55 | 5.16 |
| heavy | Predictive + MLP head | 120 s | 8.71 | 0.86 | 5.22 |
| heavy | JEPA + MLP head | lost at 4.9 s | | | |
| heavy | WingJEPA | 120 s | 9.17 | 0.60 | 4.72 |

RMS error to the targets over $t \ge 0$. The altitude target jumps by up to 35 m at the corners, which makes up most of
the altitude error. PX4 follows its own guidance and does not receive `phi_ref`, so its bank column is not a tracking
error. "Lost": both JEPA + MLP head flights went past 75 degrees of bank, one of the limits that end a flight.

The simulation waits for the planner at every 50 ms step. With the physics head, planning took about 1 s per step on
4 CPU threads (`planner.median_ms` in the JSON files), so these flights do not show real-time control.

| Column | Unit | |
|---|---|---|
| `t` | s | 0 = MPPI takes over; before that, 3 s of a simple autopilot (PX4 for `px4`) |
| `north`, `east`, `h` | m | position in PX4's local frame, height above it |
| `Va`, `alpha`, `beta` | m/s, rad | airspeed, angle of attack, sideslip |
| `phi`, `theta`, `psi` | rad | attitude, NED / front-right-down |
| `h_ref`, `phi_ref` | m, rad | altitude and bank targets (the airspeed target is 15 m/s) |
| `wp` | | index of the current waypoint |
| `de`, `da`, `dr`, `thr` | rad, 0-1 | elevator (> 0 nose down), aileron (> 0 roll left), rudder (> 0 yaw left), throttle |
| `gust_e`, `gust_n`, `gust_u` | N | gust force, east, north, up |

`python scripts/render_sitl.py --flight nominal_jepapi` draws a flight in 3D.
