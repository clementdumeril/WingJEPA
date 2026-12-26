# Flying the models in PX4 SITL and Gazebo

The pretrained models fly PX4's `advanced_plane` in Gazebo without retraining. The aerodynamic equations and the airframe
are those of the training simulator; what changes is the physics engine, the sensors, the state estimator and the timing. MPPI replaces the whole PX4 control stack between takeoff and the
end of the circuit.

```
Gazebo <-> PX4 <-> uXRCE-DDS <-> wingjepa_node.py <-- TCP, JSON --> planner.py (MPPI + world model, torch)
```

| File | Role |
|---|---|
| `fly_gz.sh` | starts Gazebo (headless), PX4 and the DDS agent, takes off, starts the node |
| `wingjepa_node.py` | ROS 2 node: handover from PX4, lockstep, waypoints, gusts, log (`flight.csv`) |
| `planner.py` | receives the state, plans, returns the commands; runs on this machine or another one |
| `autopilot.py` | air data from PX4's odometry, and the small autopilot of the first 3 s, before MPPI |
| `models/advanced_plane_heavy` | the PX4 model with mass +30 % and inertias +40 % (BSD-3-Clause, `models/LICENSE`) |

## Requirements

Versions used for the flights below:

- Ubuntu 24.04 (under WSL 2, with the planner on the Windows side) and ROS 2 Jazzy
- Gazebo Harmonic (gz-sim 8.15.0) with its Python bindings (`gz.transport13`, `gz.msgs10`)
- PX4-Autopilot built for SITL. The commit is not in the logs; the node uses the topics `vehicle_status_v5`,
  `vehicle_command_v1` and `actuator_servos_v1`, so rename them in `wingjepa_node.py` if your PX4 has other versions
- a ROS 2 workspace with the matching `px4_msgs`, and MicroXRCEAgent
- Python with torch and this package for `planner.py` (no ROS needed there)

## Steps

```bash
# once: build PX4, start it once so that it writes its parameters, then add the heavy aircraft
cd ~/PX4-Autopilot && make px4_sitl gz_advanced_plane      # stop it when the plane is on the runway
cp -r <this repository>/sitl/models/advanced_plane_heavy Tools/simulation/gz/models/

# terminal 1, from this repository: the simulator and the node (waits for the planner)
AIRCRAFT=nominal bash sitl/fly_gz.sh runs/gazebo/nominal_wingjepa --duration 120

# terminal 2: the model
python sitl/planner.py --run pretrained/wingjepa --aircraft nominal --times runs/gazebo/nominal_wingjepa/plan_times.csv
```

`AIRCRAFT=heavy` with `--aircraft heavy` flies the heavy aircraft; the option of the planner gives its mass and inertia to
the physics head, the other models ignore it. `--controller px4` after the output directory flies PX4's own controller on
the same circuit, without planner. The paths are set with `PX4`, `PX4_WS` and `AGENT`. `fly_gz.sh` stops every PX4 and
Gazebo already running.

`python sitl/planner.py --run pretrained/wingjepa --bench` times one planning step, without any simulator.

## What was flown

A 350 x 250 m circuit of 120 s at 15 m/s with climbs, descents and five gusts (3 to 4 N for 1 to 1.5 s). **Each
controller flew it once per aircraft.** RMS errors in altitude and airspeed against the targets:

| Controller | Nominal aircraft | Heavy aircraft |
|---|---|---|
| PX4's own controller | finished, 12.4 m, 1.36 m/s | finished, 12.5 m, 1.18 m/s |
| WingJEPA | finished, 9.0 m, 0.39 m/s | finished, 9.2 m, 0.60 m/s |
| MLP | finished, 9.3 m, 0.31 m/s | finished, 9.2 m, 0.55 m/s |
| Predictive + MLP head | finished, 9.0 m, 0.34 m/s | finished, 8.7 m, 0.86 m/s |
| JEPA + MLP head | lost after 4.0 s | lost after 4.9 s |

PX4 follows its own guidance and limits: a reference, not a like-for-like comparison. The altitude target jumps by up to
35 m between two waypoints, which makes up most of the altitude error. The logs and
the other errors are in [results/px4_gazebo_logs/](../results/px4_gazebo_logs/README.md).

## Limits

- **Not real time.** Gazebo is paused while the planner computes. On the CPU of the flights (4 threads, shared with other
  jobs) a planning step took 1.0 s (median) with WingJEPA and 0.13 s with the MLP, for a control period of 0.05 s: the
  two-minute circuit lasted about 50 minutes with WingJEPA and 11 with the MLP.
- These scripts were cleaned up after the flights (paths turned into variables, comments shortened). The planner returns the
  same commands as the version that flew, on the same inputs; the full PX4/Gazebo chain was not run again since.
- Simulation only, without mean wind: the node sends a zero wind estimate to the models.
- The commands bypass PX4's control allocation and its failsafes (`FD_FAIL_R`, `FD_FAIL_P` and `NAV_DLL_ACT` are off).
  Do not use this on a real aircraft as it is.
