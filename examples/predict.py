"""Predict 3 s of flight of an aircraft the models never saw.

    python examples/predict.py [--seed 0] [--models wingjepa mlp predictive_mlp jepa_mlp]

Draws one aircraft outside the training ranges (mass, inertia, aerodynamics, motor, CG, servos), flies it for 30 s in
the simulator under the TECS autopilot, then lets each pretrained model predict 3 s from the last 0.5 s of measurements
and the commands alone, starting again every second. Prints the errors and saves a figure. Laptop CPU, no dataset.
"""
import argparse
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from eval_skyjepa import attitude_error, kinematics  # noqa: E402
from generate_flights import simulate  # noqa: E402
from wingjepa.data.windows import N_STATE, STATE, aircraft_params, features  # noqa: E402
from wingjepa.eval.io import DT, load_model, predict, starts  # noqa: E402
from wingjepa.sim.common import load_config  # noqa: E402

STYLE = {"wingjepa": ("WingJEPA", "#1a9a6c"), "mlp": ("MLP", "#2a78d6"),
         "predictive_mlp": ("Predictive + MLP head", "#eb6834"), "jepa_mlp": ("JEPA + MLP head", "#8e44ad")}
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
FUTURE = 60                                                                   # 3 s at 20 Hz


def fly(seed, duration):
    """One flight of one aircraft drawn outside the training ranges."""
    cfg = yaml.safe_load(open(ROOT / "configs" / "data_advanced.yaml", encoding="utf-8"))
    cfg["aircraft"]["config"] = str(ROOT / cfg["aircraft"]["config"])
    nominal = load_config(cfg["aircraft"]["config"])
    data, meta, channels = simulate(np.random.default_rng(seed), 1, duration, 1, cfg)
    m = {k: float(v[0]) for k, v in meta.items() if np.ndim(v) and np.issubdtype(np.asarray(v).dtype, np.number)}
    pct = lambda x: f"{100 * (x - 1):+.0f} %"                                 # noqa: E731
    print("aircraft against the nominal one: "
          f"mass {pct(m['mass'] / nominal['mass'])}, pitch inertia {pct(m['Iyy'] / nominal['Iyy'])}, "
          f"lift {pct(m['aero_scale_CL'])}, elevator {pct(m['aero_scale_de'])}, motor {pct(m['power_scale'])}, "
          f"servo lag {pct(m['servo_tau'] / nominal['servo_tau'])}")
    return data, meta, channels


def rollouts(name, seq, params, psi0, pos0, wind):
    """3 s predictions of one model from every start: states (N, 60, 9), heading (N, 60), positions (N, 60, 3)."""
    model, cfg, norm = load_model(ROOT / "pretrained" / name)
    ac = np.repeat(params, len(seq), 0) if cfg["head"] == "physics" else None  # the physics head knows mass, inertia
    states = predict(model, norm, seq, cfg["H"], True, ac).astype(np.float64)
    psi, vel = kinematics(states, psi0, wind)
    return states, psi, pos0[:, None] + np.cumsum(vel, 1) * DT


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=0, help="aircraft, wind and flight")
    ap.add_argument("--models", nargs="+", default=["wingjepa", "mlp", "jepa_mlp"], choices=list(STYLE))
    ap.add_argument("--duration", type=float, default=30.0, help="length of the simulated flight (s)")
    ap.add_argument("--show", type=int, default=None, help="which start to draw (default: the most dynamic one)")
    ap.add_argument("--out", default="runs/examples/predict.png")
    a = ap.parse_args()
    t0 = time.time()

    data, meta, channels = fly(a.seed, a.duration)
    X, alive, _ = features(data, channels)
    H = 11                                                                    # 0.55 s of history, last row = now
    begin = starts(alive, H, FUTURE, int(1 / DT))[:, 1]
    if not len(begin):
        raise SystemExit("this flight left the envelope too early, try another --seed")
    raw = {k: data[0, :, channels.index(k)].astype(np.float64)
           for k in ("north", "east", "h", "psi", "wind_n_est", "wind_e_est")}
    now = begin + H - 1
    future = now[:, None] + 1 + np.arange(FUTURE)
    seq = X[0][begin[:, None] + np.arange(H + FUTURE)]
    pos = np.stack([raw["north"], raw["east"], raw["h"]], -1)
    true, wind = seq[:, H:, :N_STATE].astype(np.float64), np.stack([raw["wind_n_est"], raw["wind_e_est"]], -1)[now]
    print(f"flight of {a.duration:g} s simulated, {len(begin)} predictions of 3 s per model\n")

    print(f"{'':24s}{'position error (m)':>27s}{'attitude (deg)':>17s}")
    print(f"{'':24s}{'1 s':>9s}{'2 s':>9s}{'3 s':>9s}{'3 s':>17s}")
    res = {}
    for name in a.models:
        states, psi, p = rollouts(name, seq, aircraft_params(meta), raw["psi"][now], pos[now], wind)
        e_pos = np.linalg.norm(p - pos[future], axis=-1)
        e_att = attitude_error(states, true, psi, raw["psi"][future])
        rms = np.sqrt(np.mean(e_pos ** 2, 0))
        res[name] = (states, p, rms)
        print(f"{STYLE[name][0]:24s}{rms[19]:9.2f}{rms[39]:9.2f}{rms[59]:9.2f}"
              f"{np.sqrt(np.mean(e_att[:, -1] ** 2)):17.1f}")

    show = a.show if a.show is not None else int(np.argmax(np.ptp(true[:, :, STATE.index("phi")], 1)))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    plot(out, a.seed, show, X[0], raw, pos, now, future, res)
    print(f"\nfigure: {out}  ({time.time() - t0:.1f} s in total)")


def plot(out, seed, i, X, raw, pos, now, future, res):
    plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": GRID})
    fig, ax = plt.subplots(2, 3, figsize=(12, 6.4), layout="constrained")
    k0, past, t = now[i], np.arange(now[i] - 10, now[i] + 1), np.arange(1, FUTURE + 1) * DT
    span = np.r_[past, future[i]]
    deg = 180 / np.pi
    panels = [("airspeed (m/s)", "Va", 1), ("bank (deg)", "phi", deg), ("pitch rate (deg/s)", "q", deg),
              ("altitude change (m)", None, 1)]
    for axis, (label, key, scale) in zip(ax.flat, panels):
        axis.axvspan((past[0] - k0) * DT, 0, color=GRID, alpha=0.6, lw=0)
        truth = X[span, STATE.index(key)] * scale if key else pos[span, 2] - pos[k0, 2]
        for name, (states, p, _) in res.items():
            y = states[i, :, STATE.index(key)] * scale if key else p[i, :, 2] - pos[k0, 2]
            axis.plot(t, y, color=STYLE[name][1], lw=2)
        axis.plot((span - k0) * DT, truth, color=INK, lw=1.8, ls=(0, (4, 2)))
        axis.set(title=label, xlabel="time (s)", xlim=((past[0] - k0) * DT, 3))
    ax[0, 0].text(-0.25, 0.03, "history", transform=ax[0, 0].get_xaxis_transform(), ha="center", color=MUTED,
                  fontsize=9)

    axis = ax[1, 1]
    axis.plot(pos[:, 1], pos[:, 0], color=INK, lw=1.6, ls=(0, (4, 2)))
    for name, (_, p, _) in res.items():
        for j in range(0, len(p), 3):
            axis.plot(np.r_[pos[now[j], 1], p[j, :, 1]], np.r_[pos[now[j], 0], p[j, :, 0]], color=STYLE[name][1], lw=2)
    axis.plot(pos[now[::3], 1], pos[now[::3], 0], "o", color=INK, ms=3.5)
    axis.set(title="3 s predictions seen from above", xlabel="east (m)", ylabel="north (m)")
    axis.set_aspect("equal", adjustable="datalim")

    axis = ax[1, 2]
    for name, (_, _, rms) in res.items():
        axis.plot(t, rms, color=STYLE[name][1], lw=2.2, label=STYLE[name][0])
    axis.plot([], [], color=INK, lw=1.8, ls=(0, (4, 2)), label="simulator")
    axis.set(title=f"position error (m), RMS of {len(now)} starts", xlabel="time (s)", xlim=(0, 3), ylim=(0, None))
    fig.legend(*axis.get_legend_handles_labels(), loc="outside upper center", ncols=len(res) + 1, frameon=False)
    fig.savefig(out, dpi=130, facecolor="white")


if __name__ == "__main__":
    main()
