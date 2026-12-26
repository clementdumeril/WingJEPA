"""Fly an aircraft the model never saw: MPPI in closed loop with a pretrained world model, on a laptop CPU.

    python examples/fly.py                     # MLP, about two minutes
    python examples/fly.py --model wingjepa    # a few minutes: the physics head is about 10 times slower
    python examples/fly.py --model jepa_mlp    # does not see the effect of the commands: loses the aircraft

Draws one aircraft outside the training ranges, trims it, lets the TECS autopilot hold it for 2 s, then hands it to
MPPI: every 50 ms, 512 command sequences of 1 s are scored with the world model and averaged with weights that favour
the best ones. The targets of altitude, airspeed and bank change every 10 s. TECS then flies the same aircraft for
comparison. Same simulator, controller and settings as scripts/closed_loop.py. Prints the outcome and the tracking
errors, saves a figure.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import closed_loop  # noqa: E402

DT = closed_loop.DT
STYLE = {"wingjepa": ("WingJEPA", "#1a9a6c"), "mlp": ("MLP", "#2a78d6"),
         "predictive_mlp": ("Predictive + MLP head", "#eb6834"), "jepa_mlp": ("JEPA + MLP head", "#8e44ad"),
         "tecs": ("TECS", "#8a8983")}
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="mlp", choices=[k for k in STYLE if k != "tecs"])
    ap.add_argument("--seed", type=int, default=0, help="aircraft, wind and targets")
    ap.add_argument("--duration", type=float, default=20.0, help="seconds of flight under MPPI")
    ap.add_argument("--turbulence", default="none", choices=closed_loop.LEVELS)
    ap.add_argument("--out", default="runs/examples/fly.png")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    torch.set_num_threads(1)                          # one aircraft: small tensors, more threads only add overhead

    cfg = yaml.safe_load(open(ROOT / "configs" / "data_advanced.yaml", encoding="utf-8"))
    cfg["aircraft"]["config"] = str(ROOT / cfg["aircraft"]["config"])
    cfg["sim"]["warmup_s"] = 2                        # 10 s in the tests; the aircraft starts trimmed, 2 s are enough
    run_dir = ROOT / "pretrained" / a.model
    model_cfg = json.load(open(run_dir / "config.json"))
    std = np.asarray(model_cfg["norm"]["std"][:closed_loop.N_STATE])
    # one aircraft, outside the training ranges, no sensor noise; the MPPI settings of pretrained/mppi.json
    args = argparse.Namespace(n_train=0, n_test=1, seed=a.seed, duration=a.duration, turbulence=a.turbulence, gust=0.0,
                              noise=0.0, noise_kind="gauss", noise_rho=0.95, storm_prob=None, refs="steps", chunk=0,
                              compile=0, **json.load(open(ROOT / "pretrained" / "mppi.json")))
    flights = {}
    for name, controller in ((a.model, os.path.relpath(run_dir)), ("tecs", "tecs")):
        t0 = time.time()
        fl, trace, alive = closed_loop.run(controller, args, cfg, std, model_cfg["H"], torch.device("cpu"))
        flights[name] = (trace, alive[0], time.time() - t0)

    print(f"\naircraft: mass {fl.params[0, 0]:.2f} kg (nominal {fl.p['mass']:.2f}), "
          f"{a.duration:g} s, new targets every 10 s")
    print(f"{'':24s}{'outcome':>18s}{'altitude':>11s}{'airspeed':>11s}{'bank':>9s}   RMS tracking error")
    for name, (tr, alive, seconds) in flights.items():
        rms = lambda x, y: float(np.sqrt(np.mean((tr[x][0][alive] - tr[y][0][alive]) ** 2)))   # noqa: E731
        outcome = "still flying" if alive[-1] else f"lost at {alive.sum() * DT:.1f} s"
        print(f"{STYLE[name][0]:24s}{outcome:>18s}{rms('h', 'h_ref'):9.1f} m{rms('Va', 'V_ref'):7.2f} m/s"
              f"{np.degrees(rms('phi', 'phi_ref')):6.1f} deg   ({seconds:.0f} s of computing)")

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    plot(out, flights)
    print(f"figure: {out}")


def plot(out, flights):
    plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": GRID})
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    deg = 180 / np.pi
    panels = [("altitude (m)", "h", "h_ref", 1), ("airspeed (m/s)", "Va", "V_ref", 1), ("bank (deg)", "phi", "phi_ref", deg)]
    for axis, (title, x, ref, scale) in zip(ax, panels):
        for name, (tr, alive, _) in reversed(flights.items()):
            t = np.arange(len(alive)) * DT
            axis.plot(t[alive], tr[x][0][alive] * scale, color=STYLE[name][1], lw=2.2, label=STYLE[name][0])
            if not alive[-1] and alive.any():
                axis.plot(t[alive][-1], tr[x][0][alive][-1] * scale, "x", color=STYLE[name][1], ms=10, mew=3)
        tr = max((f[0] for f in flights.values()), key=lambda f: np.isfinite(f[ref][0]).sum())
        axis.plot(t, tr[ref][0] * scale, color=INK, lw=1.5, ls=(0, (4, 2)), label="target")
        axis.set(title=title, xlabel="time (s)", xlim=(0, t[-1] + DT))
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside upper center", ncols=3, frameon=False)
    fig.savefig(out, dpi=130, facecolor="white")


if __name__ == "__main__":
    main()
