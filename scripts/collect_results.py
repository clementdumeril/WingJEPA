"""Collects the evaluation files of the runs into the tables of results/ (one row per model and test condition).

  prediction.csv         open-loop errors                          runs/<run>_s<seed>/eval_skyjepa_test_long.json
  noise.csv              open-loop errors with noisy sensors       runs/<run>_s<seed>/eval_skyjepa_test_long_robust.json
  command_response.csv   predicted effect of the commands          runs/<run>_s<seed>/command_response.json
  closed_loop.csv        MPPI flights in the training simulator    runs/closed_loop/{advh,robust}_*.json
  planning_horizon.csv   storm flights, planning 1, 2, 3 and 5 s   runs/closed_loop/storm_*.json
  px4_gazebo.csv         circuits in PX4/Gazebo                    <flights>/{nominal,heavy}/<controller>/

Mean and sample standard deviation over the training seeds. The definitions are in results/README.md.

  python scripts/collect_results.py --runs runs [--flights DIR] [--storm-runs DIR ...]
--storm-runs: other run directories to search for the storm flights. A table whose files are missing is not written.
"""
import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {"in_range": "avions_entrainement", "extreme": "avions_de_test"}  # keys of the evaluation files
SEEDS = (0, 1, 2)
MODELS = {
    "hold_advh": "Hold last state",
    "tecs": "TECS",
    "mlpT1_advh": "MLP, one-step training",
    "mlp_advh": "MLP",
    "a0_advh": "Predictive + MLP head",
    "a0pi_advh": "Predictive + physics head",
    "cdirect_advh": "Predictive + physics head, end-to-end",
    "jepa_advh": "JEPA + MLP head",
    "jeparesid_advh": "JEPA + residual head",
    "jepapi_advh": "WingJEPA",
    "jepressu_advh": "State-command head",
}
NOISY = {  # run -> model, what it was trained on
    "mlpn_advh": ("MLP", "noisy inputs"), "a0n_advh": ("Predictive + MLP head", "noisy inputs"),
    "jepan_advh": ("JEPA + MLP head", "noisy inputs"),
    "mlp_advnt": ("MLP", "noisy recordings"), "a0_advnt": ("Predictive + MLP head", "noisy recordings"),
    "jepa_advnt": ("JEPA + MLP head", "noisy recordings"), "jepapi_advnt": ("WingJEPA", "noisy recordings"),
}
STEP_1S, STEP_3S, STEP_5S = 19, 59, 99  # index of the rollout step, 20 Hz


def load(path):
    path = Path(path)
    return json.load(open(path)) if path.exists() else None


def stats(name, values, digits):
    """{name_mean, name_std}; the std is left empty with a single value."""
    v = np.array(values, float)
    if not len(v) or not np.isfinite(v).all():
        return {f"{name}_mean": "", f"{name}_std": ""}
    std = f"{v.std(ddof=1):.{digits}f}" if len(v) > 1 else ""
    return {f"{name}_mean": f"{v.mean():.{digits}f}", f"{name}_std": std}


def write(name, rows):
    if not rows:
        print(f"{name}: no input files, not written")
        return
    with open(ROOT / "results" / name, "w", newline="", encoding="utf8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"results/{name}: {len(rows)} rows")


def seed_files(runs, run, name):
    dirs = [run] if run.startswith("hold") else [f"{run}_s{s}" for s in SEEDS]
    return [d for d in (load(runs / r / name) for r in dirs) if d]


def prediction(runs):
    rows = []
    for g, key in GROUPS.items():
        for run, model in MODELS.items():
            E = [d[key] for d in seed_files(runs, run, "eval_skyjepa_test_long.json")]
            if not E:
                continue
            at = lambda k, i: [e[k][i] for e in E]
            rows.append(dict(model=model, run=run, aircraft=g, n_aircraft=200, seeds=len(E),
                             **stats("position_3s_m", at("position_rmse_m", STEP_3S), 2),
                             **stats("attitude_3s_deg", at("attitude_rmse_deg", STEP_3S), 2),
                             **stats("position_5s_m", at("position_rmse_m", STEP_5S), 2),
                             **stats("state_error_1s", at("state_rmse_norm", STEP_1S), 3),
                             **stats("state_error_3s", at("state_rmse_norm", STEP_3S), 3),
                             **stats("compounding_3s", at("compounding_ratio", STEP_3S), 1)))
    return rows


def noise(runs):
    rows = []
    trained = {r: (m, "clean data") for r, m in MODELS.items() if r not in ("hold_advh", "tecs")} | NOISY
    for g, key in GROUPS.items():
        for run, (model, data) in trained.items():
            E = [d[key] for d in seed_files(runs, run, "eval_skyjepa_test_long_robust.json")]
            base = dict(model=model, trained_on=data, run=run, aircraft=g, n_aircraft=200, seeds=len(E))
            if not E:
                continue
            for lv in ("0", "0.25", "0.5", "1"):
                rows.append(dict(**base, noise="white", level=lv,
                                 **stats("state_error_1s", [e["noise_robustness"][lv]["median"] for e in E], 3),
                                 **stats("position_3s_m", [], 2)))
            if not all("noise_realistic" in e for e in E):
                continue
            for lv in ("0", "1", "2", "4"):
                L = [e["noise_realistic"]["levels"][lv] for e in E]
                rows.append(dict(**base, noise="realistic", level=lv,
                                 **stats("state_error_1s", [q["state_norm_median"] for q in L], 3),
                                 **stats("position_3s_m", [q["position_m"]["3"] for q in L], 2)))
    return rows


def flights(files, group):
    """run -> list over the seeds of the flight metrics. TECS has no training seed: its first file is kept."""
    out = defaultdict(dict)
    for f in files:
        for tag, d in load(f).items():
            if tag == "args" or not isinstance(d, dict) or group not in d:
                continue
            m = re.match(r"(.+)_s(\d)$", tag.split("/")[-1])
            run, seed = (m[1], m[2]) if m else (tag, 0)
            out[run].setdefault(seed, d[group])
    return {r: [v[s] for s in sorted(v)] for r, v in out.items()}


def flight_row(E):
    return dict(seeds=len(E), **stats("kept_pct", [100 * e["survival"] for e in E], 1),
                **stats("altitude_rmse_m", [e["rms_h_m"] for e in E], 2),
                **stats("airspeed_rmse_ms", [e["rms_V_ms"] for e in E], 2),
                **stats("bank_rmse_deg", [e["rms_phi_deg"] for e in E], 2),
                **stats("time_in_flight_s", [e["time_alive_s"] for e in E], 1))


def closed_loop(runs):
    cl, rows = runs / "closed_loop", []
    named = MODELS | {r: f"{m}, trained on {d}" for r, (m, d) in NOISY.items()}
    tests = [("100 per group", "clean", g, sorted(cl.glob("advh_*_s?.json"))) for g in GROUPS]
    tests += [("separate set of 50", c, "extreme", sorted(cl.glob(f"robust_{k}_s*.json"))) for c, k in (
        ("clean", "clean"), ("realistic sensors x1", "real1"), ("realistic sensors x4", "real4"),
        ("white noise, 1 std", "gauss1"), ("severe turbulence", "turb-severe"))]
    for test, condition, g, files in tests:
        F = flights(files, GROUPS[g])
        for run, model in named.items():
            if run in F:
                rows.append(dict(model=model, run=run, test=test, condition=condition, aircraft=g,
                                 n_aircraft=F[run][0]["n"], **flight_row(F[run])))
    return rows


def command_response(runs):
    rows = []
    for run, model in MODELS.items():
        E = [d[GROUPS["extreme"]] for d in seed_files(runs, run, "command_response.json")]
        if not E:
            continue
        v = {n: [100 * e[c][s]["0.5"]["model"] / e[c][s]["0.5"]["true"] for e in E]
             for n, c, s in (("elevator", "elevator", "q"), ("throttle", "throttle", "Va"),
                             ("aileron", "aileron", "p"), ("rudder", "rudder", "r"))}
        row = dict(model=model, run=run, aircraft="extreme", seeds=len(E))
        for n in v:
            row |= stats(f"{n}_pct", v[n], 1)
        row |= stats("smallest_pct", np.minimum(v["elevator"], v["throttle"]), 1)
        row |= stats("elevator_right_sign_pct", [100 * e["elevator"]["q"]["0.5"]["same_sign"] for e in E], 1)
        rows.append(row)
    return rows


def planning_horizon(dirs):
    rows, names = [], {"tecs": "TECS", "stmlp": "MLP", "stjepapi": "WingJEPA", "stjepa": "JEPA + MLP head"}
    files = lambda pattern: sorted(f for d in dirs for f in (d / "closed_loop").glob(pattern))
    for g, key in GROUPS.items():
        for h, pattern in ((1, "storm_[dl]*_s?.json"), (2, "storm_mppi_h40_s?.json"), (3, "storm_mppi_h60_s?.json"),
                           (5, "storm_mppi_h100_s?.json")):
            F = flights(files(pattern), key)
            for run, model in names.items():
                if run not in F:
                    continue
                E = F[run]
                rows.append(dict(model=model, run=run, horizon_s="" if run == "tecs" else h, aircraft=g,
                                 n_aircraft=E[0]["n"], seeds=len(E),
                                 **stats("kept_pct", [100 * e["survival"] for e in E], 1),
                                 **stats("altitude_rmse_in_cells_m", [e["rms_h_m_cellule"] for e in E], 2),
                                 **stats("altitude_rmse_m", [e["rms_h_m"] for e in E], 2)))
    return rows


def lateral_error(d):
    """RMS distance to the 350 x 250 m circuit, from the logged positions."""
    meta, R = load(d / "flight_meta.json"), list(csv.DictReader(open(d / "flight.csv")))
    P = np.array([[float(r["north"]), float(r["east"])] for r in R if float(r["t"]) >= 0]) - meta["origin"][:2]
    c, s = np.cos(meta["chi0"]), np.sin(meta["chi0"])
    P = np.c_[P @ [c, s], P @ [-s, c]]
    C = np.array([[0, 0], [350, 0], [350, 250], [0, 250], [0, 0]], float)
    dist = []
    for a, b in zip(C[:-1], C[1:]):
        k = np.clip((P - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
        dist.append(np.linalg.norm(P - a - k[:, None] * (b - a), axis=1))
    return float(np.sqrt(np.mean(np.min(dist, 0) ** 2)))


def px4_gazebo(root):
    names = {"px4": "PX4", "mlp": "MLP", "a0": "Predictive + MLP head", "jepa": "JEPA + MLP head", "jepapi": "WingJEPA",
             "jepaphys": "WingJEPA, latent trained through the physics head"}
    S = {(r["aircraft"], r["controller"]): r for r in csv.DictReader(open(root / "summary.csv"))}
    rows = []
    for ac in ("nominal", "heavy"):
        for c, model in names.items():
            r = S[ac, c]
            done = r["end"] == "duration reached"
            ms = r["plan_median_ms"]
            rows.append(dict(model=model, aircraft=ac, flights=1, completed="yes" if done else "no",
                             time_flown_s=f"{float(r['t_flown']):.1f}",
                             lateral_rmse_m=f"{lateral_error(root / ac / c):.2f}" if done else "",
                             altitude_rmse_m=f"{float(r['rms_h']):.2f}" if done else "",
                             airspeed_rmse_ms=f"{float(r['rms_V']):.2f}" if done else "",
                             bank_rmse_deg=f"{float(r['rms_phi_deg']):.2f}" if done else "",
                             planning_median_ms=f"{float(ms):.0f}" if ms else ""))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, default=ROOT / "runs")
    ap.add_argument("--flights", type=Path, help="directory of the PX4/Gazebo flights (summary.csv inside)")
    ap.add_argument("--storm-runs", type=Path, nargs="*", default=[])
    a = ap.parse_args()
    write("prediction.csv", prediction(a.runs))
    write("noise.csv", noise(a.runs))
    write("command_response.csv", command_response(a.runs))
    write("closed_loop.csv", closed_loop(a.runs))
    write("planning_horizon.csv", planning_horizon([a.runs, *a.storm_runs]))
    if a.flights:
        write("px4_gazebo.csv", px4_gazebo(a.flights))
