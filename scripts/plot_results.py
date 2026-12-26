"""What predicts that a model can fly: its prediction error or its response to the commands?

36 model variants, three training seeds each, on the extreme aircraft (parameters outside the training range):
  pos_3s_m          position error after a 3 s rollout (scripts/eval_skyjepa.py)
  elevator_pct      predicted effect of a 2 deg elevator offset on the pitch rate after 0.5 s, in % of the true effect
  throttle_pct      same for a 0.05 throttle offset and the airspeed (scripts/command_response.py)
  response_pct      the smaller of the two, taken per seed
  kept_pct          share of 100 aircraft still in flight after 60 s of MPPI (scripts/closed_loop.py)
Each value is the mean over the seeds; *_std is the sample standard deviation.

  python scripts/plot_results.py --collect runs    # runs/<variant>_s<seed>/, runs/closed_loop/ -> results/variants.csv
  python scripts/plot_results.py                   # results/variants.csv -> docs/figures/command_response.png
"""
import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GROUP = "avions_de_test"  # key of the extreme aircraft in the evaluation files
SEEDS = (0, 1, 2)
# run name (without _advh_s<seed>) -> (group, description)
VARIANTS = {
    "mlp": ("mlp", "MLP"),
    "mlpT1": ("mlp", "MLP, one-step training"),
    "mlps20k": ("mlp", "MLP, 20k training steps"),
    "mlp25pc": ("mlp", "MLP, 25% of the data"),
    "mlp50pc": ("mlp", "MLP, 50% of the data"),
    "a0": ("predictive", "Predictive + MLP head"),
    "pred": ("predictive", "Predictive + MLP head, one-step training"),
    "a0T10": ("predictive", "Predictive + MLP head, 10-step training"),
    "a0s20k": ("predictive", "Predictive + MLP head, 20k training steps"),
    "a0T10s20k": ("predictive", "Predictive + MLP head, 10-step training, 20k training steps"),
    "a025pc": ("predictive", "Predictive + MLP head, 25% of the data"),
    "a050pc": ("predictive", "Predictive + MLP head, 50% of the data"),
    "a0n": ("predictive", "Predictive + MLP head, trained with input noise"),
    "jepa": ("jepa", "JEPA + MLP head"),
    "jepaT1": ("jepa", "JEPA + MLP head, one-step training"),
    "jepaT10": ("jepa", "JEPA + MLP head, 10-step training"),
    "jepaL": ("jepa", "JEPA + MLP head, 44k training steps"),
    "jepa25pc": ("jepa", "JEPA + MLP head, 25% of the data"),
    "jepa50pc": ("jepa", "JEPA + MLP head, 50% of the data"),
    "jepan": ("jepa", "JEPA + MLP head, trained with input noise"),
    "jepanosig": ("jepa", "JEPA + MLP head, without SIGReg"),
    "jepatw2": ("jepa", "JEPA + MLP head, short targets"),
    "jepainv": ("jepa", "JEPA + MLP head, inverse-dynamics loss, weight 1"),
    "jepainv01": ("jepa", "JEPA + MLP head, inverse-dynamics loss, weight 0.1"),
    "jepahyb1": ("jepa", "JEPA + MLP head, added state loss, weight 1"),
    "jepahyb01": ("jepa", "JEPA + MLP head, added state loss, weight 0.1"),
    "jepaaff": ("jepa", "JEPA + MLP head, control-affine predictor"),
    "jepamlpu": ("jepa", "JEPA, head reads latent and commands"),
    "jepreszs": ("jepa", "JEPA, residual head reads latent and state"),
    "jepreszu": ("jepa", "JEPA, residual head reads latent and commands"),
    "jepapi": ("state_command", "WingJEPA (JEPA + physics head)"),
    "jepapiL": ("state_command", "WingJEPA, latent trained for 44k steps"),
    "jepaphys": ("state_command", "WingJEPA, latent trained through the physics head"),
    "jepainvpi": ("state_command", "WingJEPA, inverse-dynamics loss"),
    "jeparesid": ("state_command", "JEPA, residual head reads latent, state and commands"),
    "jepressu": ("state_command", "State-command head"),
}
VALUES = ["pos_3s_m", "elevator_pct", "throttle_pct", "response_pct", "kept_pct"]
GROUPS = {  # legend, colour, marker
    "mlp": ("MLP on the state", "#2a78d6", "o"),
    "predictive": ("Predictive latent, MLP head", "#eb6834", "s"),
    "jepa": ("JEPA latent, other heads", "#8e44ad", "^"),
    "state_command": ("Head reads state and commands", "#1a9a6c", "D"),
}
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"


def run_name(variant):
    m = re.match(r"(.+?)(25pc|50pc)$", variant)
    return f"{m[1]}_advh{m[2]}" if m else f"{variant}_advh"


def collect(runs, out):
    runs, kept = Path(runs), {}
    for f in sorted((runs / "closed_loop").glob("advh_*_s*.json")):
        if "_traces" in f.name:
            continue
        for tag, g in json.load(open(f)).items():
            if tag != "args" and isinstance(g, dict) and GROUP in g:
                kept[tag.split("/")[-1]] = 100 * g[GROUP]["survival"]
    rows = []
    for variant, (group, label) in VARIANTS.items():
        v = []
        for s in SEEDS:
            run = f"{run_name(variant)}_s{s}"
            pos = json.load(open(runs / run / "eval_skyjepa_test_long.json"))[GROUP]["position_rmse_m"][59]
            r = json.load(open(runs / run / "command_response.json"))[GROUP]
            q, V = r["elevator"]["q"]["0.5"], r["throttle"]["Va"]["0.5"]
            q, V = 100 * q["model"] / q["true"], 100 * V["model"] / V["true"]
            v.append([pos, q, V, min(q, V), kept[run]])
        v = np.array(v)
        rows.append([variant, group, label, len(v)]
                    + [f"{x:.2f}" for ms in zip(v.mean(0), v.std(0, ddof=1)) for x in ms])
    with open(out, "w", newline="", encoding="utf8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["variant", "group", "description", "seeds"] + [c for k in VALUES for c in (k, k + "_std")])
        w.writerows(rows)
    print(f"{len(rows)} variants -> {out}")


def spearman(x, y):
    """Spearman rank correlation, with average ranks for ties."""
    def rank(v):
        _, k, n = np.unique(v, return_inverse=True, return_counts=True)
        return (np.cumsum(n) - (n - 1) / 2)[k]
    return np.corrcoef(rank(x), rank(y))[0, 1]


def plot(csv_path, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = {r["variant"]: r for r in csv.DictReader(open(csv_path, encoding="utf8"))}
    col = {k: np.array([float(r[k]) for r in rows.values()]) for k in VALUES}
    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 11, "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.76, bottom=0.125, wspace=0.07)
    # named points: label position (data units) in each panel
    names = {"mlp": ("MLP", (1.1, 83), (104.5, 86)), "jepapi": ("WingJEPA", (8.4, 88), (66, 78)),
             "a0": ("Predictive +\nMLP head", (0.35, 67), (93, 70)),
             "jepa": ("JEPA +\nMLP head", (2.2, 17), (-1, 23)),
             "jepamlpu": ("head reads the commands\nbut not the state", None, (58, 15))}
    panels = [("pos_3s_m", "Prediction error", "position error after 3 s (m)", (0, 17)),
              ("response_pct", "Command response", "predicted effect of the commands (% of the true effect)",
               (-4, 119))]
    for j, (ax, (key, title, xlab, xlim)) in enumerate(zip(axes, panels)):
        for g, (_, c, mk) in GROUPS.items():
            m = [r["group"] == g for r in rows.values()]
            ax.scatter(col[key][m], col["kept_pct"][m], s=74, color=c, marker=mk, edgecolor="white", lw=1.0, alpha=0.9,
                       zorder=3, clip_on=False)
        for k, (text, *pos) in names.items():
            if pos[j] is None:
                continue
            r, c = rows[k], GROUPS[rows[k]["group"]]
            xy = (float(r[key]), float(r["kept_pct"]))
            ax.annotate(text, xy, pos[j], color=INK, fontsize=10.5, linespacing=1.05, zorder=5,
                        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8, shrinkA=1, shrinkB=5))
        rho = spearman(col[key], col["kept_pct"])
        J = np.array([k.startswith("jep") for k in rows])
        print(f"{key}: Spearman rank correlation with kept_pct {rho:.2f} ({len(rows)} variants), "
              f"{spearman(col[key][J], col['kept_pct'][J]):.2f} ({J.sum()} JEPA variants)")
        ax.set_title(f"{title}: rank correlation {rho:.2f}".replace("-", "\N{MINUS SIGN}"), loc="left", color=INK,
                     fontsize=12, pad=9)
        ax.set(xlabel=xlab, xlim=xlim, ylim=(-4, 104), yticks=range(0, 101, 25))
        ax.grid(color=GRID, lw=0.8, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    axes[0].set_ylabel("extreme aircraft kept in flight (%)")
    fig.text(0.07, 0.945, "Flying follows the predicted effect of the commands, not the 3 s error", fontsize=15,
             weight="bold", color=INK)
    H = [plt.Line2D([], [], ls="", marker=mk, color=c, mec="white", ms=9, label=lab) for lab, c, mk in GROUPS.values()]
    fig.legend(handles=H, loc="upper left", bbox_to_anchor=(0.06, 0.93), ncol=4, frameon=False, fontsize=10.5,
               handletextpad=0.1, columnspacing=1.2)
    fig.savefig(out, dpi=170)
    print("written", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--collect", default=None, help="runs directory to read the evaluations from")
    ap.add_argument("--csv", default=str(ROOT / "results" / "variants.csv"))
    ap.add_argument("--out", default=str(ROOT / "docs" / "figures" / "command_response.png"))
    a = ap.parse_args()
    if a.collect:
        collect(a.collect, a.csv)
    else:
        plot(a.csv, a.out)


if __name__ == "__main__":
    main()
