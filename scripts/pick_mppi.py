"""Picks the MPPI settings from a small tuning grid, to freeze them for every model of the closed-loop comparison.

Input:  outputs of scripts/closed_loop.py, one file per setting, all with the same controllers.
Output: a JSON file with the best setting (lam, sigma, smooth, w_du), read by closed_loop.py --params-from.
Score of a setting, averaged over its controllers and both aircraft groups: survival first, then the tracking cost
rms_h / 5 m + rms_V / 1 m/s + rms_phi / 5 deg. Tune on one flight seed and compare the models on another
(closed_loop.py --seed), so that the settings are not fitted to the test flights.

  python scripts/pick_mppi.py runs/closed_loop/tune/*.json --out runs/closed_loop/mppi_best.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wingjepa.eval import EXTREME, IN_RANGE  # noqa: E402

KEYS = ("lam", "sigma", "smooth", "w_du")


def score(res):
    """(mean survival, mean tracking cost) of a file of scripts/closed_loop.py, TECS excluded."""
    surv, cost = [], []
    for c, r in res.items():
        if c in ("args", "tecs"):
            continue
        for g in (IN_RANGE, EXTREME):
            m = r[g]
            surv.append(m["survival"])
            cost.append(m["rms_h_m"] / 5 + m["rms_V_ms"] + m["rms_phi_deg"] / 5)
    return float(np.mean(surv)), float(np.nanmean(cost)) if np.isfinite(cost).any() else float("inf")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", help="closed_loop.py outputs, one per setting")
    ap.add_argument("--out", required=True, help="JSON file to write")
    a = ap.parse_args()
    rows = []
    for f in a.files:
        res = json.load(open(f))
        s, c = score(res)
        rows.append((-s, c, f, {k: res["args"][k] for k in KEYS}))
        print(f"{Path(f).name:40s} survival {s:.3f}  cost {c:.3f}  {rows[-1][3]}")
    rows.sort(key=lambda r: (r[0], r[1]))
    best = rows[0]
    json.dump(dict(best[3], source=best[2], survival=-best[0], cost=best[1]), open(a.out, "w"), indent=1)
    print(f"best: {best[2]} -> {a.out}")


if __name__ == "__main__":
    main()
