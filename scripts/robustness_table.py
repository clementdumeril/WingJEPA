"""Tables of the robustness search (cluster/launch_robustness.sh): survival and tracking error per model and condition.

Closed loop: reads runs/closed_loop/robust_<cond>_s<seed>[_ctrl].json (one per condition and training seed, written by
scripts/closed_loop.py), aircraft group --group (default: the extreme aircraft). Per model (run name without _s<seed>)
and condition: survival % at the end of the flight, RMS altitude / airspeed / bank tracking errors and their mean in
units of the clean TECS errors ("track"), each as mean +- std over the training seeds (n = number of seeds; TECS has no
training seed, n = 1). The tracking errors are measured on the flying part of each flight only: a model that loses
its aircraft early can show a small error; read them together with the survival. "start" is the fraction of aircraft
still flying when the controller takes over (the TECS warm-up sees the same noise and wind), so survival <= start.
Checks that every file of a condition used the same flight settings (aircraft, seed, noise, wind).

Open loop (--open-loop): reads runs/*_s<seed>/eval_skyjepa_<set>_robust.json (eval_skyjepa.py --tag _robust) and prints
the median normalized 1 s state error per noise kind and level, mean +- std over seeds.

Usage: python scripts/robustness_table.py [--dir runs/closed_loop] [--group avions_de_test] [--open-loop]
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

FILE = re.compile(r"^robust_(?P<cond>.+?)_s(?P<seed>\d+)(?P<ctrl>_ctrl|_nt|_in)?\.json$")
RUN = re.compile(r"^(?P<model>.+)_s(?P<seed>\d+)$")
FAMILY_ORDER = ("clean", "gauss", "colored", "turb", "gust")
ORDER = ("tecs", "mlp_advh", "mlpac_advh", "mlpn_advh", "a0_advh", "jepa_advh", "jepapi_advh", "jepaphys_advh", "cdirect_advh",
         "a0pi_advh", "mlp_advnt", "a0_advnt", "jepa_advnt", "jepapi_advnt", "a0n_advh", "jepan_advh")
SAME = ("n_train", "n_test", "seed", "duration", "noise", "noise_kind", "noise_rho", "turbulence", "gust", "samples",
        "horizon", "lam", "sigma", "smooth", "w_du", "noise_std_from", "config")


def cond_key(c):
    """Sort key: family, then level."""
    fam = next((i for i, f in enumerate(FAMILY_ORDER) if c.startswith(f)), len(FAMILY_ORDER))
    num = re.findall(r"[\d.]+", c)
    lvl = {"light": 1, "moderate": 2, "severe": 3}.get(c.split("-")[-1], float(num[-1]) if num else 0.0)
    return fam, lvl, c


def model_key(m):
    return (ORDER.index(m) if m in ORDER else len(ORDER), m)


def ms(x, fmt="{:.1f}"):
    x = [v for v in x if v is not None and np.isfinite(v)]
    if not x:
        return "-"
    s = fmt.format(np.mean(x))
    return s + (" +- " + fmt.format(np.std(x)) if len(x) > 1 else "")


def closed_loop(d, group):
    files = sorted(Path(d).glob("robust_*.json"))
    if not files:
        print(f"no robust_*.json in {d}")
        return
    data = defaultdict(lambda: defaultdict(list))        # cond -> model -> list of per-seed metric dicts
    args_of = defaultdict(dict)
    for f in files:
        m = FILE.match(f.name)
        if not m:
            continue
        r = json.load(open(f))
        a = r.get("args", {})
        ref = args_of[m["cond"]]
        if ref:
            diff = [k for k in SAME if a.get(k) != ref["args"].get(k)]
            if diff:
                print(f"WARNING {f.name}: flight settings differ from {ref['file']} on {', '.join(diff)}")
        else:
            args_of[m["cond"]] = dict(args=a, file=f.name)
        for c, v in r.items():
            if c == "args" or not isinstance(v, dict) or group not in v:
                continue
            name = Path(c).name
            rm = RUN.match(name)
            data[m["cond"]][rm["model"] if rm else name].append(v[group])
    conds = sorted(data, key=cond_key)
    # tracking errors in units of the clean TECS errors (one scale per quantity), so the three can be averaged
    tecs = data.get("clean", {}).get("tecs")
    scale = {k: tecs[0][k] for k in ("rms_h_m", "rms_V_ms", "rms_phi_deg")} if tecs else None
    models = sorted({mo for c in conds for mo in data[c]}, key=model_key)

    print(f"\n=== closed loop, group {group}: survival % (mean +- std over seeds, n seeds)")
    w = max(len(c) for c in conds) + 2
    print("model".ljust(16) + "".join(c.rjust(max(w, 14)) for c in conds))
    for mo in models:
        row = [ms([100 * x["survival"] for x in data[c].get(mo, [])], "{:.0f}") for c in conds]
        n = max(len(data[c].get(mo, [])) for c in conds)
        print(f"{mo} ({n})".ljust(16) + "".join(x.rjust(max(w, 14)) for x in row))

    for c in conds:
        a = args_of[c]["args"]
        n_ac = data[c][next(iter(data[c]))][0].get("n", "?")
        desc = ", ".join(f"{k} {a.get(k)}" for k in ("noise", "noise_kind", "turbulence", "gust") if k in a)
        print(f"\n--- {c}: {n_ac} aircraft ({desc})")
        print("model".ljust(16) + "survival %".rjust(13) + "start %".rjust(12) + "h (m)".rjust(14) + "V (m/s)".rjust(14)
              + "phi (deg)".rjust(14) + ("track (TECS=1)".rjust(16) if scale else ""))
        for mo in sorted(data[c], key=model_key):
            xs = data[c][mo]
            row = (f"{mo} ({len(xs)})".ljust(16) + ms([100 * x["survival"] for x in xs], "{:.0f}").rjust(13)
                   + ms([100 * x.get("alive_start", np.nan) for x in xs], "{:.0f}").rjust(12)
                   + ms([x["rms_h_m"] for x in xs], "{:.2f}").rjust(14) + ms([x["rms_V_ms"] for x in xs], "{:.2f}").rjust(14)
                   + ms([x["rms_phi_deg"] for x in xs], "{:.2f}").rjust(14))
            if scale:
                tr = [np.mean([x[k] / scale[k] for k in scale]) for x in xs]
                row += ms(tr, "{:.2f}").rjust(16)
            print(row)


def open_loop(runs_dir, set_name):
    files = sorted(Path(runs_dir).glob(f"*_s[0-9]*/eval_skyjepa_{set_name}_robust.json"))
    if not files:
        print(f"\nno {runs_dir}/*/eval_skyjepa_{set_name}_robust.json")
        return
    tab = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))   # (group, kind) -> model -> level -> values
    for f in files:
        rm = RUN.match(f.parent.name)
        mo = rm["model"] if rm else f.parent.name
        for g, v in json.load(open(f)).items():
            if not isinstance(v, dict):
                continue
            for key, levels in v.items():
                if key == "noise_realistic":                      # realistic sensors (sensors.py), x mult
                    for lv, st in v[key]["levels"].items():
                        tab[(g, "realistic")][mo][lv].append((st["state_norm_median"], st["position_m"].get("3")))
                elif key == "noise_robustness" or key.startswith("noise_robustness_"):
                    kind = key[len("noise_robustness_"):] or "gauss"
                    for lv, st in levels.items():
                        tab[(g, kind)][mo][lv].append(st["median"])
    for (g, kind) in sorted(tab):
        if kind == "realistic":
            continue
        t = tab[(g, kind)]
        lvls = sorted({lv for mo in t for lv in t[mo]}, key=float)
        print(f"\n=== open loop, {g}, {kind} noise: median normalized state error over 1 s (mean +- std over seeds)")
        print("model".ljust(16) + "".join(f"{lv}".rjust(16) for lv in lvls))
        for mo in sorted(t, key=model_key):
            n = max(len(t[mo][lv]) for lv in t[mo])
            print(f"{mo} ({n})".ljust(16) + "".join(ms(t[mo].get(lv, []), "{:.3f}").rjust(16) for lv in lvls))


def realistic(runs_dir, set_name):
    """Realistic sensor noise (eval_skyjepa --realistic-noise 1): white noise + offset of a small autopilot's
    sensors on the past states, at 0, 1, 2, 4 times the nominal level; truth clean."""
    tab = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))   # group -> model -> mult -> (state, pos 3 s)
    for f in sorted(Path(runs_dir).glob(f"*_s[0-9]*/eval_skyjepa_{set_name}_robust.json")):
        rm = RUN.match(f.parent.name)
        mo = rm["model"] if rm else f.parent.name
        for g, v in json.load(open(f)).items():
            if isinstance(v, dict) and "noise_realistic" in v:
                for lv, st in v["noise_realistic"]["levels"].items():
                    tab[g][mo][lv].append((st["state_norm_median"], st["position_m"].get("3")))
    for g in sorted(tab):
        t = tab[g]
        lvls = sorted({lv for mo in t for lv in t[mo]}, key=float)
        print(f"\n=== open loop, {g}, realistic sensors (x nominal): median normalized state error over 1 s | "
              f"position error at 3 s (m), mean +- std over seeds")
        print("model".ljust(16) + "".join(f"x{lv}".rjust(26) for lv in lvls))
        for mo in sorted(t, key=model_key):
            n = max(len(t[mo][lv]) for lv in t[mo])
            cells = [ms([x[0] for x in t[mo].get(lv, [])], "{:.3f}") + " | "
                     + ms([x[1] for x in t[mo].get(lv, [])], "{:.2f}") for lv in lvls]
            print(f"{mo} ({n})".ljust(16) + "".join(c.rjust(26) for c in cells))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="runs/closed_loop", help="directory of the robust_*.json files")
    ap.add_argument("--group", default="avions_de_test", choices=["avions_de_test", "avions_entrainement"])
    ap.add_argument("--open-loop", action="store_true", help="also the open-loop tables (eval_skyjepa --tag _robust)")
    ap.add_argument("--runs", default="runs", help="directory of the runs (open loop)")
    ap.add_argument("--set", default="test_long")
    ap.add_argument("--no-closed-loop", action="store_true", help="open-loop tables only")
    a = ap.parse_args()
    if not a.no_closed_loop:
        closed_loop(a.dir, a.group)
    if a.open_loop:
        open_loop(a.runs, a.set)
        realistic(a.runs, a.set)


if __name__ == "__main__":
    main()
