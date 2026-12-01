"""Where is the information lost in a latent world model? Linear probes and command sensitivities.

For test windows of a set (data_advanced test_long by default), t being the last measured step:
  1. encoder: ridge probes from z_t = E(past) to each of the 9 current states s_t, and to each per-flight aircraft
     factor of the metadata (mass, inertias, motor, CG, servo time constant, aerodynamic groups: privileged_params);
  2. rollout: ridge probes from the predicted latent zhat_{t+k} (k = 1, 5, 10, 20 steps) to the TRUE state s_{t+k},
     next to the same probe from the encoder latent of the true window ending at t+k (the JEPA target: what the
     latent could hold), the R^2 of the model's own head (MLP decoder; the physics head also reads s_t and the
     commands directly) and a linear reference without any model: ridge from (s_t, commands in (t, t+k]) to s_{t+k};
  3. commands: finite-difference sensitivity of zhat_{t+k} to each command channel offset by +-delta over the whole
     horizon (offsets of command_response.py): RMS over the latent dimensions of |dz/du| / (std of zhat_{t+k} across
     windows), per 1 deg of surface or 0.1 of throttle, median over windows; the same for the predicted states.
     The JEPA target E(true window at t+k) cannot be perturbed, so its dependence on the commands is measured by
     regression: share of its variance explained by ridge from (z_t, commands in (t, t+k]) minus that from z_t alone
     (and the same for zhat_{t+k}, to compare what the predictor uses with what the target contains).
Ridge: closed form (numpy), features standardized on the fitting half, fitted on the windows of half of the flights and
scored (R^2) on those of the other half: split by flight. Latent targets (part 3) pool their dimensions (1 - total
squared error / total variance). mlp_direct runs have no latent: only their head R^2 and state sensitivities.
CPU only. Writes <model_dir>/probe_information<tag>.json and prints a compact table.

Usage: python scripts/probe_information.py --data-dir data/data_advanced --config configs/data_advanced.yaml \
           --models runs/a0_advh_s0 runs/jepa_advh_s0 runs/jepapi_advh_s0 runs/jepaphys_advh_s0 runs/mlp_advh_s0
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wingjepa.data.windows import (N_CTRL, N_STATE, STATE, aircraft_params, features, load_set,  # noqa: E402
                                   privileged_params)
from wingjepa.eval.io import DT, load_model, starts  # noqa: E402

KS = [1, 5, 10, 20]                                                  # probe horizons (steps of 0.05 s)
# channel -> (index among the commands, offset, display unit of the command), as in command_response.py
CHANNELS = {"elevator": (0, np.deg2rad(2.0), np.deg2rad(1.0)), "aileron": (1, np.deg2rad(2.0), np.deg2rad(1.0)),
            "rudder": (2, np.deg2rad(2.0), np.deg2rad(1.0)), "throttle": (3, 0.05, 0.1)}


def r2(Y, P):
    """R^2 of the predictions P for each column of Y (N, M), NaN for a constant column, and pooled over the columns
    (share of the total variance explained)."""
    sse, sst = ((Y - P) ** 2).sum(0), ((Y - Y.mean(0)) ** 2).sum(0)
    ok = Y.std(0) > 1e-8 * (np.abs(Y).mean(0) + 1e-12)
    per = np.where(ok, 1 - sse / np.where(ok, sst, 1.0), np.nan)
    return per, float(1 - sse[ok].sum() / sst[ok].sum()) if ok.any() else float("nan")


def ridge_r2(X, Y, fit, lam):
    """Ridge X (N, F) -> Y (N, M), closed form, fitted on the rows `fit`, scored on the others (r2)."""
    X, Y = X.reshape(len(X), -1).astype(np.float64), Y.reshape(len(Y), -1).astype(np.float64)
    mu, sd, ym = X[fit].mean(0), X[fit].std(0) + 1e-8, Y[fit].mean(0)
    A = (X[fit] - mu) / sd
    W = np.linalg.solve(A.T @ A + lam * len(A) * np.eye(A.shape[1]), A.T @ (Y[fit] - ym))
    return r2(Y[~fit], (X[~fit] - mu) / sd @ W + ym)


@torch.no_grad()
def run(model, norm, seq, H, ac, batch=512):
    """seq (N, H+L, 16) unnormalized -> z_t (N, D), zhat_{t+1..t+L} (N, L, D), predicted states (N, L, 9)
    unnormalized. Future wind held at its last estimate, as in use. Latents are None for mlp_direct."""
    lat, z0s, zss, ss = getattr(model, "latent", True), [], [], []
    for i in range(0, len(seq), batch):
        s = torch.from_numpy(norm(seq[i:i + batch]))
        a = None if ac is None else torch.from_numpy(ac[i:i + batch])
        if lat:
            z0, zs, U = model.latents(s, H, True, a)
            z0s.append(z0.numpy())
            zss.append(zs.numpy())
            ss.append(model.head_states(z0, zs, U, s, H, a)[0].numpy())
        else:
            ss.append(model.predict_states(s, H, True, a)[0].numpy())
    S = norm.state_inverse(np.concatenate(ss))
    return (np.concatenate(z0s), np.concatenate(zss), S) if lat else (None, None, S)


@torch.no_grad()
def encode_true(model, norm, seq, H, ac, k, batch=512):
    """Encoder latent of the TRUE window of H steps ending at t+k (N, D): the JEPA target of step k
    (WorldModel.target_latents); an asymmetric (--target-priv) run gets its context encoder here, not its target one."""
    out = []
    for i in range(0, len(seq), batch):
        s = torch.from_numpy(norm(seq[i:i + batch, k:k + H]))
        out.append(model.encode(s, None if ac is None else torch.from_numpy(ac[i:i + batch])).numpy())
    return np.concatenate(out)


def sensitivity(base, up, dn, dlt, unit):
    """(N, L, M) arrays -> (L,): median over windows of the RMS over the M dimensions of |dx/du| per display unit of
    the command, each dimension divided by its spread (std across windows) in the unperturbed rollout."""
    d = (up - dn) / (2 * dlt) * unit / (base.std(0) + 1e-8)
    return np.median(np.sqrt((d ** 2).mean(-1)), 0)


named = lambda v, names: {n: float(x) for n, x in zip(names, v)}
avg = lambda dct: float(np.nanmean(list(dct.values())))


def show(d, res):
    """Compact table of one model."""
    print(f"\n== {Path(d).name} ({res['mode']}, head {res['head']})")
    if "encoder" in res:
        e = res["encoder"]
        print("  z_t -> s_t      " + " ".join(f"{k} {v:.2f}" for k, v in e["state"].items())
              + f"  | mean {avg(e['state']):.2f}")
        print("  z_t -> factors  " + " ".join(f"{k.replace('aero_scale_', 'a_')} {v:.2f}"
                                             for k, v in e["factors"].items()))
    # R^2 columns: mean over the 9 states of s_{t+k}; sensitivities: elevator/aileron/rudder/throttle
    print("   k   zhat  E(true)  head  lin.ref |  latent sens e/a/r/t  |   state sens e/a/r/t  "
          "| cmd gain: target  zhat")
    for k in KS:
        r, cm = res["rollout"][str(k)], res["command"][str(k)]
        cell = lambda key: f"{avg(r[key]):5.2f}" if key in r else "    -"
        sens = lambda key: "/".join(f"{v:.2f}" for v in cm[key].values()) if key in cm else "-"
        gain = lambda key: f"{cm[key]['gain']:+6.3f}" if key in cm else "     -"
        print(f"  {k:2d}  {cell('zhat')}  {cell('target')}  {cell('head')}  {cell('linear_ref')}  | "
              f"{sens('latent_sens'):>21s} | {sens('state_sens'):>21s} |         {gain('target_cmd_share')}  "
              f"{gain('pred_cmd_share')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--config", default="configs/data_advanced.yaml",
                    help="data config: unused here (no re-simulation), kept for the command_response.py command line")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--set", default="test_long")
    ap.add_argument("--max-windows", type=int, default=4000)
    ap.add_argument("--stride-s", type=float, default=1.0, help="spacing of the window starts within a flight")
    ap.add_argument("--ridge", type=float, default=1e-3, help="ridge penalty per window, on standardized features")
    ap.add_argument("--seed", type=int, default=0, help="window draw and flight split")
    ap.add_argument("--tag", default="")
    ap.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    data, ch, meta = load_set(a.data_dir, a.set)
    X, alive, _ = features(data, ch)
    del data
    P = aircraft_params(meta)
    F, fnames = privileged_params(meta)                 # every per-flight factor (simulator ground truth)
    models = [(d, *load_model(d)) for d in a.models]
    Hm, L = max(c["H"] for _, _, c, _ in models), max(KS)
    rng = np.random.default_rng(a.seed)
    st = starts(alive, Hm, L, max(1, int(round(a.stride_s / DT))))
    if len(st) > a.max_windows:
        st = st[np.sort(rng.choice(len(st), a.max_windows, replace=False))]
    f = st[:, 0]
    seq = X[f[:, None], st[:, 1:2] + np.arange(Hm + L)].astype(np.float32)
    flights = np.unique(f)
    fit = np.isin(f, rng.permutation(flights)[:len(flights) // 2])           # split by flight
    print(f"{len(st)} windows from {len(flights)} flights: {fit.sum()} to fit the probes, {(~fit).sum()} to score "
          f"them; factors: {', '.join(fnames)}")

    for d, model, mc, norm in models:
        H, lat = mc["H"], getattr(model, "latent", True)
        acp = P[f] if (mc.get("aircraft_input") or mc.get("head") == "physics") else None
        sq = seq[:, Hm - H:]
        s_t, s_fut = sq[:, H - 1, :N_STATE], sq[:, H:H + L, :N_STATE]          # s_{t+k} = s_fut[:, k - 1]
        cmd = sq[:, H - 1:H - 1 + L, N_STATE:N_STATE + N_CTRL]                 # command j applied from t+j to t+j+1
        z0, zs, S = run(model, norm, sq, H, acp)
        res = dict(mode=mc.get("mode"), head=mc.get("head"), n_windows=len(st), n_flights=len(flights),
                   n_fit=int(fit.sum()), ridge=a.ridge, ks=KS, rollout={}, command={})
        if lat:
            res["encoder"] = dict(state=named(ridge_r2(z0, s_t, fit, a.ridge)[0], STATE),
                                  factors=named(ridge_r2(z0, F[f], fit, a.ridge)[0], fnames))
        sens = {}                                     # channel -> (state sensitivity (L,), latent sensitivity (L,))
        for name, (c, dlt, unit) in CHANNELS.items():
            up, dn = sq.copy(), sq.copy()
            up[:, H - 1:H + L - 1, N_STATE + c] += dlt                       # commands offset over the horizon
            dn[:, H - 1:H + L - 1, N_STATE + c] -= dlt
            (_, zu, Su), (_, zd, Sd) = run(model, norm, up, H, acp), run(model, norm, dn, H, acp)
            sens[name] = (sensitivity(S, Su, Sd, dlt, unit), sensitivity(zs, zu, zd, dlt, unit) if lat else None)
        for k in KS:
            truth, ck = s_fut[:, k - 1], cmd[:, :k]
            r = dict(head=named(r2(truth[~fit].astype(np.float64), S[~fit, k - 1])[0], STATE),
                     linear_ref=named(ridge_r2(np.c_[s_t, ck.reshape(len(sq), -1)], truth, fit, a.ridge)[0], STATE))
            cm = dict(state_sens={n: float(v[0][k - 1]) for n, v in sens.items()})
            if lat:
                zt, zh = encode_true(model, norm, sq, H, acp, k), zs[:, k - 1]
                r["zhat"] = named(ridge_r2(zh, truth, fit, a.ridge)[0], STATE)
                r["target"] = named(ridge_r2(zt, truth, fit, a.ridge)[0], STATE)
                cm["latent_sens"] = {n: float(v[1][k - 1]) for n, v in sens.items()}
                # share of the variance of the target (or predicted) latent that only the commands explain
                for key, Z in (("target_cmd_share", zt), ("pred_cmd_share", zh)):
                    base = ridge_r2(z0, Z, fit, a.ridge)[1]
                    full = ridge_r2(np.c_[z0, ck.reshape(len(sq), -1)], Z, fit, a.ridge)[1]
                    cm[key] = dict(z_t=base, z_t_cmd=full, gain=full - base)
            res["rollout"][str(k)], res["command"][str(k)] = r, cm
        show(d, res)
        json.dump(res, open(Path(d) / f"probe_information{a.tag}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
