"""Extra computations of wingjepa_sky: straightening of the predictive model and latent trajectories (PCA), and a
trajectory-distribution-quality (TDQ) score of the training sets, after SkyJEPA (arXiv 2606.23444v2, eqs. 35-38).

    python scripts/sky_extras.py straight <data_dir> <runs_dir>     (test_long shards)
    python scripts/sky_extras.py tdq <data_dir>                     (train shards)
Data: scripts/generate_flights.py --config configs/data_advanced.yaml (same seeds as the Savio data: the evaluation of
the stored models on the regenerated test set gives the stored errors to 4 decimals).
Outputs: runs/extras/straight.json, runs/extras/pca.npz, runs/extras/tdq.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
from wingjepa.data.windows import CONTROLS, N_CTRL, N_STATE, aircraft_params, features, load_set, split_mask  # noqa: E402

OUT = REPO / "runs" / "extras"
OUT.mkdir(parents=True, exist_ok=True)


def cosines(z):
    """Mean cosine of consecutive displacements of each trajectory (N, L, D) -> (N,)."""
    v = np.diff(z, axis=1)
    a, b = v[:, 1:], v[:, :-1]
    c = (a * b).sum(-1) / np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-8)
    return c.mean(1)


def straight(data_dir, runs):
    from wingjepa.eval.io import load_model, starts
    data, ch, meta = load_set(data_dir, "test_long")
    X, alive, _ = features(data, ch)
    P = aircraft_params(meta)
    raw = {k: data[:, :, ch.index(k)].astype(float) for k in ("north", "east", "h")}
    test = meta["is_test_aircraft"].astype(bool)
    rng = np.random.default_rng(0)                                  # same draws as scripts/eval_skyjepa.py
    res, H, L = {}, 11, 100
    keep = {}
    for g, gm in (("in", ~test), ("ext", test)):
        st = starts(alive & gm[:, None], H, L, 100)
        if len(st) > 2000:
            st = st[np.sort(rng.choice(len(st), 2000, replace=False))]
        f, s0 = st[:, 0], st[:, 1]
        seq = X[f[:, None], s0[:, None] + np.arange(H + L)]
        for r in ("mlpT1_advh", "mlp_advh", "a0_advh", "jepa_advh"):
            for s in range(3):
                m, cfg, norm = load_model(Path(runs) / f"{r}_s{s}")
                Z = []
                with torch.no_grad():
                    for i in range(0, len(seq), 500):
                        q = torch.from_numpy(norm(seq[i:i + 500]))
                        a = torch.from_numpy(P[f[i:i + 500]])
                        if getattr(m, "latent", True) and hasattr(m, "latents") and not r.startswith("mlp"):
                            z0, zs, _ = m.latents(q, H, True, a)
                            Z.append(torch.cat([z0[:, None], zs], 1).numpy())
                        else:                                       # representation = predicted normalized state
                            S = m.predict_states(q, H, True, a)[0]
                            Z.append(torch.cat([q[:, H - 1:H, :N_STATE], S], 1).numpy())
                Z = np.concatenate(Z)
                c = cosines(Z)
                res.setdefault(g, {}).setdefault(r, []).append(
                    dict(mean=float(c.mean()), q25=float(np.quantile(c, .25)), q75=float(np.quantile(c, .75)),
                         first_s=float(cosines(Z[:, :21]).mean())))
                if g == "in" and s == 0:
                    keep[r] = (Z, c)
        tr = norm(seq)[:, H - 1:, :N_STATE]
        c = cosines(tr)
        res[g]["true_states"] = [dict(mean=float(c.mean()), q25=float(np.quantile(c, .25)), q75=float(np.quantile(c, .75)))]
        if g == "in":
            # example: the rollout whose scores are closest to the medians of the three models (no hand picking)
            M = ("mlp_advh", "a0_advh", "jepa_advh")
            d = sum(((keep[r][1] - np.median(keep[r][1])) / keep[r][1].std()) ** 2 for r in M)
            i = int(np.argmin(d))
            idx = s0[i] + H - 1 + np.arange(L + 1)
            xyz = np.stack([raw[k][f[i], idx] for k in ("north", "east", "h")], -1)
            out = dict(index=i, flight=f[i], start=s0[i], xyz=xyz - xyz[0])
            for r in M:                                             # the PCA itself is made by the figure script (numpy only:
                out[f"z_{r}"], out[f"score_{r}"] = keep[r][0][i], keep[r][1][i]   # no LAPACK call next to torch)
            np.savez(OUT / "pca.npz", **out)
            print("example", i, {r: round(float(out[f"score_{r}"]), 2) for r in M})
    json.dump(res, open(OUT / "straight.json", "w"), indent=1)
    for g in res:
        for r, v in res[g].items():
            print(g, r, [round(x["mean"], 3) for x in v], [round(x.get("first_s", np.nan), 3) for x in v])


def tdq(data_dir):
    from sklearn.cluster import MiniBatchKMeans
    Ys, dYs, fl, eta, spl = [], [], [], [], []
    n0 = 0
    for p in sorted(Path(data_dir).glob("train_shard*.npz")):
        with np.load(p, allow_pickle=False) as z:
            ch = list(z["channels"])
            X, alive, _ = features(z["data"], ch)
            meta = {k: z[k] for k in z.files if k not in ("data", "channels")}
        y = X[:, :, :N_STATE + N_CTRL]
        ok = alive[:, 1:] & alive[:, :-1]
        f, k = np.nonzero(ok)
        Ys.append(y[f, k])
        dYs.append(y[f, k + 1] - y[f, k])
        fl.append((f + n0).astype(np.int32))
        names = [k for k in meta if k in ("mass", "Ixx", "Iyy", "Izz", "power_scale", "cg_shift", "servo_tau") or k.startswith("aero_scale_")]
        eta.append(np.stack([np.asarray(meta[k], float) for k in names], 1))
        spl.append(meta["split"])
        n0 += len(X)
    Y, dY, fl, eta, spl = (np.concatenate(v) for v in (Ys, dYs, fl, eta, spl))
    print("transitions", Y.shape, "parameters", names, eta.shape)
    zs = lambda A: ((A - A.mean(0)) / np.maximum(A.std(0), 1e-9)).astype(np.float32)
    tr = spl == "train"
    in_tr = tr[fl]
    Y, dY, fl = Y[in_tr], dY[in_tr], fl[in_tr]
    Yn, Gn, En = zs(Y), np.concatenate([zs(Y), zs(dY)], 1), zs(eta[tr])
    flights = np.flatnonzero(tr)
    pos = -np.ones(len(tr), int)
    pos[flights] = np.arange(len(flights))
    # nested subsets: same permutation as scripts/train_a.py --train-frac
    perm = np.random.default_rng(12345).permutation(flights)
    FR = {"1pc": .01, "10pc": .1, "25pc": .25, "50pc": .5, "100pc": 1.0}
    fit = np.random.default_rng(0).choice(len(Yn), min(400000, len(Yn)), replace=False)

    def score(lab, K, nmin):
        n = np.bincount(lab, minlength=K)
        q = n[n > 0] / n.sum()
        return float(-(q * np.log(q)).sum() / np.log(K)), float((n >= nmin).mean())

    res = {}
    for name, K, Ke, nmin, nmin_e in (("main", 1024, 128, 20, 5), ("K/4", 256, 32, 20, 5), ("Kx4", 4096, 512, 20, 5),
                                      ("nmin/4", 1024, 128, 5, 2), ("nminx5", 1024, 128, 100, 10)):
        key = (K, Ke)
        if key not in res.setdefault("_lab", {}):
            # one partition per feature space, fitted on the full training set and shared by every subset
            L = []
            for A, k in ((Yn, K), (Gn, K)):
                km = MiniBatchKMeans(k, batch_size=8192, n_init=3, max_iter=60, random_state=0).fit(A[fit])
                L.append(np.concatenate([km.predict(A[i:i + 200000]) for i in range(0, len(A), 200000)]))
            L.append(MiniBatchKMeans(Ke, batch_size=4096, n_init=10, random_state=0).fit(En).predict(En))
            res["_lab"][key] = L
        ly, lg, le = res["_lab"][key]
        out = {}
        for nm, fr in FR.items():
            sel = np.zeros(len(tr), bool)
            sel[perm[:max(20, int(round(fr * len(flights))))]] = True
            m = sel[fl]
            parts = [score(ly[m], K, nmin), score(lg[m], K, nmin), score(le[pos[np.flatnonzero(sel)]], Ke, nmin_e)]
            S = [a * b for a, b in parts]
            out[nm] = dict(flights=int(sel.sum()), transitions=int(m.sum()), S_cov=S[0], S_dyn=S[1], S_eta=S[2],
                           parts=parts, TDQ=float(3 / sum(1 / max(s, 1e-9) for s in S)))
        res[name] = dict(K=K, K_eta=Ke, n_min=nmin, n_min_eta=nmin_e, sets=out)
        print(name, {k: [round(v[q], 3) for q in ("S_cov", "S_dyn", "S_eta", "TDQ")] for k, v in out.items()}, flush=True)
    res.pop("_lab")
    json.dump(res, open(OUT / "tdq.json", "w"), indent=1)


if __name__ == "__main__":
    {"straight": straight, "tdq": tdq}[sys.argv[1]](*sys.argv[2:])
