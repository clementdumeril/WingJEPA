"""Closed-loop test: MPPI with each world model flies a batch of simulated aircraft, next to the TECS autopilot.

Every controller gets the same aircraft, wind, references and sensor noise (fixed seeds): --n-train aircraft with
parameters from the training ranges and --n-test aircraft outside them. A flight is trimmed, settles 10 s under TECS,
then tracks for --duration s an altitude, an airspeed and a bank angle that change every 10 s (--refs hold: constant
altitude and airspeed, wings level). There is no envelope protection: a flight that leaves the envelope is lost.

MPPI (model predictive path integral control), every 50 ms:
  - N candidate command sequences over --horizon steps = nominal sequence + smoothed Gaussian noise;
  - the model predicts the states of each one from the measured past;
  - cost: altitude, climb rate, airspeed, bank, sideslip, envelope penalties, command rate;
  - the new nominal is the softmax-weighted mean of the candidates; its first command is applied.
The physics head receives the true mass and inertias of the aircraft, as in training.

Sensor noise: --noise is the level s, --noise-kind the model (wingjepa/data/noise.py), the altitude has no noise:
  gauss      white, s * std of each state (training statistics of the first controller, or of --noise-std-from)
  bias       constant offset of standard deviation s * std per flight and state
  colored    AR(1), standard deviation s * std, coefficient --noise-rho per step
  dropout    s = probability that a measurement is lost; the last received value is held
  realistic  s times the sensor noise of wingjepa/data/sensors.py

Input:  a data config (aircraft, wind, limits) and run directories (config.json, model.pt).
Output: <out>.json, metrics per controller and aircraft group (alive_start: fraction still flying when the controller
        takes over), and <out>_traces.npz, the time series.

  python scripts/closed_loop.py --controllers tecs runs/mlp_advh_s0 runs/jepapi_advh_s0 --n-train 100 --n-test 100 \\
      --samples 512 --horizon 20 --out runs/closed_loop/clean.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_flights import make_aircraft  # noqa: E402
from wingjepa.data.noise import STEP_KINDS, SensorNoise  # noqa: E402
from wingjepa.data.windows import N_CTRL, N_FEAT, N_STATE  # noqa: E402
from wingjepa.eval.io import DT, EXTREME, IN_RANGE, load_model  # noqa: E402
from wingjepa.sim import common as sc  # noqa: E402
from wingjepa.sim.pilot import TECS, lateral  # noqa: E402
from wingjepa.sim.storm import Storm, radar_names  # noqa: E402
from wingjepa.sim.wind import Wind  # noqa: E402

LEVELS = ("none", "light", "moderate", "severe")


def references(rng, n, K, h0, V0, V_range, seg_s=10.0):
    """Piecewise-constant targets (n, K): altitude steps of +-25 m, airspeed in V_range, bank 0, +-20 or +-30 deg."""
    nseg = int(np.ceil(K * DT / seg_s))
    dh = rng.uniform(-25, 25, (n, nseg))
    dh[:, 0] = 0
    h_seg = h0[:, None] + np.cumsum(dh, 1)
    V_seg = rng.uniform(*V_range, (n, nseg))
    V_seg[:, 0] = V0
    phi_seg = rng.choice(np.deg2rad([0, 0, -20, 20, -30, 30]), (n, nseg))
    phi_seg[:, 0] = 0
    idx = np.minimum((np.arange(K) * DT // seg_s).astype(int), nseg - 1)
    return h_seg[:, idx], V_seg[:, idx], phi_seg[:, idx]


class Flights:
    """Batch of simulated aircraft, stepped at 20 Hz (RK4 at cfg sim.dt inside)."""

    def __init__(self, cfg, n_train, n_test, seed, duration, turbulence, gust, noise, std_state,
                 noise_kind="gauss", noise_rho=0.95, storm_prob=None, refs="steps"):
        self.cfg, sim = cfg, cfg["sim"]
        p = sc.load_config(cfg["aircraft"]["config"])
        self.p, self.lim = p, sim["limits"]
        rng = np.random.default_rng(seed)
        n = n_train + n_test
        self.n, self.is_test = n, np.r_[np.zeros(n_train, bool), np.ones(n_test, bool)]
        self.ac, ov = make_aircraft(rng, n, p, cfg["aircraft"].get("ranges"), self.is_test)
        # mass and inertias, in the order of windows.aircraft_params
        self.params = np.stack([ov["mass"], ov["Ixx"], ov["Iyy"], ov["Izz"], ov["Ixz"]], 1).astype(np.float32)
        V_range = cfg["closed_loop"]["V_range"]
        self.h0, self.V0 = rng.uniform(150, 300, n), rng.uniform(*V_range, n)
        psi0 = rng.uniform(-np.pi, np.pi, n)
        self.Y, self.cmd0, self.thr0, ok = self.ac.trim(self.V0, h=self.h0, psi=psi0)
        self.warm = int(round(sim["warmup_s"] / DT))
        self.K = int(round(duration / DT))
        self.h_ref, self.V_ref, self.phi_ref = references(rng, n, self.K, self.h0, self.V0, V_range)
        if refs == "hold":                  # the steps are drawn all the same: the aircraft and the wind do not change
            self.h_ref = np.repeat(self.h0[:, None], self.K, 1)
            self.V_ref = np.repeat(self.V0[:, None], self.K, 1)
            self.phi_ref = np.zeros((n, self.K))
        wcfg = dict(cfg["wind"], turbulence_probs={k: float(k == turbulence) for k in LEVELS},
                    gust_amplitude_max=float(gust))
        self.wind = Wind(np.random.default_rng(seed + 1), n, wcfg, sim["warmup_s"] + duration + 1)
        self.sensor = SensorNoise(noise_kind, noise, std_state, np.random.default_rng(seed + 2), noise_rho)
        self.sub = int(round(DT / sim["dt"]))
        self.dt_sim = sim["dt"]
        self.alive = ok.copy()
        self.turb = np.zeros((n, 3))
        self.wind_est = self.wind.steady.copy()
        self.t = 0.0
        self.h_prev = self.Y[:, sc.H].copy()
        self.thr = self.thr0.copy()
        # storm cells, placed ahead of where each aircraft ends the warm-up; storm_prob overrides the config's fraction
        self.storm = None
        if cfg.get("storm") and storm_prob != 0:
            st = dict(cfg["storm"], **({} if storm_prob is None else {"prob": float(storm_prob)}))
            t_rec = sim["warmup_s"]
            p_rec = self.Y[:, [sc.XN, sc.YE]] + (self.V0[:, None] * np.stack([np.cos(psi0), np.sin(psi0)], 1)
                                                + self.wind.steady[:, :2]) * t_rec
            self.storm = Storm(np.random.default_rng(seed + 4), n, st, p_rec, psi0, self.V0, self.wind.steady,
                               t_rec, duration)
        self.n_env = len(radar_names(cfg["storm"])) if self.storm is not None else 0

    def gust_body(self, Y, t):
        Cbn = np.swapaxes(sc.dcm_body_to_ned(Y[:, sc.PHI], Y[:, sc.TH], Y[:, sc.PSI]), 1, 2)
        gn = self.wind.gust(t)
        if self.storm is not None:
            gn = gn + self.storm.wind(Y[:, sc.XN], Y[:, sc.YE], Y[:, sc.H], t)
        return np.einsum("nij,nj->ni", Cbn, gn) + self.turb, gn

    def environment(self):
        """Radar image (n, n_env) seen now (noisy), storm vertical wind at the aircraft (n,) and activity (n,);
        empty arrays without storm."""
        if self.storm is None:
            z = np.zeros(self.n)
            return np.zeros((self.n, 0), np.float32), z, z
        Y, st = self.Y, self.storm
        north, east = Y[:, sc.XN], Y[:, sc.YE]
        return (st.radar(north, east, Y[:, sc.PSI], self.t), st.wind(north, east, Y[:, sc.H], self.t)[:, 2],
                st.activity(north, east, self.t))

    def measure(self):
        """True and measured (noisy) state features (n, 9), wind features (n, 3), altitude (n,)."""
        gb, _ = self.gust_body(self.Y, self.t)
        F = self.ac.forces(self.Y, self.thr, gb)
        Y, h = self.Y, self.Y[:, sc.H]
        hdot = (h - self.h_prev) / DT
        s = np.stack([F["Va"], F["alpha"], F["beta"], Y[:, sc.P], Y[:, sc.Q], Y[:, sc.R],
                      Y[:, sc.PHI], Y[:, sc.TH], hdot], 1)
        psi = Y[:, sc.PSI]
        we = self.wind_est
        w = np.stack([we[:, 0] * np.cos(psi) + we[:, 1] * np.sin(psi),
                      -we[:, 0] * np.sin(psi) + we[:, 1] * np.cos(psi), we[:, 2]], 1)
        s_meas = self.sensor(s)
        return s, s_meas, w, h.copy()

    def step(self, cmd, thr):
        """Apply (cmd (n, 3) rad, thr (n,)) for 50 ms; envelope exits freeze the flight."""
        lim = self.lim
        cmd = np.clip(cmd, self.p["act_min"], self.p["act_max"])
        thr = np.clip(thr, 0.0, 1.0)
        self.h_prev = self.Y[:, sc.H].copy()
        self.thr = thr
        for _ in range(self.sub):
            extra = None
            if self.storm is not None:
                extra = self.storm.turbulence_w20(self.Y[:, sc.XN], self.Y[:, sc.YE], self.t)
            self.turb = self.wind.step_turbulence(
                self.ac.forces(self.Y, thr, self.gust_body(self.Y, self.t)[0])["Va"], self.Y[:, sc.H], self.dt_sim,
                extra)
            gb, gn = self.gust_body(self.Y, self.t)
            self.wind_est = self.wind.step_estimate(self.wind.steady + gn, self.dt_sim)
            Yn = self.ac.step(self.Y, cmd, thr, gb, self.wind.steady, self.dt_sim)
            with np.errstate(all="ignore"):
                vr = Yn[:, sc.U:sc.W + 1] - gb
                Va = np.linalg.norm(vr, axis=1)
                a = np.arctan2(vr[:, 2], vr[:, 0])
                b = np.arcsin(np.clip(vr[:, 1] / np.maximum(Va, 1e-3), -1, 1))
                bad = (~np.isfinite(Yn).all(1) | (Va < lim["Va_min"]) | (Va > lim["Va_max"])
                       | (a > np.deg2rad(lim["alpha_max_deg"])) | (a < np.deg2rad(lim["alpha_min_deg"]))
                       | (np.abs(b) > np.deg2rad(lim["beta_max_deg"]))
                       | (np.abs(Yn[:, sc.PHI]) > np.deg2rad(lim["phi_max_deg"]))
                       | (np.abs(Yn[:, sc.TH]) > np.deg2rad(lim["theta_max_deg"])) | (Yn[:, sc.H] < lim["h_min"]))
            self.alive &= ~bad
            self.Y = np.where(self.alive[:, None], Yn, self.Y)
            self.t += self.dt_sim
        return cmd, thr


class TecsController:
    """The data-generation autopilot (TECS + lateral pilot), on the measured states."""

    def __init__(self, fl, cfg):
        pil = cfg["pilot"]
        self.k_lat, self.g = pil["lateral"]["gains"], fl.p["g"]
        self.tecs = TECS(fl.n, pil["tecs"], thr_ff=fl.thr0, theta_ff=fl.Y[:, sc.TH], de_ff=fl.cmd0[:, 0], g=self.g)
        self.cmd0 = fl.cmd0
        self.alpha_f = None

    def __call__(self, s, h, h_ref, V_ref, phi_ref, hist=None, u_prev=None):
        Va, alpha, beta, p, q, r, phi, th, hdot = s.T
        Va = np.maximum(Va, 1.0)
        self.alpha_f = alpha.copy() if self.alpha_f is None else self.alpha_f + DT / (0.5 + DT) * (alpha - self.alpha_f)
        gamma = np.arcsin(np.clip(hdot / Va, -1, 1))
        psidot = self.g * np.tan(np.clip(phi, -1.3, 1.3)) / Va
        q_ref, r_ref = psidot * np.cos(th) * np.sin(phi), psidot * np.cos(th) * np.cos(phi)
        no = np.zeros(len(Va), bool)
        de, thr = self.tecs(Va, self.alpha_f, gamma, th, q, q_ref, h, h_ref, V_ref, no, no, DT)
        da, dr = lateral(phi_ref, phi, p, r, r_ref, beta, self.k_lat, self.cmd0[:, 1], self.cmd0[:, 2])
        return np.stack([de, da, dr], 1), thr


class MPPIController:
    """MPPI with the world model of a run directory. Batch: n aircraft x N candidates."""

    def __init__(self, run_dir, fl, a, dev):
        self.model, cfg, norm = load_model(run_dir)
        self.model.to(dev)
        self.H, self.dev = cfg["H"], dev
        if a.compile and dev.type == "cuda" and cfg.get("head") == "physics":
            try:
                self.model.decoder.compile_step()
            except Exception as e:                       # no compiler: slower, same result
                print(f"compile_step failed ({e}), running uncompiled", flush=True)
        self.mean = torch.tensor(norm.mean, device=dev)
        self.std = torch.tensor(norm.std, device=dev)
        if int(cfg.get("n_env") or 0) and not fl.n_env:
            raise SystemExit(f"{run_dir} reads the radar: fly it with a storm config (configs/data_storm.yaml)")
        self.n, self.N, self.T = fl.n, a.samples, a.horizon
        self.chunk = a.chunk or fl.n                      # aircraft per forward pass (memory only, same noise)
        self.lo = torch.tensor(list(fl.p["act_min"]) + [0.0], device=dev, dtype=torch.float32)
        self.hi = torch.tensor(list(fl.p["act_max"]) + [1.0], device=dev, dtype=torch.float32)
        self.sigma = torch.tensor(a.sigma, device=dev, dtype=torch.float32)
        self.rho, self.lam, self.w_du = a.smooth, a.lam, a.w_du
        cl = fl.cfg["closed_loop"]                        # envelope penalties of the cost
        self.alpha_max, self.V_min = float(cl["alpha_max"]), float(cl["V_min"])
        self.ac = torch.from_numpy(fl.params).to(dev).repeat_interleave(self.N, 0)
        self.gen = torch.Generator(device=dev).manual_seed(a.seed + 3)
        u0 = np.c_[fl.cmd0, fl.thr0].astype(np.float32)
        self.U = torch.from_numpy(u0).to(dev)[:, None].repeat(1, self.T, 1)        # nominal (n, T, 4)

    def noise(self):
        """Exploration noise (n, N, T, 4), smoothed over the horizon."""
        n, N, T = self.n, self.N, self.T
        e = torch.randn(n, N, T, N_CTRL, device=self.dev, generator=self.gen)
        out = [e[:, :, 0]]
        c = (1 - self.rho ** 2) ** 0.5
        for k in range(1, T):                                         # AR(1): smooth, stationary variance
            out.append(self.rho * out[-1] + c * e[:, :, k])
        eps = torch.stack(out, 2) * self.sigma
        eps[:, 0] = 0                                                 # the nominal itself is a candidate
        return eps

    @torch.no_grad()
    def __call__(self, s, h, h_ref, V_ref, phi_ref, hist, u_prev):
        """hist (n, H, 16 [+ radar]) measured features (last row = now, its command slot overwritten here)."""
        Uc = torch.minimum(torch.maximum(self.U[:, None] + self.noise(), self.lo), self.hi)     # (n, N, T, 4)
        J = torch.cat([self.cost(Uc[c], self.ac[c.start * self.N:c.stop * self.N], h[c], h_ref[c], V_ref[c],
                                 phi_ref[c], hist[c], u_prev[c])
                       for c in (slice(i, min(i + self.chunk, self.n)) for i in range(0, self.n, self.chunk))])
        Jmin = J.min(1, keepdim=True).values
        temp = self.lam * (J.median(1, keepdim=True).values - Jmin) + 1e-8
        w = torch.softmax(-(J - Jmin) / temp, 1)                                                 # (n, N)
        Unew = (w[:, :, None, None] * Uc).sum(1)
        self.U = torch.cat([Unew[:, 1:], Unew[:, -1:]], 1)
        u = Unew[:, 0].cpu().numpy().astype(np.float64)
        return u[:, :3], u[:, 3]

    def cost(self, Uc, ac, h, h_ref, V_ref, phi_ref, hist, u_prev):
        """Cost (n, N) of the candidates Uc (n, N, T, 4) for n of the aircraft."""
        n, N, T, H, dev = len(Uc), self.N, self.T, self.H, self.dev
        past = torch.from_numpy(hist[:, -H:].astype(np.float32)).to(dev)
        seq = torch.zeros(n, N, H + T, past.shape[-1], device=dev)
        seq[:, :, :H] = past[:, None]
        seq[:, :, H:, N_STATE + N_CTRL:N_FEAT] = past[:, None, -1:, N_STATE + N_CTRL:N_FEAT]     # wind held
        seq[:, :, H - 1:H + T - 1, N_STATE:N_STATE + N_CTRL] = Uc
        seq[:, :, H + T - 1, N_STATE:N_STATE + N_CTRL] = Uc[:, :, -1]
        seq[:, :, :, :N_FEAT] = (seq[:, :, :, :N_FEAT] - self.mean) / self.std   # radar channels stay in [0, 1]
        seqn = seq.reshape(n * N, H + T, -1)
        S = self.model.predict_states(seqn, H, True, ac)[0] * self.std[:N_STATE] + self.mean[:N_STATE]
        Va, al, be, p, q, r, ph, th, hd = S.reshape(n, N, T, N_STATE).unbind(-1)

        def tt(x):
            return torch.as_tensor(np.asarray(x, np.float32), device=dev)[:, None, None]

        hp = tt(h) + torch.cumsum(hd, -1) * DT
        href, vref, pref = tt(h_ref), tt(V_ref), tt(phi_ref)
        hd_ref = torch.clamp(0.25 * (href - hp), -2.5, 2.5)
        relu = torch.relu
        J = (((hp - href).clamp(-15, 15) / 5) ** 2 + (hd - hd_ref) ** 2 + (Va - vref) ** 2
             + ((ph - pref) / 0.1) ** 2 + (be / 0.05) ** 2
             + 50 * (relu(al - self.alpha_max) / 0.02) ** 2 + 50 * relu(self.V_min - Va) ** 2
             + 50 * (relu(ph.abs() - 0.9) / 0.05) ** 2 + 50 * (relu(th.abs() - 0.6) / 0.05) ** 2).mean(-1)
        up = torch.from_numpy(u_prev.astype(np.float32)).to(dev)[:, None, None]
        dU = torch.diff(torch.cat([up.expand(-1, N, -1, -1), Uc], 2), dim=2) / self.sigma
        J = J + self.w_du * (dU ** 2).mean((-1, -2))
        return torch.nan_to_num(J, nan=1e9, posinf=1e9)


def run(name, a, cfg, std_state, H_hist, dev):
    """Fly the batch with one controller ("tecs" or a run directory) -> Flights, traces {name: (n, K)}, alive (n, K)."""
    fl = Flights(cfg, a.n_train, a.n_test, a.seed, a.duration, a.turbulence, a.gust, a.noise, std_state,
                 a.noise_kind, a.noise_rho, a.storm_prob, a.refs)
    warm_ctrl = TecsController(fl, cfg)
    ctrl = warm_ctrl if name == "tecs" else MPPIController(name, fl, a, dev)
    n, K = fl.n, fl.K
    hist = np.zeros((n, H_hist, N_FEAT + fl.n_env))
    u_prev = np.c_[fl.cmd0, fl.thr0]
    keys = ["h", "h_ref", "Va", "V_ref", "phi", "phi_ref", "alpha", "beta", "de", "da", "dr", "thr",
            "north", "east", "theta", "psi"] + (["storm_d", "storm_act"] if fl.storm is not None else [])
    tr = {k: np.full((n, K), np.nan, np.float32) for k in keys}
    alive_t = np.zeros((n, K), bool)
    t0 = time.time()
    for kk in range(fl.warm + K):
        k = kk - fl.warm
        s, s_meas, w, h = fl.measure()
        pose = fl.Y[:, [sc.XN, sc.YE, sc.TH, sc.PSI]].copy()             # for the flight animations
        radar, storm_d, storm_act = fl.environment()
        hist = np.roll(hist, -1, 1)
        hist[:, -1, :N_STATE], hist[:, -1, N_STATE + N_CTRL:N_FEAT], hist[:, -1, N_FEAT:] = s_meas, w, radar
        hist[:, -1, N_STATE:N_STATE + N_CTRL] = u_prev                       # placeholder until chosen
        if k < 0:
            refs = (fl.h0, fl.V0, np.zeros(n))
            cmd, thr = warm_ctrl(s_meas, h, *refs)
        else:
            if k == 0:
                fl.alive_start = fl.alive.copy()                      # alive when the controller takes over
            refs = (fl.h_ref[:, k], fl.V_ref[:, k], fl.phi_ref[:, k])
            if name == "tecs":
                cmd, thr = ctrl(s_meas, h, *refs)
            else:
                cmd, thr = ctrl(s_meas, h, *refs, hist, u_prev)
        cmd, thr = fl.step(cmd, thr)
        u_prev = np.c_[cmd, thr]
        hist[:, -1, N_STATE:N_STATE + N_CTRL] = u_prev
        if k >= 0:
            vals = dict(h=h, h_ref=refs[0], Va=s[:, 0], V_ref=refs[1], phi=s[:, 6], phi_ref=refs[2], alpha=s[:, 1],
                        beta=s[:, 2], de=cmd[:, 0], da=cmd[:, 1], dr=cmd[:, 2], thr=thr,
                        north=pose[:, 0], east=pose[:, 1], theta=pose[:, 2], psi=pose[:, 3],
                        storm_d=storm_d, storm_act=storm_act)
            for key in keys:
                tr[key][:, k] = vals[key]
            alive_t[:, k] = fl.alive
            if k % 200 == 0:
                print(f"  {name}: t = {k * DT:5.1f} s, alive {fl.alive.mean():.2f}, {time.time() - t0:.0f} s",
                      flush=True)
            if not fl.alive.any():                    # every flight lost: the rest stays NaN and not alive
                print(f"  {name}: all lost at t = {k * DT:.1f} s", flush=True)
                break
    return fl, tr, alive_t


def metrics(fl, tr, alive_t):
    """Survival and tracking errors of each aircraft group; the errors only count the time in flight."""
    out = {}
    for g, m in ((IN_RANGE, ~fl.is_test), (EXTREME, fl.is_test)):
        if not m.any():                                  # --n-train 0 or --n-test 0: group left out
            continue
        al = alive_t[m]

        def rms(x, y, scale=1.0):
            e = np.where(al, (tr[x][m] - tr[y][m]) * scale, np.nan)
            return float(np.nanmean(np.sqrt(np.nanmean(e ** 2, 1))))
        du = np.abs(np.diff(np.stack([tr[c][m] for c in ("de", "da", "dr", "thr")], -1), axis=1))
        out[g] = dict(n=int(m.sum()), survival=float(al[:, -1].mean()), time_alive_s=float(al.sum(1).mean() * DT),
                      rms_h_m=rms("h", "h_ref"), rms_V_ms=rms("Va", "V_ref"),
                      rms_phi_deg=rms("phi", "phi_ref", 180 / np.pi),
                      mean_abs_dcmd=float(np.nanmean(np.where(al[:, 1:, None], du, np.nan))),
                      alive_start=float(getattr(fl, "alive_start", fl.alive)[m].mean()))
        if "storm_d" in tr:               # altitude tracking inside the cells (storm vertical wind > 1 m/s) and outside
            cell = np.abs(tr["storm_d"][m]) > 1.0
            for nm, sel in (("cellule", cell), ("hors_cellule", ~cell)):
                e = np.where(al & sel, tr["h"][m] - tr["h_ref"][m], np.nan)
                with np.errstate(all="ignore"):
                    out[g][f"rms_h_m_{nm}"] = float(np.sqrt(np.nanmean(e ** 2)))
            out[g]["steps_in_cell"] = float((cell & al).sum() / max(al.sum(), 1))
            out[g]["min_h_margin_m"] = float(np.nanmin(np.where(al, tr["h"][m] - tr["h_ref"][m], np.nan)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--controllers", nargs="+", required=True, help="'tecs' and/or run directories")
    ap.add_argument("--config", default="configs/data_advanced.yaml", help="data config (aircraft, wind, limits)")
    ap.add_argument("--out", required=True, help="JSON file to write; the traces go next to it")
    ap.add_argument("--n-train", type=int, default=20, help="aircraft from the training ranges")
    ap.add_argument("--n-test", type=int, default=20, help="extreme aircraft")
    ap.add_argument("--duration", type=float, default=60.0, help="s, after the 10 s of settling")
    ap.add_argument("--seed", type=int, default=0, help="seed of the aircraft, wind, references and noise")
    ap.add_argument("--turbulence", default="none", choices=LEVELS, help="Dryden turbulence level")
    ap.add_argument("--gust", type=float, default=0.0, help="max gust amplitude per axis (m/s)")
    ap.add_argument("--noise", type=float, default=0.0,
                    help="sensor noise level, in std of each state (dropout: probability of a lost measurement)")
    ap.add_argument("--noise-kind", default="gauss", choices=STEP_KINDS,
                    help="sensor noise model (wingjepa/data/noise.py); realistic: --noise = multiple of nominal")
    ap.add_argument("--noise-rho", type=float, default=0.95, help="AR(1) coefficient per step of the colored noise")
    ap.add_argument("--storm-prob", type=float, default=None,
                    help="config with a storm section: fraction of flights with cells (default: the config's; 0: none)")
    ap.add_argument("--refs", default="steps", choices=("steps", "hold"),
                    help="targets: new altitude, airspeed and bank every 10 s (steps), or constant (hold)")
    ap.add_argument("--horizon", type=int, default=30, help="MPPI horizon (steps of 50 ms)")
    ap.add_argument("--samples", type=int, default=256, help="MPPI candidates per aircraft")
    ap.add_argument("--chunk", type=int, default=0,
                    help="aircraft per forward pass of the world model, to save GPU memory (0: all together)")
    ap.add_argument("--sigma", type=float, nargs=4, default=[0.04, 0.04, 0.03, 0.08],
                    help="exploration noise: elevator, aileron, rudder (rad), throttle")
    ap.add_argument("--smooth", type=float, default=0.8, help="AR(1) correlation of the noise between steps")
    ap.add_argument("--lam", type=float, default=0.1, help="temperature, relative to median - min cost")
    ap.add_argument("--w-du", type=float, default=0.05, help="weight of the command-rate cost")
    ap.add_argument("--noise-std-from", default=None, help="run whose training std sets the noise unit")
    ap.add_argument("--params-from", default=None, help="JSON of MPPI settings (scripts/pick_mppi.py)")
    ap.add_argument("--compile", type=int, default=1, help="1: compile the physics-head step on a GPU")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="cpu or cuda")
    a = ap.parse_args()
    if a.params_from:
        for k, v in json.load(open(a.params_from)).items():
            if k in ("lam", "sigma", "smooth", "w_du"):
                setattr(a, k, v)
        print(f"MPPI settings from {a.params_from}: lam {a.lam} sigma {a.sigma} smooth {a.smooth} w_du {a.w_du}",
              flush=True)
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    dev = torch.device(a.device)
    torch.set_grad_enabled(False)

    runs = [c for c in a.controllers if c != "tecs"]
    cfgs = [json.load(open(Path(r) / "config.json")) for r in runs]
    std_state = np.asarray(cfgs[0]["norm"]["std"][:N_STATE]) if cfgs else np.ones(N_STATE)
    if a.noise_std_from:
        std_state = np.asarray(json.load(open(Path(a.noise_std_from) / "config.json"))["norm"]["std"][:N_STATE])
    H_hist = max([c["H"] for c in cfgs] + [1])

    results, traces = dict(args=vars(a)), {}
    results["args"]["sensor_noise"] = SensorNoise(a.noise_kind, a.noise, std_state, None, a.noise_rho).describe()
    for c in a.controllers:
        t0 = time.time()
        print(f"== {c}", flush=True)
        fl, tr, alive_t = run(c, a, cfg, std_state, H_hist, dev)
        results[c] = metrics(fl, tr, alive_t)
        results[c]["seconds"] = round(time.time() - t0, 1)
        print(json.dumps(results[c]), flush=True)
        tag = Path(c).name
        traces.update({f"{tag}__{k}": v for k, v in tr.items()})
        traces[f"{tag}__alive"] = alive_t
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(results, open(out, "w"), indent=1)
    np.savez_compressed(out.with_name(out.stem + "_traces.npz"), is_test=fl.is_test, **traces)
    print("written", out, flush=True)


if __name__ == "__main__":
    main()
