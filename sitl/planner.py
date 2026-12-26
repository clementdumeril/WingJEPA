"""MPPI with a pretrained world model, for the PX4/Gazebo flights.

    python sitl/planner.py --run pretrained/wingjepa [--aircraft heavy] [--host 127.0.0.1 --port 5770]
    python sitl/planner.py --run pretrained/wingjepa --bench          (time one planning step, no simulator needed)

The ROS 2 node (wingjepa_node.py) sends the measured state every 50 ms of simulation time and gets the commands back,
one JSON line each way: this process needs torch but neither ROS nor Gazebo, and can run on another machine. Same MPPI,
cost and settings as scripts/closed_loop.py (MPPIController), for one aircraft. --times writes the compute time of every
planning step (CSV, ms) and a summary (median, 95th percentile) next to it.
"""
import argparse
import json
import socket
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from wingjepa.data.windows import N_CTRL, N_STATE  # noqa: E402
from wingjepa.eval.io import load_model  # noqa: E402

DT = 0.05
ACT = 0.7853981633974483                                   # +-45 deg surfaces (configs/advanced_plane.yaml)
# mass, Ixx, Iyy, Izz, Ixz of the whole Gazebo model, read by the physics head only (as in training)
AIRCRAFT = {"nominal": [1.005, 0.197563975, 0.146509604, 0.148317604, 0.0],
            "heavy": [1.305, 0.276589175, 0.204866764, 0.207397604, 0.0]}


class MPPI:
    def __init__(self, run, samples=512, horizon=20, lam=0.1, sigma=(0.04, 0.04, 0.03, 0.08), smooth=0.8, w_du=0.05,
                 alpha_max=0.17, V_min=9.0, seed=0, ac=AIRCRAFT["nominal"]):
        self.model, cfg, norm = load_model(run)
        self.H, self.N, self.T = cfg["H"], samples, horizon
        self.mean = torch.tensor(norm.mean, dtype=torch.float32)
        self.std = torch.tensor(norm.std, dtype=torch.float32)
        self.lo = torch.tensor([-ACT, -ACT, -ACT, 0.0])
        self.hi = torch.tensor([ACT, ACT, ACT, 1.0])
        self.sigma = torch.tensor(sigma, dtype=torch.float32)
        self.rho, self.lam, self.w_du = smooth, lam, w_du
        self.alpha_max, self.V_min = alpha_max, V_min
        self.ac = torch.tensor(ac, dtype=torch.float32)[None].repeat(samples, 1)
        self.gen = torch.Generator().manual_seed(seed)
        self.U = None
        self.hist = np.zeros((self.H, 16), np.float32)

    def push(self, s, w, u):
        """New measured row (9 states, 3 wind features) with the command u (4) applied at this step."""
        self.hist = np.roll(self.hist, -1, 0)
        self.hist[-1] = np.r_[s, u, w]

    def noise(self):
        N, T = self.N, self.T
        e = torch.randn(N, T, N_CTRL, generator=self.gen)
        out = [e[:, 0]]
        c = (1 - self.rho ** 2) ** 0.5
        for k in range(1, T):
            out.append(self.rho * out[-1] + c * e[:, k])
        eps = torch.stack(out, 1) * self.sigma
        eps[0] = 0
        return eps

    @torch.no_grad()
    def plan(self, h, h_ref, V_ref, phi_ref, u_prev):
        """The last history row holds the state of now (its command slot is overwritten here)."""
        N, T, H = self.N, self.T, self.H
        if self.U is None:
            self.U = torch.tensor(u_prev, dtype=torch.float32)[None].repeat(T, 1)
        Uc = torch.minimum(torch.maximum(self.U[None] + self.noise(), self.lo), self.hi)          # (N, T, 4)
        past = torch.from_numpy(self.hist)
        seq = torch.zeros(N, H + T, 16)
        seq[:, :H] = past[None]
        seq[:, H:, N_STATE + N_CTRL:] = past[None, -1:, N_STATE + N_CTRL:]                          # wind held
        seq[:, H - 1:H + T - 1, N_STATE:N_STATE + N_CTRL] = Uc
        seq[:, H + T - 1, N_STATE:N_STATE + N_CTRL] = Uc[:, -1]
        seqn = (seq - self.mean) / self.std
        S = self.model.predict_states(seqn, H, True, self.ac)[0] * self.std[:N_STATE] + self.mean[:N_STATE]
        Va, al, be, p, q, r, ph, th, hd = S.unbind(-1)                                              # (N, T)
        hp = h + torch.cumsum(hd, -1) * DT
        hd_ref = torch.clamp(0.25 * (h_ref - hp), -2.5, 2.5)
        relu = torch.relu
        J = (((hp - h_ref).clamp(-15, 15) / 5) ** 2 + (hd - hd_ref) ** 2 + (Va - V_ref) ** 2
             + ((ph - phi_ref) / 0.1) ** 2 + (be / 0.05) ** 2
             + 50 * (relu(al - self.alpha_max) / 0.02) ** 2 + 50 * relu(self.V_min - Va) ** 2
             + 50 * (relu(ph.abs() - 0.9) / 0.05) ** 2 + 50 * (relu(th.abs() - 0.6) / 0.05) ** 2).mean(-1)
        up = torch.tensor(u_prev, dtype=torch.float32)[None, None].expand(N, 1, 4)
        dU = torch.diff(torch.cat([up, Uc], 1), dim=1) / self.sigma
        J = J + self.w_du * (dU ** 2).mean((-1, -2))
        J = torch.nan_to_num(J, nan=1e9, posinf=1e9)
        Jmin = J.min()
        temp = self.lam * (J.median() - Jmin) + 1e-8
        wgt = torch.softmax(-(J - Jmin) / temp, 0)
        Unew = (wgt[:, None, None] * Uc).sum(0)
        self.U = torch.cat([Unew[1:], Unew[-1:]], 0)
        u = Unew[0].numpy().astype(np.float64)
        self.hist[-1, N_STATE:N_STATE + N_CTRL] = u
        return u


def _lines(first, f):
    """The messages of the flight; a dropped connection ends it instead of losing the timing summary."""
    yield first
    try:
        for line in f:
            if not line.strip():
                return
            yield line
    except OSError as e:
        print(f"connection lost: {e}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5770)
    ap.add_argument("--params", default=str(ROOT / "pretrained" / "mppi.json"))
    ap.add_argument("--samples", type=int, default=512)
    ap.add_argument("--horizon", type=int, default=20)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--times", default=None, help="CSV of the compute time of every planning step (ms)")
    ap.add_argument("--aircraft", choices=list(AIRCRAFT), default="nominal",
                    help="mass and inertia given to the physics head")
    ap.add_argument("--ac", type=float, nargs=5, default=None, help="mass Ixx Iyy Izz Ixz, instead of --aircraft")
    a = ap.parse_args()
    a.ac = a.ac or AIRCRAFT[a.aircraft]
    torch.set_num_threads(a.threads)
    prm = {k: v for k, v in json.load(open(a.params)).items() if k in ("lam", "sigma", "smooth", "w_du")}
    m = MPPI(a.run, a.samples, a.horizon, ac=a.ac, **prm)
    print(f"{a.run}: H {m.H}, {a.samples} samples, horizon {a.horizon}, {prm}, ac {a.ac}, "
          f"threads {torch.get_num_threads()}", flush=True)
    if a.bench:
        s = np.array([15, 0.03, 0, 0, 0, 0, 0, 0.03, 0], np.float32)
        u = np.array([0.0, 0.0, 0.0, 0.3])
        for _ in range(m.H):
            m.push(s, np.zeros(3), u)
        ts = []
        for _ in range(20):
            t0 = time.perf_counter()
            u = m.plan(200.0, 200.0, 15.0, 0.0, u)
            ts.append(time.perf_counter() - t0)
        print(f"plan step: median {np.median(ts) * 1e3:.1f} ms, max {np.max(ts) * 1e3:.1f} ms; u = {np.round(u, 3)}")
        return
    t_wait = time.time()
    while True:
        # a connection that closes before any message (a port relay, a node from an earlier flight) is not the
        # flight: wait for the next one
        try:
            sock = socket.create_connection((a.host, a.port), timeout=5)
        except OSError:
            sock = None
        if sock is not None:
            sock.settimeout(None)
            f = sock.makefile("rw")
            first = f.readline()
            if first:
                print("connected", flush=True)
                break
            sock.close()
        if time.time() - t_wait > 900:
            print("no node after 15 min, giving up", flush=True)
            return
        time.sleep(2)
    n_plan, t_plan, times = 0, 0.0, []
    for line in _lines(first, f):
        msg = json.loads(line)
        if msg["mode"] == "warm":                     # the node's autopilot flies: record its command
            m.push(np.array(msg["s"]), np.array(msg["w"]), np.array(msg["u"]))
            reply = {"ok": 1}
        elif msg["mode"] == "plan":
            m.push(np.array(msg["s"]), np.array(msg["w"]), np.array(msg["u_prev"]))
            t0 = time.perf_counter()
            u = m.plan(msg["h"], *msg["refs"], np.array(msg["u_prev"]))
            dt_plan = time.perf_counter() - t0
            t_plan += dt_plan
            times.append(dt_plan * 1e3)
            n_plan += 1
            reply = {"u": [float(x) for x in u]}
        else:
            break
        f.write(json.dumps(reply) + "\n")
        f.flush()
    print(f"done: {n_plan} planning steps, mean {t_plan / max(n_plan, 1) * 1e3:.1f} ms", flush=True)
    if times:
        ts = np.array(times)
        summ = dict(run=a.run, n=len(ts), mean_ms=float(ts.mean()), median_ms=float(np.median(ts)),
                    p95_ms=float(np.percentile(ts, 95)), max_ms=float(ts.max()), threads=torch.get_num_threads(),
                    samples=a.samples, horizon=a.horizon, budget_ms=DT * 1e3)
        print(f"plan step: median {summ['median_ms']:.1f} ms, p95 {summ['p95_ms']:.1f} ms, max {summ['max_ms']:.1f} ms",
              flush=True)
        if a.times:
            np.savetxt(a.times, np.c_[np.arange(len(ts)), ts], fmt=["%d", "%.3f"], delimiter=",",
                       header="step,plan_ms", comments="")
            with open(a.times.rsplit(".", 1)[0] + "_summary.json", "w") as fs:
                json.dump(summ, fs, indent=1)


if __name__ == "__main__":
    main()
