"""Convective storm cells: a wind field tied to a place, and an onboard weather radar that sees the rain.

Each flight gets its own cells (data config section `storm`, scripts/generate_flights.py). A cell is a vertical column
that drifts with the mean wind and lives through the three stages of a thunderstorm cell (Byers and Braham 1949):
cumulus (updraft, little rain), mature (heavy rain, downdraft), dissipating (weak downdraft, rain fading). The phase is
phi = (t - t_birth) / T_life in [0, 1]; outside it the cell is absent.

Wind of a cell: axisymmetric downburst of Oseguera and Bowles (1988), which satisfies mass continuity. With r the
horizontal distance to the core, z the height above ground and lambda the strength,
    u_r = lambda R^2 / (2 r) (1 - exp(-(r/R)^2)) (exp(-z/z*) - exp(-z/eps))           (outflow, radial)
    w   = -lambda exp(-(r/R)^2) [z* (1 - exp(-z/z*)) - eps (1 - exp(-z/eps))]         (upward positive)
lambda > 0: downdraft with outflow near the ground; lambda < 0: updraft with inflow. The field is linear in lambda,
so the updraft of the cumulus stage and the downdraft of the mature stage share one shape:
    lambda(t) = (w_down D(phi) - w_up U(phi)) / I(z_ref),   I(z) = z* (1 - exp(-z/z*)) - eps (1 - exp(-z/eps)),
so w_up and w_down are the core vertical winds at z_ref (200 m). Cells add up (continuity still holds).

Rain: reflectivity Z(phi) exp(-(d/R_rain)^2) per cell, summed and saturated (tanh). Heavier rain goes with stronger
downdrafts, but not exactly (drawn with scatter). The radar scans ahead of the nose: n_range x n_bearing bins over
range_m and +-fov_deg/2 about the heading, rain attenuates the beam behind it, plus measurement noise. It sees rain,
not wind: a model has to learn that a rain core ahead means a downdraft soon.

The cells also raise the turbulence: the Dryden intensity W20 grows with the local activity (wind.step_turbulence).
"""
import numpy as np

KT = 0.514444


def _bump(x, a, b):
    """sin^2 bump: 0 outside [a, b], 1 in the middle, smooth (C1) at both ends."""
    s = np.clip((x - a) / (b - a), 0.0, 1.0)
    return np.sin(np.pi * s) ** 2


def stages(phase):
    """Updraft U, downdraft D, rain Z and activity A of a cell at the given phase (any shape), each in [0, 1].
    U peaks at phase 0.25 (cumulus), Z at 0.575 and D at 0.65 (mature: the rain comes just before the downdraft)."""
    U = _bump(phase, 0.0, 0.5)
    D = _bump(phase, 0.3, 1.0)
    Z = _bump(phase, 0.15, 1.0)
    return U, D, Z, np.maximum(U, Z)


def vertical_integral(z, z_star, eps):
    return z_star * (1 - np.exp(-z / z_star)) - eps * (1 - np.exp(-z / eps))


def radar_names(cfg):
    """Channel names of the radar image, range-major: radar_r{i}_b{j}."""
    r = cfg["radar"]
    return [f"radar_r{i}_b{j:02d}" for i in range(r["n_range"]) for j in range(r["n_bearing"])]


STORM_CHANNELS = ["storm_n", "storm_e", "storm_d", "storm_act"]


class Storm:
    """Cells of n flights, padded to the largest count (mask). Positions in the inertial NED frame of the simulator.

    rng: generator used for the cells and for the radar noise. cfg: the data config's `storm` section.
    p_rec (n, 2): north/east of each aircraft at the start of the recording, psi_rec (n,) its heading, V0 (n,) its
    airspeed, steady (n, 3) the mean wind (the cells drift with it), t_rec the simulator time of the recording start
    and duration the recorded length (s). Cells are drawn in a disk ahead of the aircraft that covers its reach.
    """

    def __init__(self, rng, n, cfg, p_rec, psi_rec, V0, steady, t_rec, duration):
        self.rng, self.n, self.cfg = rng, n, cfg
        self.drift = np.asarray(steady, float)[:, :2]
        on = rng.random(n) < cfg["prob"]
        reach = V0 * duration
        radius = cfg["region_margin_m"] + cfg["region_reach_frac"] * reach
        ahead = cfg["region_ahead_frac"] * reach
        centre = p_rec + ahead[:, None] * np.stack([np.cos(psi_rec), np.sin(psi_rec)], 1)
        density = rng.uniform(*cfg["density_per_km2"], n)
        count = np.where(on, np.maximum(1, rng.poisson(density * np.pi * radius**2 / 1e6)), 0)
        M = max(1, int(count.max()))
        self.mask = np.arange(M)[None, :] < count[:, None]
        rho = radius[:, None] * np.sqrt(rng.random((n, M)))
        ang = rng.uniform(-np.pi, np.pi, (n, M))
        c_rec = centre[:, None, :] + rho[..., None] * np.stack([np.cos(ang), np.sin(ang)], -1)
        self.c0 = c_rec - self.drift[:, None, :] * t_rec        # position at simulator time 0
        self.R = rng.uniform(*cfg["core_radius_m"], (n, M))
        self.z_star = rng.uniform(*cfg["z_star_m"], (n, M))
        self.eps = rng.uniform(*cfg["eps_m"], (n, M))
        w_dn_lo, w_dn_hi = cfg["w_down"]
        self.w_down = rng.uniform(w_dn_lo, w_dn_hi, (n, M))
        self.w_up = rng.uniform(*cfg["w_up"], (n, M))
        self.T_life = rng.uniform(*cfg["life_s"], (n, M))
        self.t_birth = t_rec - rng.uniform(*cfg["phase_at_start"], (n, M)) * self.T_life
        # rain: stronger with the downdraft, with scatter (the radar only hints at the wind)
        frac = (self.w_down - w_dn_lo) / max(w_dn_hi - w_dn_lo, 1e-9)
        self.z_amp = np.clip(cfg["rain_base"] + (1 - cfg["rain_base"]) * frac
                             + rng.normal(0, cfg["rain_scatter"], (n, M)), 0.1, 1.0)
        self.R_rain = self.R * rng.uniform(*cfg["rain_radius_factor"], (n, M))
        self.inv_I = 1.0 / vertical_integral(cfg["z_ref_m"], self.z_star, self.eps)
        for k in ("w_down", "w_up", "z_amp"):                     # padded cells: no wind, no rain
            setattr(self, k, np.where(self.mask, getattr(self, k), 0.0))
        r = cfg["radar"]
        self.r_bins = (np.arange(r["n_range"]) + 0.5) * r["range_m"] / r["n_range"]
        half = np.deg2rad(r["fov_deg"]) / 2
        self.b_bins = -half + (np.arange(r["n_bearing"]) + 0.5) * 2 * half / r["n_bearing"]

    def centres(self, t):
        return self.c0 + self.drift[:, None, :] * t                 # (n, M, 2)

    def phase(self, t):
        return (t - self.t_birth) / self.T_life

    def _lambda(self, t):
        U, D, _, _ = stages(self.phase(t))
        return (self.w_down * D - self.w_up * U) * self.inv_I

    def wind(self, north, east, h, t):
        """Wind of the cells at each aircraft, NED (n, 3), m/s (down positive)."""
        d = np.stack([north, east], -1)[:, None, :] - self.centres(t)          # (n, M, 2)
        r = np.maximum(np.linalg.norm(d, axis=-1), 1e-6)
        z = np.maximum(h, 0.0)[:, None]
        lam = self._lambda(t)
        g = np.exp(-(r / self.R) ** 2)
        f = np.exp(-z / self.z_star) - np.exp(-z / self.eps)
        u_r = lam * self.R**2 / (2 * r) * (1 - g) * f
        w_up = -lam * g * vertical_integral(z, self.z_star, self.eps)
        out = np.empty((self.n, 3))
        out[:, 0] = (u_r * d[..., 0] / r).sum(1)
        out[:, 1] = (u_r * d[..., 1] / r).sum(1)
        out[:, 2] = -w_up.sum(1)
        return out

    def activity(self, north, east, t):
        """Local storm activity in [0, 1] (n,): drives the extra turbulence, and marks the steps inside a cell."""
        d = np.stack([north, east], -1)[:, None, :] - self.centres(t)
        r2 = (d**2).sum(-1)
        A = stages(self.phase(t))[3] * self.mask
        return np.clip((A * np.exp(-r2 / (self.cfg["turb_radius_factor"] * self.R) ** 2)).sum(1), 0.0, 1.0)

    def turbulence_w20(self, north, east, t):
        """Extra Dryden W20 (m/s) from the cells, (n,)."""
        return self.cfg["turb_w20_kt"] * KT * self.activity(north, east, t)

    def rain(self, pts, t):
        """Rain intensity in [0, 1) at points pts (n, ..., 2)."""
        c = self.centres(t)
        Z = stages(self.phase(t))[2] * self.z_amp                               # (n, M)
        shape = pts.shape[1:-1]
        p = pts.reshape(self.n, -1, 1, 2)
        d2 = ((p - c[:, None, :, :]) ** 2).sum(-1)                              # (n, P, M)
        s = (Z[:, None, :] * np.exp(-d2 / self.R_rain[:, None, :] ** 2)).sum(-1)
        return np.tanh(s).reshape((self.n,) + shape)

    def radar(self, north, east, psi, t, noise=True):
        """Radar image (n, n_range * n_bearing) in [0, 1], range-major (same order as radar_names)."""
        r = self.cfg["radar"]
        ang = psi[:, None] + self.b_bins[None, :]                               # (n, B)
        dirs = np.stack([np.cos(ang), np.sin(ang)], -1)                         # (n, B, 2)
        pts = np.stack([north, east], -1)[:, None, None, :] + self.r_bins[None, :, None, None] * dirs[:, None]
        rain = self.rain(pts, t)                                                # (n, R, B)
        dr = r["range_m"] / r["n_range"]
        # two-way attenuation by the rain between the antenna and the bin (half of the bin itself)
        path = np.cumsum(rain, axis=1) - 0.5 * rain
        img = rain * np.exp(-2 * r["attenuation_per_m"] * dr * path)
        if noise:
            img = img + r["noise_sigma"] * self.rng.standard_normal(img.shape)
        return np.clip(img, 0.0, 1.0).reshape(self.n, -1).astype(np.float32)
