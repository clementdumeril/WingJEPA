"""Storm cells (wingjepa/sim/storm.py) and their use by scripts/generate_flights.py."""
import os
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from wingjepa.sim.storm import Storm, radar_names, stages  # noqa: E402

CFG = yaml.safe_load(open(ROOT / "configs/data_storm.yaml", encoding="utf-8"))


def one_cell(phase, R=120.0, at=(0.0, 0.0), w_down=4.0, w_up=2.0):
    """A Storm of one flight with a single cell at `at` (north, east), at the given phase at t = 0, no drift."""
    cfg = dict(CFG["storm"], prob=1.0)
    st = Storm(np.random.default_rng(0), 1, cfg, np.zeros((1, 2)), np.zeros(1), np.array([15.0]), np.zeros((1, 3)),
               0.0, 10.0)
    st.mask = st.mask[:, :1]
    for k in ("R", "z_star", "eps", "w_down", "w_up", "T_life", "t_birth", "z_amp", "R_rain", "inv_I", "c0"):
        setattr(st, k, getattr(st, k)[:, :1].copy())
    st.c0[:] = at
    st.R[:], st.R_rain[:], st.w_down[:], st.w_up[:], st.z_amp[:] = R, R, w_down, w_up, 1.0
    st.T_life[:], st.t_birth[:] = 100.0, -phase * 100.0
    st.inv_I[:] = 1.0 / (st.z_star * (1 - np.exp(-200 / st.z_star)) - st.eps * (1 - np.exp(-200 / st.eps)))
    return st


def test_stages():
    U, D, Z, A = stages(np.array([-0.1, 0.25, 0.65, 1.1]))
    assert np.allclose(U, [0, 1, 0, 0]) and np.allclose(D[[0, 3]], 0) and np.isclose(D[2], 1)
    assert Z[1] < Z[2] and np.allclose(A, np.maximum(U, Z))


def test_core_vertical_wind_matches_parameters():
    """Core at z_ref: w_down down in the mature stage (phase 0.65), w_up up in the cumulus stage (phase 0.25)."""
    for phase, expect in ((0.65, 4.0), (0.25, -2.0)):
        st = one_cell(phase)
        w = st.wind(np.zeros(1), np.zeros(1), np.full(1, 200.0), 0.0)
        assert np.isclose(w[0, 2], expect, rtol=1e-6) and np.allclose(w[0, :2], 0, atol=1e-6)
    st = one_cell(0.65)            # far away: no vertical wind; the outflow fades as 1/r (mass continuity)
    far = st.wind(np.array([1e4]), np.zeros(1), np.full(1, 200.0), 0.0)[0]
    assert abs(far[2]) < 1e-9 and 0 < far[0] < 0.05


def test_mass_continuity():
    """div V = 0: d(u_n)/dn + d(u_e)/de + d(w_up)/dz, with w_up = -down."""
    st = one_cell(0.65)
    rng = np.random.default_rng(1)
    for _ in range(20):
        n, e, h = rng.uniform(-250, 250), rng.uniform(-250, 250), rng.uniform(20, 400)
        d = 1e-3
        f = lambda a, b, c: st.wind(np.array([a]), np.array([b]), np.array([c]), 0.0)[0]
        div = ((f(n + d, e, h)[0] - f(n - d, e, h)[0]) + (f(n, e + d, h)[1] - f(n, e - d, h)[1])
               - (f(n, e, h + d)[2] - f(n, e, h - d)[2])) / (2 * d)
        assert abs(div) < 1e-6


def test_outflow_is_radial_and_outward_for_a_downdraft():
    st = one_cell(0.65)
    w = st.wind(np.array([150.0]), np.array([0.0]), np.array([50.0]), 0.0)
    assert w[0, 0] > 0.1 and abs(w[0, 1]) < 1e-9


def test_radar_sees_a_cell_ahead_not_behind():
    st = one_cell(0.6, R=40.0, at=(150.0, 0.0))
    r = CFG["storm"]["radar"]
    img = st.radar(np.zeros(1), np.zeros(1), np.zeros(1), 0.0, noise=False).reshape(r["n_range"], r["n_bearing"])
    i, j = np.unravel_index(img.argmax(), img.shape)
    assert i == 3 and j in (5, 6) and img.max() > 0.5            # bin 3: 112-150 m; centre beams
    behind = st.radar(np.zeros(1), np.zeros(1), np.full(1, np.pi), 0.0, noise=False)
    assert behind.max() < 1e-3
    assert len(radar_names(CFG["storm"])) == r["n_range"] * r["n_bearing"]


def test_generate_flights_with_storm():
    from generate_flights import CHANNELS, simulate
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        rec, meta, ch = simulate(np.random.default_rng(3), 6, 3.0, 2, CFG)
    finally:
        os.chdir(cwd)
    n_rad = CFG["storm"]["radar"]["n_range"] * CFG["storm"]["radar"]["n_bearing"]
    assert len(ch) == len(CHANNELS) + 4 + n_rad and rec.shape == (6, 60, len(ch))
    assert np.isfinite(rec).all() and "storm_cells" in meta
    rad = rec[:, :, ch.index("radar_r0_b00"):]
    assert rad.min() >= 0 and rad.max() <= 1


def _models(n_env):
    import torch
    from wingjepa.data.windows import Normalizer
    from wingjepa.models.mlp_direct import MLPDirect
    from wingjepa.models.jepa import WorldModel
    torch.manual_seed(0)
    norm = Normalizer(np.zeros(16), np.ones(16))
    mlp = MLPDirect(11, n_env=n_env)
    for p in mlp.parameters():              # untrained MLP outputs zero: give it weights
        torch.nn.init.normal_(p, std=0.1)
    wm = WorldModel(z_dim=24, tcn_channels=(8, 8, 16), act_channels=(4, 4, 8), norm=norm, n_env=n_env)
    return mlp, wm


def test_radar_models_read_the_radar_blind_ones_ignore_it():
    import torch
    n_env, H, T = 96, 11, 6
    seq = torch.randn(5, H + T, 16)
    rad = torch.rand(5, H + T, n_env)
    seq_r, seq_r2 = torch.cat([seq, rad], -1), torch.cat([seq, torch.rand_like(rad)], -1)
    with torch.no_grad():
        for m in _models(0):                # blind: same prediction with or without radar channels
            assert torch.allclose(m.predict_states(seq, H)[0], m.predict_states(seq_r, H)[0])
        mlp, wm = _models(n_env)
        for m in (mlp, wm):                 # radar models: the prediction depends on the radar
            assert not torch.allclose(m.predict_states(seq_r, H)[0], m.predict_states(seq_r2, H)[0])
        # the MLP and the encoder read the last past image only; the JEPA targets read each target step's image
        late = seq_r.clone()
        late[:, H:, 16:] = torch.rand(5, T, n_env)
        assert torch.allclose(mlp.predict_states(seq_r, H)[0], mlp.predict_states(late, H)[0])
        assert torch.allclose(wm.predict_states(seq_r, H)[0], wm.predict_states(late, H)[0])
        assert not torch.allclose(wm.target_latents(seq_r, H), wm.target_latents(late, H))


def test_normalizer_passes_the_radar_through():
    from wingjepa.data.windows import Normalizer
    norm = Normalizer(np.arange(16.0), np.full(16, 2.0))
    X = np.random.default_rng(0).random((3, 4, 16 + 96)).astype(np.float32)
    Y = norm(X)
    assert np.allclose(Y[..., :16], (X[..., :16] - np.arange(16.0)) / 2) and np.array_equal(Y[..., 16:], X[..., 16:])
