"""The weights in pretrained/: they load, and they react to the elevator the way the study says they do."""
import numpy as np
import pytest

from wingjepa.eval.io import load_model, predict
from wingjepa.sim.advanced_plane import PHI, TH, AdvancedPlane, Q, U, W
from wingjepa.sim.common import load_config

DELTA = np.deg2rad(2.0)
SPEED = 15.0


@pytest.fixture(scope="module")
def step_response():
    """Nominal aircraft in level flight at 15 m/s, elevator offset by +2 deg (flight 0) or -2 deg (flight 1) for 0.5 s:
    windows given to the models (2, 21, 16), aircraft parameters, pitch-rate difference in the simulator."""
    p = load_config("configs/advanced_plane.yaml")
    ac, zero = AdvancedPlane(p, 2), np.zeros((2, 3))
    Y, cmd, thr, ok = ac.trim(np.full(2, SPEED), h=np.full(2, 200.0))
    assert ok.all()
    seq = np.zeros((2, 21, 16), np.float32)
    seq[:, :, 0], seq[:, :, 1] = SPEED, np.arctan2(Y[0, W], Y[0, U])
    seq[:, :, 6], seq[:, :, 7] = Y[0, PHI], Y[0, TH]
    seq[:, :, 9:12], seq[:, :, 12] = cmd[0], thr[0]
    seq[:, 10:, 9] += np.array([[DELTA], [-DELTA]])
    cmd = cmd + np.array([[DELTA, 0, 0], [-DELTA, 0, 0]])
    for _ in range(50):
        Y = ac.step(Y, cmd, thr, zero, zero, 0.01)
    params = np.array([[p[k] for k in ("mass", "Ixx", "Iyy", "Izz", "Ixz")]] * 2, np.float32)
    return seq, params, Y[0, Q] - Y[1, Q]


@pytest.mark.parametrize("name, n_params, low, high", [
    ("mlp", 10559, 0.8, 1.2), ("predictive_mlp", 10713, 0.8, 1.2), ("wingjepa", 11542, 0.3, 1.2),
    ("jepa_mlp", 10713, -0.1, 0.25)])      # the JEPA latent read by an MLP head misses most of the elevator effect
def test_elevator_response(step_response, name, n_params, low, high):
    seq, params, truth = step_response
    model, cfg, norm = load_model(f"pretrained/{name}")
    assert sum(model.n_params().values()) == n_params and cfg["H"] == 11
    S = predict(model, norm, seq, 11, True, params)
    assert S.shape == (2, 10, 9) and np.isfinite(S).all()
    assert truth < 0                                                  # trailing edge down pitches the nose down
    assert low < (S[0, 9, 4] - S[1, 9, 4]) / truth < high
