"""Windows, normalization and sensor noise (wingjepa/data)."""
import numpy as np
import pytest
import torch

from wingjepa.data.noise import SensorNoise, corrupt, draw
from wingjepa.data.sensors import UNMEASURED, observe_torch
from wingjepa.data.windows import N_STATE, Normalizer, WindowSampler, window_starts


def test_windows_never_cross_an_invalid_step():
    alive = np.ones((2, 30), bool)
    alive[0, 12] = alive[1, 25:] = False
    idx = window_starts(alive, 10)
    assert all(alive[f, s:s + 10].all() for f, s in idx)
    assert len(idx) == (12 - 10 + 1) + (17 - 10 + 1) + (25 - 10 + 1)
    X = np.random.default_rng(0).normal(size=(2, 30, 16)).astype(np.float32)
    S = WindowSampler(X, alive, 6, 4, P=np.arange(10.0).reshape(2, 5))
    np.testing.assert_array_equal(S.gather(np.array([0])), X[idx[0, 0], idx[0, 1]:idx[0, 1] + 10][None])
    np.testing.assert_array_equal(S.aircraft(np.array([len(S) - 1])), [[5, 6, 7, 8, 9]])


def test_normalizer_standardizes_the_16_quantities_and_leaves_the_radar():
    norm = Normalizer(np.arange(16.0), np.full(16, 2.0))
    X = np.random.default_rng(0).random((3, 4, 16 + 96)).astype(np.float32)
    Y = norm(X)
    np.testing.assert_allclose(Y[..., :16], (X[..., :16] - np.arange(16.0)) / 2, rtol=1e-5)
    np.testing.assert_array_equal(Y[..., 16:], X[..., 16:])
    np.testing.assert_allclose(norm.state_inverse(Y[..., :N_STATE]), X[..., :N_STATE], atol=1e-5)


@pytest.mark.parametrize("kind", ["gauss", "bias", "colored", "dropout"])
def test_window_noise(kind):
    rng = np.random.default_rng(0)
    x, std = rng.normal(size=(400, 11, 9)), np.arange(1.0, 10.0)
    real = draw(kind, np.random.default_rng(1), x.shape)
    np.testing.assert_array_equal(corrupt(x, kind, 0.0, std, real), x)
    y = corrupt(x, kind, 0.5, std, real)
    if kind == "dropout":                                              # a lost value repeats the last received one
        np.testing.assert_array_equal(y[:, 0], x[:, 0])
        lost = real[:, 1:] < 0.5
        np.testing.assert_array_equal(y[:, 1:][lost], y[:, :-1][lost])
        np.testing.assert_array_equal(y[:, 1:][~lost], x[:, 1:][~lost])
    else:
        np.testing.assert_allclose((y - x).std((0, 1)), 0.5 * std, rtol=0.15)
    if kind == "bias":
        np.testing.assert_allclose(y - x, np.broadcast_to((y - x)[:, :1], x.shape), atol=1e-12)


def test_flight_noise_does_not_depend_on_the_controller():
    """Same seed, different states: same sensor errors, so every controller flies with the same noise."""
    a, b = (SensorNoise("realistic", 1.0, np.ones(9), np.random.default_rng(3)) for _ in range(2))
    for k in range(5):
        np.testing.assert_allclose(a(np.zeros((4, 9))), b(np.full((4, 9), k)) - k, atol=1e-12)


def test_partial_observation_hides_alpha_and_beta():
    torch.manual_seed(0)
    x = torch.randn(8, 11, N_STATE)
    y = observe_torch(x, torch.ones(N_STATE))
    assert (y[..., UNMEASURED] == 0).all() and not torch.equal(y[..., 0], x[..., 0])
