"""Sensor noise of a small fixed-wing aircraft: the "realistic" option of the training, evaluation and flight scripts.

White noise of standard deviation REAL_STD plus a constant offset per window (or per flight) of standard deviation
REAL_BIAS, in physical units: airspeed 0.5 m/s, alpha and beta 1 deg, body rates 1 deg/s, attitude 1 deg, vertical speed
0.3 m/s; offsets of half these values.

With mask=True (--obs realistic), alpha and beta are not measured at all (most small aircraft have no vanes): their slot
holds the training mean, 0 in normalized units, and the model has to infer them. Only the measured past is observed this
way: the training targets and the evaluation truth stay the clean simulator states.
"""
import numpy as np
import torch

DEG = np.pi / 180
REAL_STD = np.array([0.5, 1 * DEG, 1 * DEG, 1 * DEG, 1 * DEG, 1 * DEG, 1 * DEG, 1 * DEG, 0.3])
REAL_BIAS = 0.5 * REAL_STD
UNMEASURED = [1, 2]                                   # alpha, beta
OBS_KINDS = ("none", "realistic")


def draw_np(rng, shape):
    """Unit realization (white part (N, L, 9), offset part (N, 1, 9)) of the sensor errors."""
    return rng.standard_normal(shape), rng.standard_normal((shape[0], 1, shape[2]))


def observe_np(past, mean, real, scale=1.0, mask=True):
    """Measured past (physical units) from the true past states (N, L, 9): scale x (white noise + offset), and the
    unmeasured quantities replaced by `mean` (the model's training mean of each state) if mask."""
    white, off = real
    out = past + scale * (REAL_STD * white + REAL_BIAS * off)
    if mask:
        out[..., UNMEASURED] = np.asarray(mean)[UNMEASURED]
    return out


def observe_torch(past_n, std, mask=True):
    """Same, in normalized units, on a training batch (B, L, 9) (in place on a copy): the noise is divided by the
    per-state std of the training statistics, the unmeasured quantities are set to 0 (= the training mean)."""
    s = torch.as_tensor(REAL_STD, dtype=past_n.dtype, device=past_n.device) / std
    b = torch.as_tensor(REAL_BIAS, dtype=past_n.dtype, device=past_n.device) / std
    out = past_n + s * torch.randn_like(past_n) + b * torch.randn_like(past_n[:, :1])
    if mask:
        out[..., UNMEASURED] = 0.0
    return out
