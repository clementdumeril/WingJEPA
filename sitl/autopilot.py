"""Air data from PX4's odometry, and the small autopilot that flies the 3 s before the planner takes over.

Frames: NED world, FRD body (PX4's odometry). The autopilot returns Gazebo joint angles (rad):
  d0 left elevon (the right one gets -d0): d0 > 0 rolls LEFT;  d2 elevator: d2 > 0 nose UP;  d3 rudder: d3 > 0 yaws
  RIGHT;  u throttle 0-1.
"""
import math

import numpy as np

G = 9.8
LIMIT = 0.78                        # rad: the joints' limits in the SDF


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def rotation(q):
    """Body FRD -> NED from the quaternion (w, x, y, z)."""
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


class Air:
    """Air data and attitude from an odometry sample (calm air: airspeed = ground speed)."""

    def __init__(self, t, position, velocity, q, rates):
        self.t = t
        R = rotation(np.asarray(q, float) / np.linalg.norm(q))
        self.phi = math.atan2(R[2, 1], R[2, 2])
        self.theta = math.asin(max(-1.0, min(1.0, -R[2, 0])))
        self.psi = math.atan2(R[1, 0], R[0, 0])
        self.p, self.q, self.r = rates
        vb = R.T @ np.asarray(velocity, float)
        self.V = float(np.linalg.norm(vb))
        self.alpha = math.atan2(vb[2], vb[0])
        self.beta = math.asin(max(-1.0, min(1.0, vb[1] / max(self.V, 0.5))))
        self.h = -float(position[2])
        self.hdot = -float(velocity[2])


class Autopilot:
    """Airspeed with the throttle, altitude with the elevator, bank with the ailerons, sideslip and turn coordination
    with the rudder. Integrators on airspeed and pitch absorb the trims."""

    def __init__(self, i_pitch=0.03, i_speed=0.25):
        self.i_pitch, self.i_speed = i_pitch, i_speed

    def __call__(self, a, dt, V_ref, phi_ref, h_ref):
        theta_ref = math.radians(2.0) + 0.04 * (h_ref - a.h) - 0.06 * a.hdot
        theta_ref = max(math.radians(-15), min(math.radians(18), theta_ref))
        # pitch: elevator, with a turn term (more pull in a bank)
        e_theta = wrap(theta_ref - a.theta)
        self.i_pitch = max(-0.3, min(0.4, self.i_pitch + 0.4 * e_theta * dt))
        turn = 0.06 * (1 / max(math.cos(a.phi), 0.4) - 1)
        d2 = self.i_pitch + 0.8 * e_theta - 0.15 * a.q + turn
        # bank: ailerons (d0 > 0 rolls left)
        e_phi = wrap(phi_ref - a.phi)
        d0 = -(0.6 * e_phi - 0.12 * a.p)
        # rudder: zero sideslip and the turn rate of a coordinated turn
        r_turn = G * math.sin(a.phi) * math.cos(a.theta) / max(a.V, 5.0)
        d3 = 0.8 * a.beta - 0.2 * (a.r - r_turn)
        # throttle: airspeed
        e_V = V_ref - a.V
        self.i_speed = max(0.0, min(1.0, self.i_speed + 0.03 * e_V * dt))
        u = self.i_speed + 0.08 * e_V
        clip = lambda x, m: max(-m, min(m, x))                                # noqa: E731
        return clip(d0, 0.6), clip(d2, LIMIT), clip(d3, LIMIT), max(0.0, min(1.0, u))
