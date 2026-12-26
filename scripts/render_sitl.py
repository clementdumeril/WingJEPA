"""3D animation of a PX4/Gazebo SITL flight, drawn from its log.

    python scripts/render_sitl.py                                    # docs/figures/sitl_circuit.gif
    python scripts/render_sitl.py --flight heavy_mlp --out heavy_mlp.gif
    python scripts/render_sitl.py --still 34.5 --out frame.png       # one frame, at t = 34.5 s

Input: results/px4_gazebo_logs/<flight>.csv and .json. Position, attitude, surface deflections, targets and gusts come
from the log; the aircraft is PX4's own mesh (assets/mesh/), drawn larger than life so that it can be seen on a
350 x 250 m circuit. Software renderer (NumPy z-buffer for the aircraft, Pillow for the lines), no 3D library needed.

Frames: the log is NED with a front-right-down body; the scene is x along the first leg, y left, z up, with the origin
where MPPI took over, and the mesh is front-left-up.
"""
import argparse
import csv
import json
import math
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import repeat
from pathlib import Path

import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "results" / "px4_gazebo_logs"
MESH = ROOT / "assets" / "mesh" / "advanced_plane.obj"

W, H, SS = 800, 500, 2                      # output size and supersampling
PANEL = 92                                  # height of the strip under the 3D view
HEADER = 66                                 # height of the title strip above it
CY = 238 * SS                               # image row of the camera axis
SCALE = 16.0                                # the aircraft (1.1 m span) is drawn this many times larger
GROUND = -35.0                              # height of the grid, relative to the handover altitude (the real ground is
#                                             about 147 m below: too far to be a useful depth cue)
SKY, FLOOR, GRID = (250, 251, 252), (240, 243, 245), (190, 199, 206)
INK, MUTED, REF = (31, 33, 36), (112, 117, 123), (92, 98, 106)
TRAIL, GUST = (26, 154, 108), (226, 112, 32)
# hinge point and axis of each moving part in base_link, from model.sdf (servo_0 ... servo_3)
HINGES = {"left_aileron": ((-0.07, 0.4, 0.08), (0, 1, 0)), "right_aileron": ((-0.07, -0.4, 0.08), (0, 1, 0)),
          "elevator": ((-0.5, 0, 0), (0, 1, 0)), "rudder": ((-0.5, 0, 0.05), (0, 0, 1)),
          "propeller": ((0.21, 0, 0), (1, 0, 0))}
SURFACES = ("left_aileron", "right_aileron", "left_flap", "right_flap", "elevator", "rudder")   # red in model.sdf
RED = (0.86, 0.20, 0.15)
PAINT = {"red": RED, "red_glass": RED, "grey_89": (0.97, 0.97, 0.97), "grey_78": (0.93, 0.93, 0.93),
         "silver": (0.90, 0.90, 0.90), "grey_67": (0.90, 0.90, 0.90), "gray_glass": (0.36, 0.42, 0.48),
         "darkslategray": (0.30, 0.33, 0.36)}     # brighter than the Collada colours, for a light background


# ------------------------------------------------------------------------------------------------- log
def load_flight(name):
    meta = json.loads((LOGS / f"{name}.json").read_text())
    with open(LOGS / f"{name}.csv") as f:
        rows = list(csv.DictReader(f))
    d = {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}
    c, s = math.cos(meta["chi0"]), math.sin(meta["chi0"])
    n, e = d["north"] - meta["origin"][0], d["east"] - meta["origin"][1]
    d["pos"] = np.c_[n * c + e * s, n * s - e * c, d["h"] - meta["h0"]]
    gn, ge = d["gust_n"], d["gust_e"]
    d["gust"] = np.c_[gn * c + ge * s, gn * s - ge * c, d["gust_u"]]
    d["yaw"] = np.unwrap(d["psi"]) - meta["chi0"]
    return d, meta


def attitude(phi, theta, psi):
    """Front-left-up body to scene: the NED / front-right-down rotation with the y and z axes of both sides flipped."""
    cf, sf, ct, st, cp, sp = np.cos(phi), np.sin(phi), np.cos(theta), np.sin(theta), np.cos(psi), np.sin(psi)
    R = np.array([[ct * cp, sf * st * cp - cf * sp, cf * st * cp + sf * sp],
                  [ct * sp, sf * st * sp + cf * cp, cf * st * sp - sf * cp],
                  [-st, sf * ct, cf * ct]])
    F = np.diag([1.0, -1.0, -1.0])
    return F @ R @ F


def rotation(axis, angle):
    x, y, z = axis
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]], float)
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * K @ K


# ------------------------------------------------------------------------------------------------- mesh
class Mesh:
    """Triangles of the OBJ file, with per-corner normals smoothed across edges flatter than 40 degrees."""

    def __init__(self, path):
        colour, m = {}, None
        for line in path.with_suffix(".mtl").read_text().splitlines():
            w = line.split()
            if w[0] == "newmtl":
                m = w[1]
            elif w[0] == "Kd":
                colour[m] = PAINT.get(m, tuple(float(v) for v in w[1:]))
        verts, tris, cols, part, self.parts = [], [], [], None, {}
        for line in path.read_text().splitlines():
            w = line.split()
            if w[0] == "v":
                verts.append([float(v) for v in w[1:]])
            elif w[0] == "o":
                part = w[1]
                self.parts[part] = [len(tris), len(tris)]
            elif w[0] == "usemtl":
                m = w[1]
            elif w[0] == "f":
                tris.append([int(v) - 1 for v in w[1:]])
                cols.append(RED if part in SURFACES else colour[m])
                self.parts[part][1] = len(tris)
        self.T = np.array(verts)[np.array(tris)]
        self.C = np.array(cols)
        n = np.cross(self.T[:, 1] - self.T[:, 0], self.T[:, 2] - self.T[:, 0])
        area = np.linalg.norm(n, axis=1)
        self.N = n / np.maximum(area, 1e-12)[:, None]
        key = np.unique(np.round(self.T.reshape(-1, 3), 3), axis=0, return_inverse=True)[1].ravel()
        order = np.argsort(key, kind="stable")
        groups = np.split(order, np.nonzero(np.diff(key[order]))[0] + 1)
        self.VN = np.empty((len(self.T) * 3, 3))
        for g in groups:
            f = g // 3
            near = self.N[f] @ self.N[f].T > math.cos(math.radians(40))
            self.VN[g] = near @ (self.N[f] * area[f][:, None])
        self.VN /= np.maximum(np.linalg.norm(self.VN, axis=1), 1e-12)[:, None]
        self.VN = self.VN.reshape(-1, 3, 3)

    def posed(self, angles):
        """Triangles, face normals and corner normals (body axes) with the moving parts turned by the given angles."""
        T, N, VN = self.T.copy(), self.N.copy(), self.VN.copy()
        for part, a in angles.items():
            i, j = self.parts[part]
            p, axis = HINGES[part]
            R = rotation(axis, a).T
            T[i:j] = (T[i:j] - p) @ R + p
            N[i:j], VN[i:j] = N[i:j] @ R, VN[i:j] @ R
        return T, N, VN


# ------------------------------------------------------------------------------------------------- camera and drawing
class Camera:
    def __init__(self, eye, target, fov=50.0):
        self.eye = np.asarray(eye, float)
        f = np.asarray(target, float) - self.eye
        f /= np.linalg.norm(f)
        r = np.cross(f, [0, 0, 1.0])
        r /= np.linalg.norm(r)
        self.R = np.array([r, np.cross(r, f), f])
        self.f = W * SS / 2 / math.tan(math.radians(fov / 2))

    def view(self, p):
        return (np.asarray(p, float) - self.eye) @ self.R.T

    def screen(self, v):
        """Camera coordinates to supersampled pixels."""
        z = np.maximum(v[..., 2], 1e-3)
        return np.stack([W * SS / 2 + self.f * v[..., 0] / z, CY - self.f * v[..., 1] / z], -1)


def mix(a, b, k):
    return tuple(int(round(x + (y - x) * k)) for x, y in zip(a, b))


class Scene:
    def __init__(self, cam):
        self.cam = cam
        self.im = Image.new("RGB", (W * SS, H * SS), SKY)
        self.d = ImageDraw.Draw(self.im, "RGBA")
        f = cam.R[2]
        horizon = CY + cam.f * f[2] / math.hypot(f[0], f[1])
        self.d.rectangle([0, min(max(horizon, 0), H * SS), W * SS, H * SS], fill=FLOOR)

    def line(self, pts, colour, width, alpha=255, fade=None):
        """3D polyline (already split into short pieces). fade: distance over which it dissolves."""
        v = self.cam.view(pts)
        s = self.cam.screen(v)
        for i in range(len(v) - 1):
            if v[i, 2] < 4 or v[i + 1, 2] < 4:
                continue
            a = alpha
            if fade:
                a = int(alpha * max(0.0, 1 - v[i, 2] / fade) ** 1.2)
                if a < 6:
                    continue
            self.d.line([tuple(s[i]), tuple(s[i + 1])], fill=colour + (a,), width=max(1, int(round(width * SS))))

    def polygon(self, pts, colour, alpha):
        v = self.cam.view(pts)
        if v[:, 2].min() > 30:              # pieces right in front of the camera would hide the view
            self.d.polygon([tuple(p) for p in self.cam.screen(v)], fill=colour + (alpha,))

    def grid(self, centre, step=50.0, half=500.0):
        cx, cy = np.round(np.asarray(centre[:2]) / step) * step
        u = np.arange(-half, half + 1, 25.0)
        for k in np.arange(-half, half + 1, step):
            self.line(np.c_[cx + u, np.full(len(u), cy + k), np.full(len(u), GROUND)], GRID, 1.0, fade=430)
            self.line(np.c_[np.full(len(u), cx + k), cy + u, np.full(len(u), GROUND)], GRID, 1.0, fade=430)

    def mesh(self, T, N, VN, C):
        """Z-buffered triangles, Gouraud shading (hemisphere ambient, a sun, a small highlight)."""
        front = np.einsum("ij,ij->i", N, T[:, 0] - self.cam.eye) < 0
        T, VN, C = T[front], VN[front], C[front]
        sun = np.array([-0.35, -0.45, 0.82]) / np.linalg.norm([-0.35, -0.45, 0.82])
        view = self.cam.eye - T.mean((0, 1))
        half = sun + view / np.linalg.norm(view)
        half /= np.linalg.norm(half)
        light = 0.56 + 0.12 * VN[..., 2] + 0.33 * np.clip(VN @ sun, 0, None)
        shine = 0.16 * np.clip(VN @ half, 0, None) ** 30
        rgb = np.clip(C[:, None] * light[..., None] + shine[..., None], 0, 1) * 255
        v = self.cam.view(T)
        s = self.cam.screen(v)
        lo = np.floor(s.min((0, 1))).astype(int) - 1
        hi = np.ceil(s.max((0, 1))).astype(int) + 2
        lo, hi = np.maximum(lo, 0), np.minimum(hi, [W * SS, H * SS])
        if (hi <= lo).any():
            return
        w, h = hi - lo
        s = s - lo
        zb, col = np.zeros((h, w)), np.zeros((h, w, 3))
        inv = 1 / v[..., 2]
        x0, y0 = np.maximum(np.floor(s.min(1)).astype(int), 0).T
        x1, y1 = np.minimum(np.ceil(s.max(1)).astype(int), [w - 1, h - 1]).T
        a, b, c = s[:, 0], s[:, 1], s[:, 2]
        det = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
        for i in np.nonzero((np.abs(det) > 1e-9) & (x1 >= x0) & (y1 >= y0))[0]:
            X = np.arange(x0[i], x1[i] + 1)[None] - a[i, 0]
            Y = np.arange(y0[i], y1[i] + 1)[:, None] - a[i, 1]
            p = (X * (c[i, 1] - a[i, 1]) - Y * (c[i, 0] - a[i, 0])) / det[i]
            q = ((b[i, 0] - a[i, 0]) * Y - (b[i, 1] - a[i, 1]) * X) / det[i]
            z = inv[i, 0] + p * (inv[i, 1] - inv[i, 0]) + q * (inv[i, 2] - inv[i, 0])
            box = np.s_[y0[i]:y1[i] + 1, x0[i]:x1[i] + 1]
            m = (p >= 0) & (q >= 0) & (p + q <= 1) & (z > zb[box])
            if m.any():
                zb[box][m] = z[m]
                p, q = p[m][:, None], q[m][:, None]
                col[box][m] = rgb[i, 0] * (1 - p - q) + rgb[i, 1] * p + rgb[i, 2] * q
        layer = Image.fromarray(np.dstack([col, (zb > 0) * 255.0]).astype(np.uint8), "RGBA")
        self.im.paste(layer, tuple(lo), layer)


def degrees(x):
    return f"{round(math.degrees(x))}°".replace("-", "\u2212")


def densify(a, b, step=6.0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = max(2, int(np.linalg.norm(b - a) / step) + 1)
    return a + np.linspace(0, 1, n)[:, None] * (b - a)


# ------------------------------------------------------------------------------------------------- one frame
class Renderer:
    def __init__(self, name):
        self.d, self.meta = load_flight(name)
        self.mesh = Mesh(MESH)
        self.t = self.d["t"]
        self.tmax = self.t[-1]
        # legs: from the handover through the waypoints reached, each flown at the altitude of its end point
        wp = np.array(self.meta["waypoints"], float) * [1, -1, 1]          # logged as forward, right, climb
        self.legs, prev = [], np.zeros(3)
        for p in wp[:int(self.d["wp"].max()) + 1]:
            self.legs.append((np.r_[prev[:2], p[2]], p))
            prev = p
        path = {w: font_manager.findfont(font_manager.FontProperties(family=["Arial", "Helvetica", "DejaVu Sans"],
                                                                     weight=w)) for w in ("regular", "bold")}
        self.font = lambda size, w="regular": ImageFont.truetype(path[w], int(size * SS))
        # camera target: the aircraft, low-pass filtered, pulled a little towards the middle of the circuit
        k = np.hanning(121)
        k /= k.sum()
        pad = np.pad(self.d["pos"], ((60, 60), (0, 0)), mode="edge")
        self.smooth = np.c_[tuple(np.convolve(pad[:, i], k, "valid") for i in range(3))]

    def at(self, key, t):
        return np.interp(t, self.t, self.d[key])

    def vec(self, x, t):
        return np.array([np.interp(t, self.t, x[:, i]) for i in range(x.shape[1])])

    def frame(self, t, azimuth, rate, spin=0.0):
        d = self.d
        pos = self.vec(d["pos"], t)
        look = self.vec(self.smooth, t)
        look = look + 0.05 * (np.array([175.0, -125.0, 0.0]) - look) * [1, 1, 0]
        el, dist = math.radians(10.5), 72.0
        eye = look + dist * np.array([math.cos(el) * math.cos(azimuth), math.cos(el) * math.sin(azimuth), math.sin(el)])
        cam = Camera(eye, look)
        sc = Scene(cam)
        sc.grid(look)

        # reference course: dashed legs at their target altitude, a post at each corner
        wp = int(np.interp(t, self.t, d["wp"]))
        for i, (a, b) in enumerate(self.legs):
            p = densify(a, b)
            for j in range(0, len(p) - 1, 2):
                sc.line(p[j:j + 2], REF, 2.4 if i == wp else 1.3, 255 if i == wp else 110, fade=1200)
        for a, b in self.legs:
            sc.line(densify([b[0], b[1], GROUND], b, 15), MUTED, 1.2, 170, fade=1000)

        # aircraft
        ctrl = {k: self.at(k, t) for k in ("de", "da", "dr")}
        angles = {"left_aileron": ctrl["da"], "right_aileron": -ctrl["da"], "elevator": -ctrl["de"],
                  "rudder": -ctrl["dr"], "propeller": spin}
        T, N, VN = self.mesh.posed(angles)
        R = attitude(self.at("phi", t), self.at("theta", t), self.at("yaw", t))
        T, N, VN = T @ R.T * SCALE + pos, N @ R.T, VN @ R.T

        # trail: a ribbon that banks with the wings; far pieces first
        s = np.r_[np.arange(max(0.0, t % 0.25), t - 0.42, 0.25), t - 0.42]
        if len(s) > 1 and t > 1:
            A = [attitude(self.at("phi", k), self.at("theta", k), self.at("yaw", k)) for k in s]
            c, left = np.array([self.vec(d["pos"], k) for k in s]), np.array([a[:, 1] for a in A]) * 1.8
            quads = [(np.array([c[i] - left[i], c[i] + left[i], c[i + 1] + left[i + 1], c[i + 1] - left[i + 1]]), s[i])
                     for i in range(len(s) - 1)]
            quads.sort(key=lambda q: -np.linalg.norm(q[0].mean(0) - eye))
            for q, tq in quads:
                n = np.cross(q[1] - q[0], q[3] - q[0])
                shade = 0.8 + 0.2 * abs(n[2]) / max(np.linalg.norm(n), 1e-9)
                fresh = 0.30 + 0.70 * math.exp(-(t - tq) / 16)
                sc.polygon(q, mix(FLOOR, tuple(shade * k for k in TRAIL), fresh), 255)
        self.arrows(sc, t, pos, behind=True)
        sc.mesh(T, N, VN, self.mesh.C)
        self.arrows(sc, t, pos, behind=False)
        self.readout(sc, t, rate, pos)
        return sc.im.resize((W, H), Image.LANCZOS)

    def gust(self, t):
        """(force vector, opacity) of the gust blowing at t; the arrows fade out over 0.8 s after it stops."""
        for g in self.meta["gusts"]:
            if g[0] <= t < g[0] + g[1] + 0.8:
                F = self.d["gust"][np.searchsorted(self.t, g[0] + 0.5 * g[1])]
                return F, min(1.0, 1 - (t - g[0] - g[1]) / 0.8), g, t - g[0]
        return None

    def arrows(self, sc, t, pos, behind):
        """Arrows along the force applied to the airframe, arriving on the side it pushes from."""
        g = self.gust(t)
        if g is None:
            return
        F, k, _, age = g
        u = F / np.linalg.norm(F)
        side = np.cross(u, sc.cam.R[2])
        side /= np.linalg.norm(side)
        up = np.cross(side, u)
        for a, b in ((-1, 0.45), (0, 1), (1, 0.45), (-0.5, -0.8), (0.5, -0.8)):
            tip = pos - u * (7.5 - 2.5 * min(age, 1.5)) + (5.5 * a * side + 3.5 * b * up)
            if ((tip - pos) @ sc.cam.R[2] > 0) != behind:
                continue
            tail = tip - 9 * u
            s = sc.cam.screen(sc.cam.view(np.array([tail, tip, tip - 2.8 * u + 1.2 * side, tip - 2.8 * u - 1.2 * side,
                                                    tip - 2.4 * u])))
            al = int(235 * k)
            sc.d.line([tuple(s[0]), tuple(s[4])], fill=GUST + (al,), width=int(3.2 * SS))
            sc.d.polygon([tuple(s[1]), tuple(s[2]), tuple(s[3])], fill=GUST + (al,))

    # ---------------------------------------------------------------- text, altitude strip and map
    def readout(self, sc, t, rate, pos):
        d, f, h0 = sc.d, self.font, self.meta["h0"]

        def text(x, y, s, size, colour=INK, w="regular", anchor="ls"):
            d.text((x * SS, y * SS), s, font=f(size, w), fill=colour, anchor=anchor)

        # altitude target of the next two corners
        wp = int(np.interp(t, self.t, self.d["wp"]))
        for i in (wp, wp + 1):
            if i < len(self.legs):
                v = sc.cam.view(self.legs[i][1])
                if v[2] > 15:
                    x, y = sc.cam.screen(v) / SS
                    text(x, y - 7, f"{h0 + self.legs[i][1][2]:.0f} m", 13, REF, "bold", "ms")

        d.rectangle([0, 0, W * SS, HEADER * SS], fill=(255, 255, 255, 255))
        d.line([0, HEADER * SS, W * SS, HEADER * SS], fill=GRID, width=SS)
        who = self.meta["controller"].split(" (")[0]
        heavy = ", 30 % heavier" if self.meta["aircraft"] == "heavy" else ""
        text(22, 34, f"{who} flying PX4's advanced_plane{heavy}", 18, INK, "bold")
        text(22, 54, f"PX4 + Gazebo SITL, drawn from the flight log (aircraft ×{SCALE:.0f})", 13, MUTED)
        text(W - 22, 34, f"t = {t:.1f} s", 18, INK, "bold", "rs")
        text(W - 22, 54, f"time-lapse ×{rate:.0f}", 13, MUTED, anchor="rs")

        d.rectangle([0, (H - PANEL) * SS, W * SS, H * SS], fill=(255, 255, 255, 255))
        d.line([0, (H - PANEL) * SS, W * SS, (H - PANEL) * SS], fill=GRID, width=SS)
        rows = (("altitude", f"{h0 + pos[2]:.0f} m", f"target {self.at('h_ref', t):.0f}"),
                ("airspeed", f"{self.at('Va', t):.1f} m/s", f"target {self.meta['speed']:.0f}"),
                ("bank", degrees(self.at("phi", t)), f"target {degrees(self.at('phi_ref', t))}"))
        for k, (name, value, target) in enumerate(rows):
            y = H - 66 + 24 * k
            text(22, y, name, 13, MUTED)
            text(148, y, value, 14, INK, "bold", "rs")
            text(160, y, target, 13, MUTED)

        # altitude against its target, gusts shaded
        x0, x1, y0, y1 = 285, 610, H - 76, H - 24
        h = self.d["h"]
        lo, hi = h[self.t >= 0].min() - 3, h[self.t >= 0].max() + 3
        X = lambda s: (x0 + (x1 - x0) * s / self.tmax) * SS          # noqa: E731
        Y = lambda z: (y1 - (y1 - y0) * (z - lo) / (hi - lo)) * SS   # noqa: E731
        for g in self.meta["gusts"]:
            d.rectangle([X(g[0]), y0 * SS, X(g[0] + g[1]) + SS, y1 * SS], fill=GUST + (90,))
        m = self.t >= 0
        ref = [(X(a), Y(b)) for a, b in zip(self.t[m], self.d["h_ref"][m])]
        d.line(ref, fill=mix(FLOOR, REF, 0.6), width=int(1.4 * SS))
        k = m & (self.t <= t)
        d.line([(X(a), Y(b)) for a, b in zip(self.t[k], h[k])] + [(X(t), Y(h0 + pos[2]))], fill=TRAIL, width=2 * SS)
        d.ellipse([X(t) - 3.5 * SS, Y(h0 + pos[2]) - 3.5 * SS, X(t) + 3.5 * SS, Y(h0 + pos[2]) + 3.5 * SS], fill=TRAIL)
        text(x0, H - 9, "altitude and its target", 11, MUTED)
        text(x1, H - 9, f"{self.tmax:.0f} s", 11, MUTED, anchor="rs")

        # the circuit from above
        P = lambda p: ((652 + (p[0] + 5) * 0.300) * SS, (H - 82 - p[1] * 0.27) * SS)      # noqa: E731
        d.line([P(a) for a, _ in self.legs] + [P(self.legs[-1][1])], fill=mix(FLOOR, REF, 0.5), width=int(1.2 * SS))
        d.line([P(p) for p in self.d["pos"][k]] + [P(pos)], fill=TRAIL, width=2 * SS)
        x, y = P(pos)
        d.ellipse([x - 3.5 * SS, y - 3.5 * SS, x + 3.5 * SS, y + 3.5 * SS], fill=TRAIL)

        g = self.gust(t)
        if g:
            F = np.linalg.norm(g[0])
            way = {"right": "from the left", "left": "from the right", "down": "downward", "up": "upward"}[g[2][2]]
            text(22, H - PANEL - 16, f"gust, {F:.0f} N {way}", 16, GUST, "bold")


# ------------------------------------------------------------------------------------------------- animation
def timing(r, seconds, fps):
    """Flight time of every frame: slower in the gusts and turns, faster on the straights."""
    t = np.arange(0, r.tmax + 1e-9, 0.05)
    turn = np.abs(np.interp(t, r.t, r.d["phi"])) > math.radians(12)
    rate = np.where(turn, 7.0, 16.0)
    for g in r.meta["gusts"]:
        rate[(t > g[0] - 0.3) & (t < g[0] + g[1] + 0.8)] = 3.5
    k = np.hanning(41)
    rate = np.convolve(np.pad(rate, 20, mode="edge"), k / k.sum(), "valid")
    film = np.r_[0, np.cumsum(0.05 / rate[:-1])]
    rate *= film[-1] / seconds
    film *= seconds / film[-1]
    s = np.linspace(0, seconds, int(seconds * fps))
    return np.interp(s, film, t), np.interp(s, film, rate)


@lru_cache(1)
def renderer(name):
    return Renderer(name)


def draw(name, *args):
    return renderer(name).frame(*args)


def write_gif(frames, out, fps, colours=72):
    """One shared palette and no dithering, so that unchanged pixels cost nothing."""
    pick = frames[::max(1, len(frames) // 24)]
    sheet = Image.new("RGB", (W, H * len(pick)))
    for k, f in enumerate(pick):
        sheet.paste(f, (0, k * H))
    # the flat colours of the scene first, then what the median cut adds (shades of the aircraft, line edges)
    flat = [SKY, FLOOR, GRID, INK, MUTED, REF, TRAIL, GUST, (255, 255, 255)]
    flat += [mix(FLOOR, TRAIL, k) for k in (0.3, 0.4, 0.52, 0.66, 0.82)] + [mix(FLOOR, GUST, k) for k in (0.3, 0.65)]
    flat += [mix(FLOOR, REF, k) for k in (0.2, 0.4, 0.6, 0.8)]
    flat += [tuple(int(255 * k * c) for c in RED) for k in (0.55, 0.75, 0.95)]
    cut = sheet.quantize(colours - len(flat), method=Image.Quantize.MEDIANCUT).getpalette()[:3 * (colours - len(flat))]
    palette = Image.new("P", (1, 1))
    palette.putpalette([int(v) for c in flat for v in c] + cut)
    q = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    ms = [round(100 / fps) * 10] * len(q)
    ms[-1] = 1500
    q[0].save(out, save_all=True, append_images=q[1:], duration=ms, loop=0, optimize=False)
    print(f"{out}: {len(q)} frames, {out.stat().st_size / 1e6:.1f} MB")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flight", default="nominal_jepapi", help="log name in results/px4_gazebo_logs")
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "figures" / "sitl_circuit.gif")
    ap.add_argument("--seconds", type=float, default=12.0, help="length of the animation")
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--still", type=float, help="write one frame at this time instead of the animation")
    a = ap.parse_args()
    r = Renderer(a.flight)
    times, rates = timing(r, a.seconds, a.fps)
    # the camera stays on one side of the circuit and sways a little: never straight behind the aircraft on any leg
    azimuth = np.radians(-138 + 13 * np.sin(2 * np.pi * np.linspace(0, 1, len(times))))
    if a.still is not None:
        i = int(np.argmin(np.abs(times - a.still)))
        r.frame(times[i], azimuth[i], rates[i], 0.7).save(a.out)
        return
    with ProcessPoolExecutor(a.workers) as pool:
        frames = list(pool.map(draw, repeat(a.flight), times, azimuth, rates, 0.9 * np.arange(len(times)), chunksize=4))
    write_gif(frames, a.out, a.fps)


if __name__ == "__main__":
    main()
