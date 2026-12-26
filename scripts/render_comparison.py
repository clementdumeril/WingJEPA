"""One PX4/Gazebo circuit flown by four controllers, seen from above and in altitude, replayed on a common clock.

Reads one log per controller, results/px4_gazebo_logs/<aircraft>_<controller>.csv (20 Hz, one flight each), and writes
docs/figures/sitl_comparison.gif. t = 0 is the handover to the controller; positions are relative to the start of the
circuit and altitudes to the altitude there. The first seconds are played at 2x, the rest faster; the factor is shown.

  python scripts/render_comparison.py
  python scripts/render_comparison.py --aircraft heavy --out heavy.gif
  python scripts/render_comparison.py --stills 1 4 60 120 --out still.png     # single frames, to check the layout
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# drawing order, bottom to top: log name, name, colour, line width (the MLP and WingJEPA tracks overlap: both must show)
FLIGHTS = [("px4", "PX4 controller", "#6b6a64", 2.4), ("mlp", "MLP", "#2a78d6", 4.6),
           ("jepapi", "WingJEPA", "#1a9a6c", 2.0), ("jepa", "JEPA + MLP head", "#8e44ad", 2.4)]
ORDER = ["jepapi", "mlp", "px4", "jepa"]             # order of the names on the right
INK, MUTED, GRID, LOST, GUST = "#1f1f1e", "#6b6a64", "#e9e8e4", "#c0392b", "#f7e6c4"
SIZE, DPI = (8.4, 5.9), 100
T_SLOW, X_SLOW, X_FAST, RAMP = 4.6, 2.0, 17.0, 1.4   # slow part (s of flight), playback factors, ramp (s of video)
NEAR, FAR = (96.0, 2.0, 140.0), (172.0, 126.0, 535.0)  # map windows: centre forward, centre right, width (m)
TRAIL = 14.0                                         # recent part of the track drawn in full colour (s)
# top view of the aircraft: (forward, right), half outline, unit half length
HALF = [(1.0, 0), (.88, .10), (.45, .13), (.26, 1.15), (-.04, 1.15), (-.08, .13), (-.62, .09), (-.66, .46),
        (-.92, .46), (-.90, 0)]
PLANE = np.array(HALF + [(x, -y) for x, y in HALF[::-1]])


def load(logs, aircraft, controller):
    p = Path(logs) / f"{aircraft}_{controller}.csv"
    d = np.genfromtxt(p, delimiter=",", names=True, dtype=None, encoding="utf8")
    m = json.load(open(p.with_suffix(".json")))
    c, s = math.cos(m["chi0"]), math.sin(m["chi0"])
    dn, de = d["north"] - m["origin"][0], d["east"] - m["origin"][1]
    k = d["t"] >= 0
    f = dict(t=d["t"], x=dn * c + de * s, y=-dn * s + de * c, h=d["h"] - m["h0"], href=d["h_ref"] - m["h0"],
             psi=np.unwrap(d["psi"]) - m["chi0"], phi=np.degrees(d["phi"]), wp=d["wp"],
             gust=(d["gust_e"] != 0) | (d["gust_n"] != 0) | (d["gust_u"] != 0))
    f = {q: v[k] for q, v in f.items()}
    f["lost"] = f["t"][-1] < m["duration"] - 1.0
    return f, np.array(m["waypoints"], float), m["duration"]


def clock(duration, fps):
    """Flight time and playback factor of every frame: slow start, then a smooth ramp to the fast part."""
    t, v, out = 0.0, 0.0, []
    while t < duration:
        u = np.clip((v - T_SLOW / X_SLOW) / RAMP, 0, 1)
        u = u * u * (3 - 2 * u)
        x = X_SLOW * (X_FAST / X_SLOW) ** u
        out.append((t, x, u))
        t, v = t + x / fps, v + 1 / fps
    return out + [(duration, X_FAST, 1.0)]


class Scene:
    def __init__(self, logs, aircraft):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.collections import LineCollection
        from matplotlib.patches import Polygon
        from matplotlib.ticker import MaxNLocator

        self.F = {}
        for c, *_ in FLIGHTS:
            self.F[c], wp, self.duration = load(logs, aircraft, c)
        plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 10.5, "axes.edgecolor": "#b9b8b2",
                             "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                             "axes.spines.top": False, "axes.spines.right": False})
        self.fig = fig = plt.figure(figsize=SIZE, dpi=DPI, facecolor="white")
        self.ax = ax = fig.add_axes([0.075, 0.385, 0.645, 0.53])
        self.axh = axh = fig.add_axes([0.075, 0.085, 0.9, 0.2])
        fig.text(0.02, 0.952, "One circuit in PX4/Gazebo, four controllers", fontsize=15, weight="bold", color=INK)
        self.clock_txt = fig.text(0.975, 0.952, "", fontsize=12, color=INK, ha="right")

        # map
        loop = np.vstack([[0, 0], wp[:3, :2], [0, 0]])
        ax.plot(loop[:, 0], loop[:, 1], ls=(0, (4, 3)), color="#a9a8a1", lw=1.2, zorder=1)
        ax.scatter(loop[:4, 0], loop[:4, 1], s=62, color="white", edgecolor="#8c8b84", lw=1.3, zorder=2)
        ax.set_aspect("equal")
        ax.set(xlabel="forward (m)", ylabel="right (m)")
        ax.xaxis.set_major_locator(MaxNLocator(6, steps=[1, 2, 5, 10]))
        ax.yaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 5, 10]))
        # altitude
        w = self.F["jepapi"]
        axh.set(xlim=(0, self.duration), ylim=(-20, 27), xlabel="time (s)", ylabel="altitude (m)", yticks=[-15, 0, 15],
                xticks=range(0, int(self.duration) + 1, 20))
        on = np.flatnonzero(np.diff(np.r_[0, w["gust"].astype(int), 0]))
        for a, b in zip(on[::2], on[1::2]):
            axh.axvspan(w["t"][a], w["t"][min(b, len(w["t"]) - 1)], color=GUST, lw=0, zorder=0)
        axh.step(w["t"], w["href"], where="post", color="#8c8b84", ls=(0, (4, 3)), lw=1.2, zorder=1)
        H = [plt.Line2D([], [], color="#8c8b84", ls=(0, (4, 3)), lw=1.2, label="target (WingJEPA flight)"),
             plt.Rectangle((0, 0), 1, 1, color=GUST, label="gust")]
        axh.legend(handles=H, loc="lower right", bbox_to_anchor=(1.005, 0.98), ncol=2, frameon=False, fontsize=9.5,
                   labelcolor=MUTED, borderaxespad=0, handlelength=1.8, columnspacing=1.2)
        for q in (ax, axh):
            q.grid(color=GRID, lw=0.8)
            q.set_axisbelow(True)
            q.tick_params(length=0, labelsize=9.5)

        fig.text(0.745, 0.385, "Same aircraft and gusts,\none flight each.\n"
                 "All but PX4: MPPI on a\nlearned world model.",
                 fontsize=9.5, color=MUTED, linespacing=1.35, va="bottom")

        self.art = {}
        for z, (c, label, col, lw) in enumerate(FLIGHTS):
            A = dict(old=ax.plot([], [], color=col, lw=0.6 * lw, alpha=0.3, zorder=3)[0],
                     new=LineCollection([], linewidths=lw, zorder=4 + 0.1 * z, capstyle="round"),
                     plane=Polygon(PLANE, closed=True, facecolor=col, edgecolor="white", lw=0.9, zorder=6 + 0.1 * z),
                     alt=axh.plot([], [], color=col, lw=0.8 * lw, zorder=3 + 0.1 * z)[0],
                     dot=axh.plot([], [], "o", color=col, mec="white", mew=0.8, ms=6.5, zorder=5, clip_on=False)[0],
                     rgb=np.array(matplotlib.colors.to_rgb(col)))
            ax.add_collection(A["new"])
            ax.add_patch(A["plane"])
            y = 0.868 - 0.104 * ORDER.index(c)
            fig.add_artist(plt.Line2D([0.745, 0.768], [y + 0.012] * 2, color=col, lw=4, solid_capstyle="round"))
            fig.text(0.782, y, label, fontsize=12, weight="bold", color=INK)
            A["txt"] = fig.text(0.782, y - 0.037, "", fontsize=10.5, color=MUTED)
            f = self.F[c]
            if f["lost"]:
                A["cross"] = [q.plot(f[u][-1], f[v][-1], "X", ms=ms, color=LOST, mec="white", mew=0.9, zorder=8)[0]
                              for q, u, v, ms in ((ax, "x", "y", 13), (axh, "t", "h", 9))]
            self.art[c] = A

    def draw(self, t, speed, u):
        # camera: from the start of the circuit to the whole circuit
        w = NEAR[2] * (FAR[2] / NEAR[2]) ** u
        v = (w - NEAR[2]) / (FAR[2] - NEAR[2])
        cx, cy = (NEAR[i] + (FAR[i] - NEAR[i]) * v for i in (0, 1))
        box = self.ax.get_position(original=True)
        hgt = w * box.height * SIZE[1] / (box.width * SIZE[0])
        self.ax.set_xlim(cx - w / 2, cx + w / 2)
        self.ax.set_ylim(cy + hgt / 2, cy - hgt / 2)     # right of the course points down: seen from above
        size = 0.036 * w
        self.clock_txt.set_text(f"t = {t:.1f} s   (played {speed:.0f}x)")
        for c, A in self.art.items():
            f = self.F[c]
            n = max(int(np.searchsorted(f["t"], t + 1e-6)), 1)
            over = f["lost"] and t >= f["t"][-1]
            k = np.interp(t, f["t"], np.arange(len(f["t"])))
            at = {q: np.interp(k, np.arange(len(f["t"])), f[q]) for q in ("x", "y", "h", "psi")}
            X, Y = np.r_[f["x"][:n], at["x"]], np.r_[f["y"][:n], at["y"]]
            T = np.r_[f["t"][:n], t]
            A["old"].set_data(X, Y)
            i = 0 if f["lost"] else int(np.searchsorted(T, t - TRAIL))
            i = min(i, len(X) - 2)
            step = max(1, (len(X) - i) // 60)
            j = np.unique(np.r_[np.arange(i, len(X), step), len(X) - 1])
            P = np.c_[X[j], Y[j]]
            fade = np.clip((T[j][1:] - (t - TRAIL)) / (0.6 * TRAIL), 0, 1) if not f["lost"] else np.ones(len(j) - 1)
            A["new"].set_segments([P[m:m + 3] for m in range(len(P) - 1)])
            A["new"].set_color(np.c_[np.tile(A["rgb"], (len(fade), 1)), fade])
            A["alt"].set_data(np.minimum(T, f["t"][-1]), np.r_[f["h"][:n], at["h"]])
            A["dot"].set_data([t], [at["h"]])
            co, si = math.cos(at["psi"]), math.sin(at["psi"])
            A["plane"].set_xy(size * PLANE @ np.array([[co, si], [-si, co]]) + [at["x"], at["y"]])
            for q in ("plane", "dot"):
                A[q].set_visible(not over)
            for q in A.get("cross", []):
                q.set_visible(over)
            if over:
                bank = abs(f["phi"][-1])
                A["txt"].set(text=f"lost at {f['t'][-1]:.1f} s, bank {bank:.0f}\N{DEGREE SIGN}", color=LOST)
            else:
                wp = int(f["wp"][n - 1])
                state = f"{t:.0f} s flown" if t >= self.duration else "flying"
                A["txt"].set(text=f"{state}, {wp} waypoint{'s' * (wp != 1)}", color=MUTED)

    def image(self):
        from PIL import Image
        self.fig.canvas.draw()
        return Image.fromarray(np.asarray(self.fig.canvas.buffer_rgba())[..., :3].copy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default=str(ROOT / "results" / "px4_gazebo_logs"))
    ap.add_argument("--aircraft", default="nominal", choices=["nominal", "heavy"])
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--hold", type=float, default=1.6, help="time the last frame stays on screen (s)")
    ap.add_argument("--colors", type=int, default=96)
    ap.add_argument("--stills", type=float, nargs="*", help="flight times (s): write these frames as PNG and stop")
    ap.add_argument("--out", default=str(ROOT / "docs" / "figures" / "sitl_comparison.gif"))
    a = ap.parse_args()
    from PIL import Image

    sc = Scene(a.logs, a.aircraft)
    frames = clock(sc.duration, a.fps)
    if a.stills:
        out = Path(a.out)
        for t in a.stills:
            sc.draw(*min(frames, key=lambda f: abs(f[0] - t)))
            sc.image().save(out.with_name(f"{out.stem}_{t:g}.png"))
        return
    im = []
    for f in frames:
        sc.draw(*f)
        im.append(sc.image())
    # one palette for the whole clip, no dithering: flat colours stay flat and the file stays small
    pick = im[:: max(1, len(im) // 12)] + [im[-1]]
    sheet = Image.new("RGB", (im[0].width, im[0].height * len(pick)))
    for i, x in enumerate(pick):
        sheet.paste(x, (0, i * x.height))
    pal = sheet.quantize(a.colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    rgb = np.array(pal.getpalette()).reshape(-1, 3)
    rgb[rgb.min(1) >= 249] = 255                         # the background stays pure white
    pal.putpalette(rgb.ravel().tolist())
    im = [x.quantize(palette=pal, dither=Image.Dither.NONE) for x in im]
    dt = round(100 / a.fps) * 10
    im[0].save(a.out, save_all=True, append_images=im[1:], duration=[dt] * (len(im) - 1) + [int(1000 * a.hold)], loop=0,
               optimize=False)
    print(f"written {a.out}: {len(im)} frames, {(dt * (len(im) - 1)) / 1000 + a.hold:.1f} s, "
          f"{Path(a.out).stat().st_size / 1e6:.1f} MB, {im[0].width} x {im[0].height}")


if __name__ == "__main__":
    main()
