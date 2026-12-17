"""Figure 1 of the README: how one row of the orbit catalogue is made, from the scans of the satellite to the fitted
orbit.

A small simulation, meant as an illustration. One star with an unseen companion is observed by Gaia about 70 times
over the 5.5 years of data of the fourth data release. On the sky, the star moves in a straight line (its proper
motion), traces a yearly loop (its parallax, the reflection of the orbit of the Earth) and wobbles around the centre
of mass it shares with the companion. The wobble is a few hundredths of the whole motion. The animation has four
parts, labelled (a) to (d) in the headings so that the text of the README can refer to them.

1. (a) The satellite spins and its two telescopes sweep the sky. Every time one of them passes over the star, a
   position is measured and appears in (b), with the time in years.
2. (b) The single-star model, a straight line plus the parallax loop, is fitted to the positions by least squares
   and drawn through them.
3. (c) What the single-star model leaves, the residuals, is the wobble. A Keplerian orbit is fitted to it.
4. (d) The fitted orbit becomes one row of the catalogue, with its parameters and the diagnostics of the fit,
   among the rows of many other stars. Nothing in the row says whether the orbit is real.

All numbers are simulated, none comes from Gaia. Drawn for the light and the dark themes of GitHub.

    python docs/make_data_animation.py --theme dark
"""

__author__ = 'Carles Cantero'

import argparse

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle, Wedge  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.optimize import least_squares  # noqa: E402

YEARS, N_EPOCHS, SEED = 5.5, 72, 3  # time span of the data, positions of the star, seed of the simulation
MU, PARALLAX = (8.0, -3.5), 7.0  # proper motion (mas / yr) and parallax (mas)
ORBIT = dict(P=1.7, e=0.35, a=1.4, i=50.0, omega=40.0, Omega=110.0, tp=0.4)  # the companion (yr, mas, degrees)
NOISE = 0.12  # error of one position (mas)
FOV_ANGLE = 106.5  # the angle between the two telescopes of Gaia (degrees)
SCAN_STEPS, FADE_STEPS, MOVE_STEPS = 24, 6, 9  # pictures of the scanning, of a fade, of the move from (b) to (c)
SLOW_MS, PAUSE_MS, HOLD_MS = 190, 1800, 5000  # duration of the pictures of the animation
STAR, ORANGE = "#fcffa4", "#f8a53a"
THEMES = {  # light for the light theme of GitHub, dark for its dark theme (background #0d1117)
    "light": dict(bg="white", title="black", text="0.15", line="0.2", off="0.75", dash="0.78", sub="#59636e",
                  card="#f6f8fa", border="#d0d7de", accent="#1f6feb", mark="#0b7fa6", ray="#c99a06", dot="0.15",
                  sky="#eef1f4", fit="#d1495b"),
    "dark": dict(bg="#0d1117", title="#e6edf3", text="#e6edf3", line="#8b949e", off="#484f58", dash="#484f58",
                 sub="#8b949e", card="#161b22", border="#30363d", accent="#1f6feb", mark="#7fe3ff", ray="#fcffa4",
                 dot="#e6edf3", sky="#0d1117", fit="#ff7b72"),
}
T = dict(THEMES["light"])


def kepler(t, P, e, a, i, omega, Omega, tp):
    """Position (mas) of the photocentre around the centre of mass at times ``t`` (years), on the sky (east, north)."""
    M = 2 * np.pi * (np.asarray(t) - tp) / P
    E = M.copy()
    for _ in range(30):  # Newton iterations of Kepler's equation
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    x, y = a * (np.cos(E) - e), a * np.sqrt(1 - e**2) * np.sin(E)  # in the plane of the orbit
    w, W, inc = np.radians(omega), np.radians(Omega), np.radians(i)
    xr, yr = x * np.cos(w) - y * np.sin(w), (x * np.sin(w) + y * np.cos(w)) * np.cos(inc)
    return xr * np.cos(W) - yr * np.sin(W), xr * np.sin(W) + yr * np.cos(W)


def parallax_factors(t):
    """Simplified parallax factors (east, north) of a star at mid ecliptic latitude, one loop per year."""
    return np.sin(2 * np.pi * t), 0.55 * np.cos(2 * np.pi * t)


def single_star(t, coef):
    """The single-star model, position + proper motion + parallax, with ``coef`` = (x0, y0, mu_x, mu_y, parallax)."""
    fx, fy = parallax_factors(t)
    return coef[0] + coef[2] * t + coef[4] * fx, coef[1] + coef[3] * t + coef[4] * fy


def observe():
    """The epochs, the positions measured, the single-star fit, its residuals and the Keplerian fit of them."""
    rng = np.random.default_rng(SEED)
    # Gaia sees a star in visits a few weeks or months apart, a few transits each
    visits = np.sort(rng.uniform(0, YEARS, N_EPOCHS // 3))
    t = np.sort(np.concatenate([v + rng.uniform(0, 0.02, 3) for v in visits]))[:N_EPOCHS]
    wx, wy = kepler(t, **ORBIT)
    sx, sy = single_star(t, (0.0, 0.0, *MU, PARALLAX))
    x, y = sx + wx + rng.normal(0, NOISE, t.size), sy + wy + rng.normal(0, NOISE, t.size)
    fx, fy = parallax_factors(t)
    zero, one = np.zeros_like(t), np.ones_like(t)
    design = np.block([[one[:, None], zero[:, None], t[:, None], zero[:, None], fx[:, None]],
                       [zero[:, None], one[:, None], zero[:, None], t[:, None], fy[:, None]]])
    coef = np.linalg.lstsq(design, np.concatenate([x, y]), rcond=None)[0]
    mx, my = single_star(t, coef)
    rx, ry = x - mx, y - my

    def resid(p):  # the Keplerian orbit and the single-star model, fitted together to the positions
        P, e, a, i, w, W, tp = p[:7]
        ox, oy = kepler(t, P, e, a, i, w, W, tp)
        qx, qy = single_star(t, p[7:])
        return np.concatenate([x - qx - ox, y - qy - oy]) / NOISE

    start = [ORBIT[k] * 1.05 for k in ("P", "e", "a", "i", "omega", "Omega", "tp")] + list(coef)
    fit = least_squares(resid, start, bounds=([0.2, 0, 0, 0, -360, -360, -5] + [-np.inf] * 5,
                                              [20, 0.95, 20, 180, 360, 360, 5] + [np.inf] * 5))
    chi2r = float(np.sum(fit.fun**2) / (2 * t.size - fit.x.size))
    return t, x, y, (mx, my), (rx, ry), fit.x, chi2r


def main(out):
    t, x, y, model, residual, params, chi2r = observe()
    orbit = dict(zip(("P", "e", "a", "i", "omega", "Omega", "tp"), params[:7]))
    single = params[7:]
    rng = np.random.default_rng(1)

    margin, inch = 0.1, 15.6 / 1870  # inches, and inches per unit of the drawing
    xlim, ylim = (-275, 1990), (-120, 560)
    width, height = inch * (xlim[1] - xlim[0]), inch * (ylim[1] - ylim[0])
    fig = plt.figure(figsize=(width, height), facecolor=T["bg"])
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    fig.patches.append(FancyBboxPatch((margin, margin), width - 2 * margin, height - 2 * margin,
                                      boxstyle="round,pad=0,rounding_size=0.12", transform=fig.dpi_scale_trans,
                                      fc=T["card"], ec=T["border"], lw=1.2, zorder=-1))

    sky_c, sky_r = np.array([-20.0, 210.0]), 175.0  # (a)
    b_c, b_h = np.array([480.0, 210.0]), 175.0  # (b), a square of half side b_h
    c_c, c_h = np.array([935.0, 210.0]), 150.0  # (c)
    table_x = 1185.0  # (d), left edge of the table
    head_y, state_y = 435.0, 0.0

    # the sky positions of (b) in drawing units, the whole path fills the square
    span = max(np.ptp(x), np.ptp(y)) * 1.12
    b_scale, b_mid = 2 * b_h / span, np.array([(x.max() + x.min()) / 2, (y.max() + y.min()) / 2])
    c_scale = c_h / (1.35 * orbit["a"] * (1 + orbit["e"]))

    def to_b(px, py):
        return b_c[0] + (np.asarray(px) - b_mid[0]) * b_scale, b_c[1] + (np.asarray(py) - b_mid[1]) * b_scale

    def to_c(px, py):
        return c_c[0] + np.asarray(px) * c_scale, c_c[1] + np.asarray(py) * c_scale

    field = rng.uniform(-1, 1, (140, 2))  # the stars of the sky in (a)
    field = field[np.hypot(*field.T) < 0.95] * sky_r + sky_c
    target = sky_c + sky_r * 0.62 * np.array([np.cos(np.radians(52)), np.sin(np.radians(52))])
    target_angle = 52.0

    def heading(xc, text, on):
        ax.text(xc, head_y, text, fontsize=14, fontweight="bold", ha="center", va="bottom",
                color=T["title"] if on else T["off"])

    def state(xc, text, on):
        ax.text(xc, state_y, text, fontsize=12, ha="center", va="top", color=T["text"] if on else T["off"],
                linespacing=1.25)

    def satellite(c):
        """Gaia seen from the side, its sunshield and the service module with the two telescopes above."""
        line = dict(ec=T["sub"], lw=1.4, zorder=40)
        ax.add_patch(Ellipse(c + [0, -10], 96, 22, fc=T["card"], **line))  # the sunshield
        ax.add_patch(Rectangle(c + [-17, -8], 34, 30, fc=T["card"], **line))  # the payload
        ax.add_patch(Ellipse(c + [0, 22], 34, 9, fc=T["card"], **line))

    def sky(angle, flash):
        ax.add_patch(plt.Circle(sky_c, sky_r, fc=T["sky"], ec=T["border"], lw=1.2, zorder=1))
        ax.scatter(*field.T, s=4, color=T["sub"], lw=0, zorder=2)
        for k, a in enumerate((angle, angle + FOV_ANGLE)):  # the two fields of view
            ax.add_patch(Wedge(sky_c, sky_r, a - 4, a + 4, fc=T["ray"], ec="none", alpha=0.35, zorder=3))
            end = sky_c + sky_r * np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])
            ax.plot(*zip(sky_c, end), color=T["ray"], lw=1.2, zorder=4)
        ax.plot(*target, marker="*", markersize=20 if flash else 15, color=STAR, mec=ORANGE, zorder=30)
        if flash:
            ax.add_patch(plt.Circle(target, 19, fc="none", ec=T["ray"], lw=1.6, zorder=29))
        satellite(sky_c)
        ax.text(*(sky_c + [0, -sky_r - 22]), "spin every 6 hours, telescopes 106.5\N{DEGREE SIGN} apart",
                fontsize=11, ha="center", va="top", color=T["sub"])

    def frame_b(n, with_model, on):
        ax.add_patch(Rectangle(b_c - b_h, 2 * b_h, 2 * b_h, fc=T["sky"], ec=T["border"], lw=1.2, zorder=1))
        if n:
            ax.scatter(*to_b(x[:n], y[:n]), s=16, color=T["dot"], lw=0, zorder=10, alpha=1.0 if on else 0.35)
        if with_model > 0:
            tt = np.linspace(0, YEARS, 600)
            mx, my = single_star(tt, single)
            ax.plot(*to_b(mx, my), color=T["accent"], lw=1.8, alpha=with_model, zorder=9)
        bar = 10 * b_scale  # a scale bar of 10 mas
        x0, y0 = b_c[0] + b_h - 20 - bar, b_c[1] - b_h + 18
        ax.plot([x0, x0 + bar], [y0, y0], color=T["sub"], lw=2, zorder=12)
        ax.text(x0 + bar / 2, y0 + 6, "10 mas", fontsize=10, ha="center", va="bottom", color=T["sub"], zorder=12)

    def frame_c(points, ellipse, on):
        ax.add_patch(Rectangle(c_c - c_h, 2 * c_h, 2 * c_h, fc=T["sky"], ec=T["border"], lw=1.2, zorder=1))
        ax.plot(*c_c, marker="+", markersize=10, color=T["sub"], zorder=5)
        if points is not None:
            ax.scatter(*points, s=16, color=T["dot"], lw=0, zorder=10, alpha=1.0 if on else 0.35)
        if ellipse > 0:
            tt = np.linspace(0, orbit["P"] * ellipse, 400) + orbit["tp"]
            ax.plot(*to_c(*kepler(tt, **orbit)), color=T["fit"], lw=2.0, zorder=11)
        bar = 1 * c_scale
        x0, y0 = c_c[0] + c_h - 18 - bar, c_c[1] - c_h + 18
        ax.plot([x0, x0 + bar], [y0, y0], color=T["sub"], lw=2, zorder=12)
        ax.text(x0 + bar / 2, y0 + 6, "1 mas", fontsize=10, ha="center", va="bottom", color=T["sub"], zorder=12)

    snr = orbit["a"] / NOISE * np.sqrt(t.size / 2)
    columns = ["P (d)", "e", "a₀ (mas)", "S/N", "χ²ᵣ", "…", "real?"]
    col_x = table_x + np.array([0, 85, 160, 280, 365, 445, 505]) + 20
    ours = [f"{orbit['P'] * 365.25:.0f}", f"{orbit['e']:.2f}", f"{orbit['a']:.2f}", f"{snr:.0f}", f"{chi2r:.2f}",
            "…", "?"]
    others = []
    for _ in range(6):
        others.append([f"{10 ** rng.uniform(0.7, 3.3):.0f}", f"{rng.beta(1.2, 3):.2f}", f"{10 ** rng.uniform(-1.3, 0.3):.2f}",
                       f"{10 ** rng.uniform(0.6, 1.8):.0f}", f"{rng.normal(1.15, 0.2):.2f}", "…", "?"])

    def table(rows):
        top_y, step = 375.0, 34.0
        if rows == 0:
            ax.plot(*(np.array([[0, 1, 1, 0, 0], [0, 0, 1, 1, 0]]) * [[590], [300]] + [[table_x], [top_y - 300 + 20]]),
                    color=T["dash"], lw=1.1, ls=(0, (4, 3)))
            return
        for cx, name in zip(col_x, columns):
            ax.text(cx, top_y, name, fontsize=12, fontweight="bold", ha="left", va="center", color=T["title"])
        ax.plot([table_x, table_x + 590], [top_y - 17, top_y - 17], color=T["line"], lw=1.0)
        lines = [ours] + others
        for r, values in enumerate(lines[:rows]):
            ty = top_y - step * (r + 1)
            first = r == 0
            for k, (cx, v) in enumerate(zip(col_x, values)):
                colour = T["accent"] if k == len(values) - 1 else (T["title"] if first else T["sub"])
                ax.text(cx, ty, v, fontsize=12, ha="left", va="center", color=colour,
                        fontweight="bold" if first or k == len(values) - 1 else "normal")
            if first:
                ax.add_patch(FancyBboxPatch((table_x + 4, ty - 14), 582, 28, boxstyle="round,pad=0,rounding_size=6",
                                            fc="none", ec=T["fit"], lw=1.5))
        if rows > len(lines) - 1:
            ax.text(table_x + 295, top_y - step * (len(lines) + 1) - 6, "⋮\nhundreds of thousands of stars",
                    fontsize=12, ha="center", va="center", color=T["sub"], linespacing=1.3)

    def picture(part, n=0, angle=0.0, flash=False, model=0.0, move=0.0, ellipse=0.0, rows=0):
        for artist in ax.patches + ax.lines + ax.texts + ax.collections:
            artist.remove()
        ax.add_patch(plt.Circle((-215, 515), 19, color=T["accent"], zorder=400))
        ax.text(-215, 515, "1", fontsize=17, fontweight="bold", ha="center", va="center", color="white", zorder=401)
        ax.text(-180, 515, "Where the data come from", fontsize=21, fontweight="bold", ha="left", va="center",
                color=T["title"])
        ax.text(-180, 478, "one star observed by Gaia, from its positions on the sky to one row of the orbit catalogue",
                fontsize=13.5, ha="left", va="center", color=T["sub"])
        heading(sky_c[0], "(a) Gaia scans the sky", part == 1)
        heading(b_c[0], "(b) Positions of the star", part in (1, 2))
        heading(c_c[0], "(c) The wobble", part == 3)
        heading(table_x + 295, "(d) The orbit catalogue", part == 4)
        sky(angle, flash)
        state(b_c[0], f"{n} positions in {t[max(n - 1, 0)] if n else 0:.1f} years\n"
                      "proper motion, parallax and a wobble" if part == 1 else
              "the single-star model fitted (line),\nstraight line plus the yearly parallax loop", part in (1, 2))
        frame_b(n, model, part in (1, 2))
        state(c_c[0], "what the single-star model leaves,\na Keplerian orbit fitted to it", part == 3)
        if part >= 3:
            sx, sy = to_b(x, y)
            cx, cy = to_c(*residual)
            pts = (sx + (cx - sx) * move, sy + (cy - sy) * move)
            frame_c(pts if move >= 1 else None, ellipse, True)
            if move < 1:
                ax.scatter(*pts, s=16, color=T["dot"], lw=0, zorder=60)
        else:
            frame_c(None, 0.0, False)
        if part == 3 and ellipse >= 1 or part == 4:
            ax.text(c_c[0], c_c[1] + c_h - 14, f"P = {orbit['P'] * 365.25:.0f} d,  e = {orbit['e']:.2f}", fontsize=11,
                    ha="center", va="top", color=T["fit"], fontweight="bold", zorder=12)
        table(rows)
        state(table_x + 295, "one row per star, the fitted orbit and\nthe diagnostics of the fit, real or spurious?",
              part == 4)
        if part >= 3:
            ax.add_patch(FancyArrowPatch((b_c[0] + b_h + 8, b_c[1]), (c_c[0] - c_h - 8, c_c[1]), arrowstyle="-|>",
                                         mutation_scale=18, lw=1.8, color=T["sub"], zorder=20))
        if part == 4:
            ax.add_patch(FancyArrowPatch((c_c[0] + c_h + 8, c_c[1]), (table_x - 6, 340), arrowstyle="-|>",
                                         mutation_scale=18, lw=1.8, color=T["sub"], zorder=20,
                                         connectionstyle="arc3,rad=0.2"))
        fig.canvas.draw()
        return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())

    colours = [np.repeat(np.linspace(0, 1, 160)[:, None], 3, axis=1),
               matplotlib.colors.to_rgba_array([STAR, ORANGE, "white"])[:, :3],
               matplotlib.colors.to_rgba_array([T[k] for k in THEMES["light"]])[:, :3]]
    for k in ("accent", "fit", "ray", "mark"):  # the blends of the marks with the backgrounds
        for base in ("card", "sky"):
            c0, c1 = matplotlib.colors.to_rgb(T[k]), matplotlib.colors.to_rgb(T[base])
            colours.append(np.array([np.add(np.multiply(c0, f), np.multiply(c1, 1 - f)) for f in np.linspace(0.15, 0.85, 5)]))
    colours = np.concatenate(colours)[:256]
    palette = Image.new("P", (1, 1))
    palette.putpalette((colours * 255).round().astype(np.uint8).ravel().tolist())

    pictures, durations = [], []

    def show(duration, *args, **kwargs):
        pictures.append(picture(*args, **kwargs).quantize(palette=palette, dither=Image.Dither.NONE))
        durations.append(duration)

    show(1500, 1, angle=0.0)
    counts = np.linspace(0, t.size, SCAN_STEPS + 1).round().astype(int)[1:]
    for k, n in enumerate(counts):  # part 1, the telescopes sweep the sky and the positions come in
        angle = target_angle - (0 if k % 2 == 0 else FOV_ANGLE)  # one telescope or the other passes over the star
        show(150, 1, n=0 if k == 0 and n == 0 else n, angle=angle - 25, flash=False)
        show(260, 1, n=n, angle=angle, flash=True)
    durations[-1] = PAUSE_MS
    for f in np.linspace(0, 1, FADE_STEPS)[1:]:  # part 2, the single-star model
        show(SLOW_MS, 2, n=t.size, angle=target_angle - 40, model=f)
    durations[-1] = PAUSE_MS * 1.5
    for m in np.linspace(0, 1, MOVE_STEPS)[1:]:  # part 3, the residuals move to (c) and the orbit is fitted
        show(SLOW_MS, 3, n=t.size, angle=target_angle - 40, model=1.0, move=m)
    for f in np.linspace(0, 1, 8)[1:]:
        show(SLOW_MS, 3, n=t.size, angle=target_angle - 40, model=1.0, move=1.0, ellipse=f)
    durations[-1] = PAUSE_MS * 1.5
    for r in range(1, 9):  # part 4, the row of the star among the others
        show(PAUSE_MS if r == 1 else 350, 4, n=t.size, angle=target_angle - 40, model=1.0, move=1.0, ellipse=1.0,
             rows=r)
    durations[-1] = HOLD_MS

    pictures[0].save(out, save_all=True, append_images=pictures[1:], duration=durations, optimize=True)
    print(out, f"{len(pictures)} pictures, {sum(durations) / 1000:.0f} s, {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--theme", default="light", choices=("light", "dark"))
    args = ap.parse_args()
    T.update(THEMES[args.theme])
    dark = "_dark" if args.theme == "dark" else ""
    (Path(__file__).parent / "figures").mkdir(exist_ok=True)
    main(Path(__file__).parent / "figures" / f"gaia_data{dark}.gif")
