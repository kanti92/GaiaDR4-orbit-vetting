"""Figures 2 to 6 of the README: why threshold cuts fail, the labels, PU bagging with anchored negatives, the
calibration and the output of the scorer.

Everything is computed by the package on its synthetic sample (gaiavet.synthetic), none of it comes from Gaia. The
synthetic sample knows which rows are real orbits, which a real table never does, and the figures use that truth
only to show what the method cannot see.

- Figure 2 (cuts.gif). (a) A spurious fit, a companion on a 40-year orbit seen for 5.5 years, whose arc is fitted
  by a much shorter orbit. (b) The rows of the table in the plane of two quality indicators, a wide and a tight
  threshold selection, and what they keep and lose.
- Figure 3 (labels.gif). (a) Radial velocity makes the labels, a curve that agrees with the Gaia orbit (positive)
  and a slow drift where Gaia fitted an orbit (negative). (b) The three label sets in the plane of (Fig. 2b).
  (c) What the unlabelled set holds.
- Figure 4 (pu_bagging.gif). Bag after bag, (a) the training set of the bag, the positives against the anchored
  negatives and a random draw of unlabelled rows, (b) the out-of-bag score of the unlabelled rows averaged over the
  bags so far, (c) its distribution for the real and the spurious rows.
- Figure 5 (calibration.gif). (a) The held-out scores of the labelled rows, (b) the Platt calibration from score to
  p_real, (c) completeness against contamination as the threshold on p_real moves.
- Figure 6 (orbital_planes.png). The unlabelled rows in three planes of orbital parameters coloured by p_real.

Each figure is drawn for the light and the dark themes of GitHub, in one run (a few minutes on a laptop).

    python docs/make_method_animations.py
"""

__author__ = 'Carles Cantero'

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

from gaiavet import features, labels, make_synthetic_sample, pu  # noqa: E402

N_SOURCES, SEED, N_BAGS = 10000, 0, 50
SHOWN_BAGS = (1, 2, 3, 4, 5, 6, 8, 10, 13, 16, 20, 25, 30, 40, 50)  # the bags drawn in Figure 4
WIDE, TIGHT = (5.0, -3.0), (12.0, -5.0)  # the threshold cuts of Figure 2, astrometric S/N above, log10 FAP below
SLOW_MS, PAUSE_MS, HOLD_MS = 190, 1800, 5000
ORANGE = "#f0883e"
THEMES = {
    "light": dict(bg="white", title="black", text="0.15", line="0.2", off="0.75", dash="0.78", sub="#59636e",
                  card="#f6f8fa", border="#d0d7de", accent="#1f6feb", dot="0.15", sky="#eef1f4", grey="0.72",
                  pos="#1a7f37", neg="#cf222e"),
    "dark": dict(bg="#0d1117", title="#e6edf3", text="#e6edf3", line="#8b949e", off="#484f58", dash="#484f58",
                 sub="#8b949e", card="#161b22", border="#30363d", accent="#1f6feb", dot="#e6edf3", sky="#0d1117",
                 grey="#3d444d", pos="#3fb950", neg="#ff7b72"),
}
T = dict(THEMES["light"])
OUT = Path(__file__).parent / "figures"


# --------------------------------------------------------------------------------------------------------------------
# The computation, once for both themes
# --------------------------------------------------------------------------------------------------------------------
def compute():
    s = make_synthetic_sample(n_sources=N_SOURCES, seed=SEED)
    orbit, drift, flat = (labels.filter_anchors(s[k]) for k in ("orbit", "drift", "flat"))
    df = features.add_derived_features(s["table"])
    df["truth"] = s["truth"].to_numpy()
    df = features.physical_cut(df, "kep.0.fmass", 0, 1)
    df = features.clean_table(df, keep=features.DEFAULT_FEATURES + ["truth"])
    df = labels.build_labels(df, orbit, {"drift": drift, "flat": flat}, tol=0.15, as_frac=1.0)
    P, N, U = labels.index_sets(df)
    X = features.feature_matrix(df, features.DEFAULT_FEATURES)
    fam = pu.make_families(X)
    bags = []  # the draw of every bag and the running out-of-bag score after it
    s_sum, c_sum = np.zeros(len(df)), np.zeros(len(df))
    for b in range(N_BAGS):
        sb, cb = pu.run_pu_bagging(fam, P, U, U, N_anchor=N, n_bags=1, seed0=b)
        s_sum, c_sum = s_sum + sb, c_sum + cb
        if b + 1 in SHOWN_BAGS:
            draw = np.random.RandomState(b).choice(U, size=len(P), replace=True)  # the draw of run_pu_bagging
            bags.append((b + 1, draw, pu.bagged_score(s_sum, c_sum)))
    score = pu.bagged_score(s_sum, c_sum)
    pos = pu.cv_positives(fam, P, U, N)
    neg = pu.cv_negatives(fam, P, U, N)
    cal = pu.fit_calibration(pos["held"], neg["held"])
    p_pos, p_neg = pu.honest_calibration(pos["held"], neg["held"])
    curve = pu.completeness_contamination(p_pos, p_neg)
    print(f"{len(df)} rows, P {len(P)}, N {len(N)}, U {len(U)}, AUROC {pos['auroc']:.3f}")
    final = bags[-1][2]
    top = max(np.histogram(final[U][np.isfinite(final[U]) & m], np.linspace(0, 1, 41))[0].max()
              for m in (df["truth"].to_numpy(bool)[U], ~df["truth"].to_numpy(bool)[U]))
    return dict(df=df, P=P, N=N, U=U, bags=bags, score=score, held_pos=pos["held"], held_neg=neg["held"], cal=cal,
                p_real=pu.apply_calibration(cal, score), curve=curve, hist_top=1.08 * top)


def alias_example():
    """A companion on a 40-year orbit seen for 5.5 years along one axis, and the best orbit shorter than the data
    fitted to it together with a straight line (the proper motion absorbs the rest)."""
    rng = np.random.default_rng(7)
    period, amp, span = 40.0, 6.0, 5.5
    t = np.sort(rng.uniform(0, span, 60))

    def truth(tt):
        return amp * np.sin(2 * np.pi * (tt + 7.25) / period)

    y = truth(t) + rng.normal(0, 0.12, t.size)
    best = None
    for p in np.linspace(0.5, span, 500):  # linear least squares at every trial period
        A = np.c_[np.ones_like(t), t, np.sin(2 * np.pi * t / p), np.cos(2 * np.pi * t / p)]
        coef, res = np.linalg.lstsq(A, y, rcond=None)[:2]
        chi2 = float(res[0]) if res.size else np.inf
        if best is None or chi2 < best[0]:
            best = (chi2, p, coef)
    _, p_fit, coef = best

    def fitted(tt):
        return coef[0] + coef[1] * tt + coef[2] * np.sin(2 * np.pi * tt / p_fit) + coef[3] * np.cos(2 * np.pi * tt / p_fit)

    return dict(t=t, y=y, truth=truth, fitted=fitted, period=period, p_fit=p_fit, span=span,
                orbit_amp=float(np.hypot(coef[2], coef[3])))


# --------------------------------------------------------------------------------------------------------------------
# Drawing helpers
# --------------------------------------------------------------------------------------------------------------------
INCH = 15.6 / 1870
XLIM = (-275, 1990)


class Card:
    """A figure of the README, a card with a numbered title, drawn in units of the drawing (as Figure 1)."""

    def __init__(self, height, number, title, subtitle):
        self.height, self.number, self.title, self.subtitle = height, number, title, subtitle
        width = INCH * (XLIM[1] - XLIM[0])
        self.fig = plt.figure(figsize=(width, INCH * height), facecolor=T["bg"])
        self.ax = self.fig.add_axes((0, 0, 1, 1))
        self.ax.set_xlim(*XLIM)
        self.ax.set_ylim(0, height)
        self.ax.axis("off")
        self.fig.patches.append(FancyBboxPatch((0.1, 0.1), width - 0.2, INCH * height - 0.2,
                                               boxstyle="round,pad=0,rounding_size=0.12",
                                               transform=self.fig.dpi_scale_trans, fc=T["card"], ec=T["border"],
                                               lw=1.2, zorder=-1))
        self.panels = []

    def panel(self, x0, y0, w, h):
        """Axes covering the box (x0, y0, w, h) in units of the drawing."""
        f = ((x0 - XLIM[0]) / (XLIM[1] - XLIM[0]), y0 / self.height, w / (XLIM[1] - XLIM[0]), h / self.height)
        a = self.fig.add_axes(f)
        self.panels.append(a)
        return a

    def clear(self):
        for artist in self.ax.patches + self.ax.lines + self.ax.texts + self.ax.collections:
            artist.remove()
        for a in self.panels:
            a.clear()
            style(a)
        top = self.height - 45
        self.ax.add_patch(plt.Circle((-215, top), 19, color=T["accent"], zorder=400))
        self.ax.text(-215, top, self.number, fontsize=17, fontweight="bold", ha="center", va="center", color="white",
                     zorder=401)
        self.ax.text(-180, top, self.title, fontsize=21, fontweight="bold", ha="left", va="center", color=T["title"])
        self.ax.text(-180, top - 37, self.subtitle, fontsize=13.5, ha="left", va="center", color=T["sub"])

    def heading(self, x, y, text, on=True):
        self.ax.text(x, y, text, fontsize=14, fontweight="bold", ha="center", va="bottom",
                     color=T["title"] if on else T["off"])

    def state(self, x, y, text, on=True):
        self.ax.text(x, y, text, fontsize=12, ha="center", va="top", color=T["text"] if on else T["off"],
                     linespacing=1.25)

    def image(self):
        self.fig.canvas.draw()
        return Image.fromarray(np.asarray(self.fig.canvas.buffer_rgba())[..., :3].copy())


def style(a):
    a.set_facecolor(T["sky"])
    for sp in a.spines.values():
        sp.set_color(T["border"])
    a.tick_params(colors=T["sub"], labelsize=10, length=3)
    a.xaxis.label.set_color(T["sub"])
    a.yaxis.label.set_color(T["sub"])


def make_palette():
    colours = [plt.get_cmap("viridis")(np.linspace(0, 1, 96))[:, :3], np.repeat(np.linspace(0, 1, 96)[:, None], 3, axis=1),
               matplotlib.colors.to_rgba_array([ORANGE, "white"])[:, :3],
               matplotlib.colors.to_rgba_array([T[k] for k in THEMES["light"]])[:, :3]]
    for k in ("pos", "neg", "accent"):  # blends of the marks with the backgrounds
        for base in ("card", "sky"):
            c0, c1 = matplotlib.colors.to_rgb(T[k]), matplotlib.colors.to_rgb(T[base])
            colours.append(np.array([np.add(np.multiply(c0, f), np.multiply(c1, 1 - f)) for f in (0.25, 0.5, 0.75)]))
    colours = np.concatenate(colours)[:256]
    palette = Image.new("P", (1, 1))
    palette.putpalette((colours * 255).round().astype(np.uint8).ravel().tolist())
    return palette


def save(path, pictures, durations):
    """Write a GIF played once, every picture on the common palette."""
    palette = make_palette()
    pictures = [p.quantize(palette=palette, dither=Image.Dither.NONE) for p in pictures]
    pictures[0].save(path, save_all=True, append_images=pictures[1:], duration=durations, optimize=True)
    print(path.name, f"{len(pictures)} pictures, {sum(durations) / 1000:.0f} s, {path.stat().st_size / 1e6:.1f} MB")


def quality_plane(a, df, idx, colour, size=5, alpha=1.0, zorder=2, **kw):
    """Rows ``idx`` in the plane astrometric S/N (log) against the significance of the period, -log10 FAP (log)."""
    x = df["kep.0.snr_as"].to_numpy()[idx]
    y = -df["perio.0.log10fap"].to_numpy()[idx]
    a.scatter(x, y, s=size, color=colour, lw=0, alpha=alpha, zorder=zorder, **kw)


def plane_axes(a):
    a.set_xscale("log")
    a.set_xlim(0.8, 150)
    a.set_ylim(0, 24)
    a.set_xlabel("astrometric S/N of the orbit", fontsize=11)
    a.set_ylabel("significance of the period, \N{MINUS SIGN}log₁₀ FAP", fontsize=11)


# --------------------------------------------------------------------------------------------------------------------
# Figure 2, why threshold cuts fail
# --------------------------------------------------------------------------------------------------------------------
def figure_cuts(r, al, suffix):
    df = r["df"]
    every = np.arange(len(df))
    truth = df["truth"].to_numpy(bool)
    snr, fap = df["kep.0.snr_as"].to_numpy(), df["perio.0.log10fap"].to_numpy()
    card = Card(660, "2", "Why threshold cuts fail",
                "a spurious fit, and two threshold selections on the synthetic sample of the package")
    a = card.panel(-170, 175, 560, 310)
    b = card.panel(620, 175, 500, 310)
    c_x = 1330

    def picture(step):
        card.clear()
        card.heading(110, 520, "(a) A spurious fit", step <= 3)
        card.heading(870, 520, "(b) Threshold cuts", step >= 4)
        tt = np.linspace(-6, 22, 600)
        a.axvspan(0, al["span"], color=T["accent"], alpha=0.12, lw=0)
        a.text(al["span"] / 2, 0.93, "5.5 years\nof data", transform=a.get_xaxis_transform(), fontsize=10.5,
               ha="center", va="top", color=T["sub"])
        a.plot(tt, al["truth"](tt), color=T["sub"], lw=1.6, ls=(0, (5, 3)))
        a.set_xlim(-6, 22)
        a.set_ylim(-16, 13)
        a.set_xlabel("time (years)", fontsize=11)
        a.set_ylabel("position of the star (mas)", fontsize=11)
        a.text(21.5, 9.5, f"true orbit, {al['period']:.0f} years", fontsize=10.5, ha="right",
               va="center", color=T["sub"])
        if step >= 2:
            a.scatter(al["t"], al["y"], s=10, color=T["dot"], lw=0, zorder=5)
        if step >= 3:
            inside = np.linspace(0, al["span"], 300)
            a.plot(tt, al["fitted"](tt), color=T["neg"], lw=1.2, ls=(0, (2, 2)), zorder=6)
            a.plot(inside, al["fitted"](inside), color=T["neg"], lw=2.4, zorder=6)
            a.text(-5.0, -9.5, f"fitted, a {al['p_fit']:.1f}-year orbit of {al['orbit_amp']:.1f} mas\nplus a straight line", fontsize=10.5,
                   ha="left", va="center", color=T["neg"], fontweight="bold")
        card.state(110, 105, "the data cover a short arc of a long orbit,\na shorter orbit fits the arc", step <= 3)

        plane_axes(b)
        if step >= 4:
            colour = (np.where(truth, T["pos"], T["neg"]) if step >= 6 else np.full(len(df), T["grey"]))
            order = np.random.default_rng(0).permutation(len(df))
            b.scatter(snr[order], -fap[order], s=4, c=colour[order], lw=0, zorder=2)
        for k, ((s0, f0), name) in enumerate(((WIDE, "wide"), (TIGHT, "tight"))):
            if step >= 5:
                b.add_patch(Rectangle((s0, -f0), 1e3, 1e3, fc="none", ec=T["accent"], lw=2.0 if k == 0 else 1.4,
                                      ls="-" if k == 0 else (0, (4, 2)), zorder=5))
                b.text(s0 * 1.06, 22.6 if k == 0 else 21.0, name, fontsize=11, color=T["accent"],
                       fontweight="bold", ha="left", va="top", zorder=6)
        card.state(870, 105, "every row of the table, cut on two\nquality indicators"
                   if step < 6 else "colour from the truth of the synthetic sample,\nreal orbits and spurious fits",
                   step >= 4)
        if step >= 6:  # what each selection keeps and loses
            y0 = 430
            card.ax.text(c_x, y0, "", fontsize=12)
            card.ax.text(c_x - 40, y0 + 30, "selection", fontsize=12, fontweight="bold", color=T["title"], ha="left")
            for k, name in enumerate(("real kept", "real lost", "spurious kept")):
                card.ax.text(c_x + 130 + k * 135, y0 + 30, name, fontsize=12, fontweight="bold", ha="center",
                             color=(T["pos"], T["pos"], T["neg"])[k])
            for j, ((s0, f0), name) in enumerate(((WIDE, "wide"), (TIGHT, "tight"))):
                keep = (snr > s0) & (fap < f0)
                vals = [(keep & truth).sum(), (~keep & truth).sum(), (keep & ~truth).sum()]
                yy = y0 - 12 - 40 * j
                card.ax.text(c_x - 40, yy, name, fontsize=12, color=T["text"], ha="left")
                for k, v in enumerate(vals):
                    card.ax.text(c_x + 130 + k * 135, yy, f"{v}", fontsize=12, ha="center", color=T["text"])
            card.ax.text(c_x + 230, y0 - 115, f"of {truth.sum()} real orbits and\n{(~truth).sum()} spurious fits",
                         fontsize=11, ha="center", va="top", color=T["sub"])
            card.state(c_x + 230, 250, "a cut on each indicator is a box,\nthe two populations overlap\n"
                       "along its edges")
        _ = every
        return card.image()

    steps = [(picture(1), PAUSE_MS), (picture(2), PAUSE_MS), (picture(3), PAUSE_MS * 1.5), (picture(4), PAUSE_MS),
             (picture(5), PAUSE_MS * 1.5), (picture(6), HOLD_MS)]
    save(OUT / f"cuts{suffix}.gif", *zip(*steps))
    plt.close(card.fig)


# --------------------------------------------------------------------------------------------------------------------
# Figure 3, the labels
# --------------------------------------------------------------------------------------------------------------------
def figure_labels(r, suffix):
    df, P, N, U = r["df"], r["P"], r["N"], r["U"]
    truth = df["truth"].to_numpy(bool)
    card = Card(660, "3", "Labels from radial velocity",
                "a few hundred positives, a few tens of negatives, and everything else unlabelled")
    ra = card.panel(-170, 345, 470, 140)
    rb = card.panel(-170, 175, 470, 140)
    b = card.panel(560, 175, 470, 310)
    rng = np.random.default_rng(3)
    t = np.sort(rng.uniform(0, 6, 22))
    period = 1.9

    def picture(step):
        card.clear()
        card.heading(65, 520, "(a) Radial velocity", step <= 2)
        card.heading(795, 520, "(b) Three label sets", step in (3, 4, 5))
        card.heading(1535, 520, "(c) The unlabelled set", step >= 6)
        tt = np.linspace(0, 6, 400)
        for k, ax in enumerate((ra, rb)):
            ax.set_xlim(0, 6)
            ax.set_ylim(-1.8, 1.8)
            ax.set_yticks([])
            gaia = np.sin(2 * np.pi * tt / period)
            ax.plot(tt, gaia, color=T["accent"], lw=1.6, alpha=1.0 if step >= 1 else 0.0)
            if k == 0:
                rv = np.sin(2 * np.pi * t / period) + rng.normal(0, 0.12, t.size) * 0
                ax.scatter(t, rv + np.random.default_rng(1).normal(0, 0.12, t.size), s=14, color=T["dot"], lw=0,
                           zorder=5)
                ax.set_xticklabels([])
            else:
                ax.scatter(t, -1.2 + 0.32 * t + np.random.default_rng(2).normal(0, 0.1, t.size), s=14,
                           color=T["dot"], lw=0, zorder=5)
                ax.set_xlabel("time (years)", fontsize=11)
            if step >= 2:
                ax.text(5.9, 1.55, "agrees, positive" if k == 0 else "a slow drift, negative", fontsize=11.5,
                        fontweight="bold", ha="right", va="top", color=T["pos"] if k == 0 else T["neg"])
        card.state(65, 105, "Gaia orbit (line) and radial velocity (dots),\nwhich is blind to the scanning of Gaia",
                   step <= 2)

        plane_axes(b)
        if step >= 3:
            quality_plane(b, df, U, T["grey"], size=4)
        if step >= 4:
            quality_plane(b, df, P, T["pos"], size=22, zorder=5)
        if step >= 5:
            quality_plane(b, df, N, T["neg"], size=30, zorder=6, marker="X")
        if step >= 3:
            items = [(T["grey"], f"unlabelled U, {len(U):,}".replace(",", " "), 3)]
            if step >= 4:
                items.append((T["pos"], f"positives P, {len(P)}", 4))
            if step >= 5:
                items.append((T["neg"], f"negatives N, {len(N)}", 5))
            for k, (col, name, _) in enumerate(items):
                b.text(0.03, 0.96 - 0.075 * k, "● " + name, transform=b.transAxes, fontsize=11, ha="left",
                       va="top", color=col if col != T["grey"] else T["sub"], fontweight="bold")
        card.state(795, 105, "the same plane as Fig. 2b", step in (3, 4, 5))

        x0, w, y0, h = 1300, 470, 300, 60
        u_real = truth[U].mean()
        if step >= 6:
            card.ax.add_patch(Rectangle((x0, y0), w, h, fc=T["grey"], ec=T["border"], lw=1.2))
            card.ax.text(x0 + w / 2, y0 + h / 2, "?", fontsize=24, fontweight="bold", ha="center", va="center",
                         color=T["title"])
            card.ax.text(x0 + w / 2, y0 + h + 14, f"{len(U):,} unlabelled rows".replace(",", " "), fontsize=12,
                         ha="center", va="bottom", color=T["text"])
        if step >= 7:
            yy = y0 - 110
            card.ax.add_patch(Rectangle((x0, yy), w * u_real, h, fc=T["pos"], ec="none"))
            card.ax.add_patch(Rectangle((x0 + w * u_real, yy), w * (1 - u_real), h, fc=T["neg"], ec="none"))
            card.ax.text(x0 + w * u_real / 2, yy + h / 2, f"real\n{u_real:.0%}", fontsize=11.5, fontweight="bold",
                         ha="center", va="center", color="white", linespacing=1.1)
            card.ax.text(x0 + w * (1 + u_real) / 2, yy + h / 2, f"spurious\n{1 - u_real:.0%}", fontsize=11.5,
                         fontweight="bold", ha="center", va="center", color="white", linespacing=1.1)
            card.ax.text(x0 + w / 2, yy - 14, "what U holds in the synthetic sample", fontsize=11, ha="center",
                         va="top", color=T["sub"])
        card.state(1535, 105, "not a negative set, it holds real orbits\nnobody has confirmed yet",
                   step >= 6)
        return card.image()

    steps = [(picture(0), 1200), (picture(1), PAUSE_MS), (picture(2), PAUSE_MS * 1.5), (picture(3), PAUSE_MS),
             (picture(4), PAUSE_MS), (picture(5), PAUSE_MS * 1.5), (picture(6), PAUSE_MS), (picture(7), HOLD_MS)]
    save(OUT / f"labels{suffix}.gif", *zip(*steps))
    plt.close(card.fig)


# --------------------------------------------------------------------------------------------------------------------
# Figure 4, PU bagging with anchored negatives
# --------------------------------------------------------------------------------------------------------------------
def figure_bagging(r, suffix):
    df, P, N, U = r["df"], r["P"], r["N"], r["U"]
    truth = df["truth"].to_numpy(bool)
    card = Card(660, "4", "PU bagging with anchored negatives",
                f"{N_BAGS} bags, each one an ensemble of four gradient-boosting and tree models")
    a = card.panel(-170, 175, 470, 310)
    b = card.panel(530, 175, 470, 310)
    c = card.panel(1290, 175, 520, 310)
    bins = np.linspace(0, 1, 41)

    def picture(bag, draw, score, final=False):
        card.clear()
        card.heading(65, 520, f"(a) Bag {bag} of {N_BAGS}, training set")
        card.heading(765, 520, f"(b) Out-of-bag score after {bag} bag{'s' if bag > 1 else ''}")
        card.heading(1550, 520, "(c) Score of the unlabelled rows")
        plane_axes(a)
        quality_plane(a, df, U, T["grey"], size=3)
        quality_plane(a, df, draw, ORANGE, size=14, zorder=4)
        quality_plane(a, df, P, T["pos"], size=16, zorder=5)
        quality_plane(a, df, N, T["neg"], size=26, zorder=6, marker="X")
        for k, (col, name) in enumerate(((T["pos"], f"P, label 1 ({len(P)})"),
                                         (T["neg"], f"N anchored, label 0 ({len(N)})"),
                                         (ORANGE, f"random draw of U, label 0 ({len(P)})"))):
            a.text(0.03, 0.96 - 0.075 * k, "● " + name, transform=a.transAxes, fontsize=10.5, ha="left",
                   va="top", color=col, fontweight="bold")
        card.state(65, 105, "the same negatives in every bag,\na new random draw of U each time")
        plane_axes(b)
        ok = U[np.isfinite(score[U])]
        order = ok[np.argsort(score[ok])]
        b.scatter(df["kep.0.snr_as"].to_numpy()[order], -df["perio.0.log10fap"].to_numpy()[order],
                  c=score[order], cmap="viridis", vmin=0, vmax=1, s=4, lw=0)
        sm = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(0, 1))
        cb = card.fig.colorbar(sm, ax=b, fraction=0.05, pad=0.02) if not hasattr(b, "_cb") else None
        if cb is not None:
            b._cb = cb
            cb.outline.set_edgecolor(T["border"])
            cb.ax.tick_params(colors=T["sub"], labelsize=10)
            cb.set_label("score", color=T["sub"], fontsize=11)
        card.state(765, 105, "each row scored only by the bags\nthat did not train on it")
        real_u, spur_u = U[truth[U]], U[~truth[U]]
        c.hist(score[real_u][np.isfinite(score[real_u])], bins=bins, color=T["pos"], alpha=0.75, lw=0,
               label="real orbits")
        c.hist(score[spur_u][np.isfinite(score[spur_u])], bins=bins, color=T["neg"], alpha=0.75, lw=0,
               label="spurious fits")
        c.set_xlim(0, 1)
        c.set_xlabel("out-of-bag score", fontsize=11)
        c.set_ylabel("rows", fontsize=11)
        c.set_ylim(0, r["hist_top"])
        c.text(0.5, 0.96, "real orbits", transform=c.transAxes, fontsize=11, fontweight="bold", color=T["pos"],
               ha="center", va="top")
        c.text(0.5, 0.88, "spurious fits", transform=c.transAxes, fontsize=11, fontweight="bold", color=T["neg"],
               ha="center", va="top")
        card.state(1550, 105, "split by the truth of the synthetic sample,\nwhich the model never sees")
        return card.image()

    steps = []
    for k, (bag, draw, score) in enumerate(r["bags"]):
        steps.append((picture(bag, draw, score), PAUSE_MS if k < 3 else 450))
    steps[-1] = (steps[-1][0], HOLD_MS)
    save(OUT / f"pu_bagging{suffix}.gif", *zip(*steps))
    plt.close(card.fig)


# --------------------------------------------------------------------------------------------------------------------
# Figure 5, calibration and operating point
# --------------------------------------------------------------------------------------------------------------------
def figure_calibration(r, suffix):
    hp, hn = r["held_pos"], r["held_neg"]
    hp, hn = hp[np.isfinite(hp)], hn[np.isfinite(hn)]
    cal, curve = r["cal"], r["curve"]
    card = Card(660, "5", "Calibration and operating point",
                "validated on labels hidden from the training, positives and negatives")
    a = card.panel(-170, 175, 470, 310)
    b = card.panel(530, 175, 470, 310)
    c = card.panel(1230, 175, 520, 310)
    bins = np.linspace(0, 1, 26)
    xs = np.linspace(0, 1, 300)
    ps = pu.apply_calibration(cal, xs)

    def score_of(p):  # the score where the calibration reaches p
        return float(np.interp(p, ps, xs))

    def picture(step, thr=None):
        card.clear()
        card.heading(65, 520, "(a) Held-out scores", step == 1)
        card.heading(765, 520, "(b) Score to p_real", step == 2)
        card.heading(1490, 520, "(c) Choosing the threshold", step >= 3)
        a.hist(hp, bins=bins, color=T["pos"], alpha=0.8, lw=0)
        a.hist(hn, bins=bins, color=T["neg"], alpha=0.8, lw=0)
        a.set_xlim(0, 1)
        a.set_xlabel("out-of-bag score", fontsize=11)
        a.set_ylabel("labelled rows", fontsize=11)
        a.text(0.97, 0.96, f"hidden positives ({hp.size})", transform=a.transAxes, fontsize=11, fontweight="bold",
               color=T["pos"], ha="right", va="top")
        a.text(0.97, 0.88, f"hidden negatives ({hn.size})", transform=a.transAxes, fontsize=11, fontweight="bold",
               color=T["neg"], ha="right", va="top")
        card.state(65, 105, "each label scored by models that never\nsaw it, in five folds", step == 1)
        if step >= 2:
            jit = np.random.default_rng(0)
            b.scatter(hp, 1 + jit.normal(0, 0.015, hp.size), s=10, color=T["pos"], lw=0)
            b.scatter(hn, jit.normal(0, 0.015, hn.size), s=14, color=T["neg"], lw=0)
            b.plot(xs, ps, color=T["accent"], lw=2.2)
        b.set_xlim(0, 1)
        b.set_ylim(-0.08, 1.08)
        b.set_xlabel("out-of-bag score", fontsize=11)
        b.set_ylabel("p_real", fontsize=11)
        card.state(765, 105, "a logistic (Platt) fit on the held-out\nlabels only", step == 2)
        c.set_xlim(0, 0.4)
        c.set_ylim(0, 1.02)
        c.set_xlabel("contamination (negatives kept)", fontsize=11)
        c.set_ylabel("completeness (positives kept)", fontsize=11)
        if step >= 3:
            c.plot(curve["contamination"], curve["completeness"], color=T["accent"], lw=2.2)
        if thr is not None:
            row = curve.iloc[int(np.argmin(np.abs(curve["threshold"] - thr)))]
            c.plot(row["contamination"], row["completeness"], "o", ms=11, color=ORANGE, zorder=5)
            c.text(0.97, 0.06, f"p_real > {thr:.2f}\ncompleteness {row['completeness']:.2f}\n"
                               f"contamination {row['contamination']:.2f}", transform=c.transAxes, fontsize=11.5,
                   ha="right", va="bottom", color=T["text"], fontweight="bold", linespacing=1.3)
            sx = score_of(thr)
            a.axvline(sx, color=ORANGE, lw=2)
            b.axvline(sx, color=ORANGE, lw=1.4, ls=(0, (4, 2)))
            b.axhline(thr, color=ORANGE, lw=2)
        card.state(1490, 105, "one point per threshold on p_real,\nthe user picks the trade-off", step >= 3)
        return card.image()

    steps = [(picture(1), PAUSE_MS * 1.5), (picture(2), PAUSE_MS * 1.5), (picture(3), PAUSE_MS)]
    for thr in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.8, 0.7, 0.6, 0.5):
        steps.append((picture(3, thr), 380))
    steps[-1] = (steps[-1][0], HOLD_MS)
    save(OUT / f"calibration{suffix}.gif", *zip(*steps))
    plt.close(card.fig)


# --------------------------------------------------------------------------------------------------------------------
# Figure 6, the output
# --------------------------------------------------------------------------------------------------------------------
def figure_planes(r, suffix):
    df, U, p = r["df"], r["U"], r["p_real"]
    ok = U[np.isfinite(p[U])]
    ok = ok[np.argsort(p[ok])]
    card = Card(560, "6", "The output",
                "every unlabelled row of the synthetic sample with its p_real, in three planes of orbital parameters")
    card.clear()
    period = df["kep.0.P"].to_numpy()[ok]
    planes = [(df["kep.0.fmass"].to_numpy()[ok], "mass function (M☉)", True),
              (np.cos(df["kep.0.i"].to_numpy()[ok]), "cosine of the inclination", False),
              (df["kep.0.e"].to_numpy()[ok], "eccentricity", False)]
    for k, (yv, name, log) in enumerate(planes):
        a = card.panel(-170 + k * 650, 90, 540, 330)
        style(a)
        sc = a.scatter(period, yv, c=p[ok], cmap="viridis", vmin=0, vmax=1, s=4, lw=0)
        a.set_xscale("log")
        if log:
            a.set_yscale("log")
        a.set_xlabel("period (days)", fontsize=11)
        a.set_ylabel(name, fontsize=11)
    cb = card.fig.colorbar(sc, ax=card.panels, fraction=0.012, pad=0.01)
    cb.outline.set_edgecolor(T["border"])
    cb.ax.tick_params(colors=T["sub"], labelsize=10)
    cb.set_label("p_real", color=T["sub"], fontsize=11)
    card.fig.savefig(OUT / f"orbital_planes{suffix}.png", facecolor=T["bg"])
    print(f"orbital_planes{suffix}.png")
    plt.close(card.fig)


if __name__ == "__main__":
    import argparse
    import pickle

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, help="pickle of the computation, written once and read afterwards")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.cache and args.cache.exists():
        result = pickle.loads(args.cache.read_bytes())
    else:
        result = compute()
        if args.cache:
            args.cache.write_bytes(pickle.dumps(result))
    alias = alias_example()
    for theme in ("light", "dark"):
        T.update(THEMES[theme])
        suffix = "_dark" if theme == "dark" else ""
        figure_cuts(result, alias, suffix)
        figure_labels(result, suffix)
        figure_bagging(result, suffix)
        figure_calibration(result, suffix)
        figure_planes(result, suffix)
