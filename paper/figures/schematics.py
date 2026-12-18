"""Vector schematic panels for Fig 1a and Fig 2a, drawn at final size in millimetre coordinates.
Style (vector-schematic rules of the nature-figure skill): white canvas, pale fills, ONE accent for the paper's new
component, dark ink text only, bold only for group names, every directed edge has an arrowhead, main path heaviest,
circled step numbers, the agent drawn as its own loop (propose -> run code -> read result). The PET insets are
SYNTHETIC images (procedural brain-shaped texture); no participant data are shown."""
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon
from scipy.ndimage import gaussian_filter

import paperstyle as ps

PT = 0.3528  # mm per point


def canvas(fig, rect, w_mm, h_mm):
    ax = fig.add_axes(rect)
    ax.set_xlim(0, w_mm)
    ax.set_ylim(0, h_mm)
    ax.set_aspect("equal")
    ax.set_axis_off()
    return ax


def rbox(ax, x, y, w, h, fc=ps.WHITE, ec=ps.INK, lw=0.6, r=1.2, ls="-", z=1):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls, zorder=z)
    ax.add_patch(p)
    return p


def txt(ax, x, y, s, size=6.0, bold=False, ha="center", va="center", color=ps.INK, family=None, z=5, **kw):
    return ax.text(x, y, s, fontsize=size, fontweight="bold" if bold else "normal", ha=ha, va=va, color=color,
                   family=family, zorder=z, **kw)


def arrow(ax, p0, p1, lw=0.8, color=ps.INK, rad=0.0, ms=6, ls="-", z=3):
    a = FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=color, ls=ls,
                        connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=z)
    ax.add_patch(a)
    return a


def elbow(ax, pts, lw=0.8, color=ps.INK, ms=6):
    """Orthogonal path through pts; arrowhead on the last segment."""
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, solid_capstyle="butt", zorder=3)
    arrow(ax, pts[-2], pts[-1], lw=lw, color=color, ms=ms)


def step(ax, x, y, n, r=1.7):
    ax.add_patch(Circle((x, y), r, fc=ps.INK, ec="none", zorder=6))
    txt(ax, x, y - 0.05, str(n), size=6.0, bold=True, color=ps.WHITE, z=7)


def table_glyph(ax, x, y, w, h, rows=5, cols=4, shuffled=False):
    cw, rh = w / cols, h / (rows + 1)
    ax.add_patch(FancyBboxPatch((x, y + h - rh), w, rh, boxstyle="square,pad=0", fc=ps.INK2, ec="none", zorder=2))
    for i in range(rows + 2):
        ax.plot([x, x + w], [y + i * rh, y + i * rh], color=ps.MUTED, lw=0.35, zorder=3)
    for j in range(cols + 1):
        ax.plot([x + j * cw, x + j * cw], [y, y + h], color=ps.MUTED, lw=0.35, zorder=3)
    if shuffled:   # outcome column re-ordered
        xc = x + (cols - 0.5) * cw
        ax.add_patch(FancyBboxPatch((x + (cols - 1) * cw, y), cw, h - rh, boxstyle="square,pad=0", fc=ps.FILL["peach"],
                                    ec="none", zorder=1))
        for a, b in ((0, 3), (3, 1), (1, 4), (4, 0)):
            arrow(ax, (xc + 0.9 * cw, y + (a + 0.5) * rh), (xc + 0.9 * cw, y + (b + 0.5) * rh), lw=0.45, rad=-0.6, ms=3.5,
                  color=ps.BAD)


def dag_glyph(ax, x, y, s=1.0):
    """Z -> X, Z -> Y; X -/-> Y : the claim 'X is associated with Y independently of Z' is false by construction."""
    P = {"Z": (x + 5.5 * s, y + 8.0 * s), "X": (x + 1.6 * s, y + 1.8 * s), "Y": (x + 9.4 * s, y + 1.8 * s)}
    for k, (cx, cy) in P.items():
        ax.add_patch(Circle((cx, cy), 1.55 * s, fc=ps.WHITE, ec=ps.INK, lw=0.6, zorder=4))
        txt(ax, cx, cy - 0.05, k, size=5.8, style="italic", z=6)
    for a, b in (("Z", "X"), ("Z", "Y")):
        (x0, y0), (x1, y1) = P[a], P[b]
        d = np.hypot(x1 - x0, y1 - y0)
        ux, uy = (x1 - x0) / d, (y1 - y0) / d
        arrow(ax, (x0 + 1.6 * s * ux, y0 + 1.6 * s * uy), (x1 - 1.7 * s * ux, y1 - 1.7 * s * uy), lw=0.6, ms=4.5)
    (x0, y0), (x1, y1) = P["X"], P["Y"]
    ax.plot([x0 + 1.7 * s, x1 - 1.7 * s], [y0, y1], color=ps.BAD, lw=0.6, ls=(0, (2, 1.5)), zorder=3)
    txt(ax, (x0 + x1) / 2, y0 + 0.05, "×", size=7, bold=True, color=ps.BAD, z=6)


def _brain(n=72, planted=True, sigma=0.0, seed=7):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[-1:1:n * 1j, -1:1:n * 1j]
    r = np.sqrt((xx / 0.80) ** 2 + (yy / 0.97) ** 2) + 0.05 * np.cos(6 * np.arctan2(yy, xx)) * (np.abs(yy) > 0.6)
    mask = r <= 1.0
    tex = gaussian_filter(rng.normal(size=(n, n)), 2.2)
    tex = (tex - tex.min()) / (tex.max() - tex.min())
    img = 0.30 + 0.22 * tex + 0.28 * np.exp(-((r - 0.86) / 0.09) ** 2)
    img -= 0.18 * np.exp(-((xx / 0.10) ** 2 + ((yy - 0.05) / 0.32) ** 2))       # ventricles
    if planted:
        img += 0.62 * np.exp(-(((xx - 0.42) / 0.11) ** 2 + ((yy + 0.30) / 0.15) ** 2))
    if sigma:
        img = gaussian_filter(np.where(mask, img, 0.0), sigma)
    return np.ma.masked_where(~mask, img)


def brain_inset(ax, x, y, w, sigma=0.0):
    import matplotlib as mpl
    cm = mpl.colormaps["magma"].copy()
    cm.set_bad(ps.WHITE)
    ax.imshow(_brain(sigma=sigma), extent=(x, x + w, y, y + w * 1.1), cmap=cm, vmin=0.15, vmax=1.05, zorder=2,
              interpolation="bilinear")


def agent_loop(ax, cx, cy, rx, ry, labels, color=ps.INK, bw=18.8, bh=5.0):
    """The agent's own loop: top -> bottom right -> bottom left -> top (clockwise)."""
    T = (cx, cy + ry)
    BR = (cx + rx, cy - ry * 0.55)
    BL = (cx - rx, cy - ry * 0.55)
    for (px, py), lab in zip((T, BR, BL), labels):
        rbox(ax, px - bw / 2, py - bh / 2, bw, bh, fc=ps.WHITE, ec=color, lw=0.6, r=2.4, z=4)
        txt(ax, px, py, lab, size=5.5, z=6)
    arrow(ax, (T[0] + bw / 2 + 0.3, T[1]), (BR[0], BR[1] + bh / 2 + 0.4), lw=0.7, rad=-0.45, ms=5, color=color)
    arrow(ax, (BR[0] - bw / 2 - 0.3, BR[1]), (BL[0] + bw / 2 + 0.3, BL[1]), lw=0.7, ms=5, color=color)
    arrow(ax, (BL[0], BL[1] + bh / 2 + 0.4), (T[0] - bw / 2 - 0.3, T[1]), lw=0.7, rad=-0.45, ms=5, color=color)
    return T, BR, BL


# ----------------------------------------------------------------------------------------------------------- Fig 1a
def fig1a(ax, W=180.0, H=52.0):
    # (1) test beds
    step(ax, 2.7, H - 2.6, 1)
    txt(ax, 5.6, H - 2.6, "Test beds: the same claims on three kinds of data", size=6.3, bold=True, ha="left")
    beds = [("Permutation null", "outcome shuffled: every claim false", ps.FILL["grey"], "table"),
            ("Structured null (plasmode)", "real exposures; outcome simulated\nwith the claim false", ps.ACCENT_FILL, "dag"),
            ("PET spike-in", "signal planted in real images,\nthen blurred at scanner resolution", ps.ACCENT_FILL, "pet")]
    bx, bw, bh, gap = 1.0, 66.0, 13.2, 1.8
    tops = []
    for i, (t, sub, fc, g) in enumerate(beds):
        y = H - 7.0 - (i + 1) * bh - i * gap
        rbox(ax, bx, y, bw, bh, fc=fc, ec=ps.MUTED if fc == ps.FILL["grey"] else ps.ACCENT, lw=0.6)
        if g == "table":
            table_glyph(ax, bx + 2.5, y + 1.6, 14.0, 10.0, rows=5, cols=4, shuffled=True)
        elif g == "dag":
            dag_glyph(ax, bx + 3.0, y + 1.3, s=1.0)
        else:
            brain_inset(ax, bx + 1.8, y + 1.0, 8.0, sigma=0)
            arrow(ax, (bx + 10.4, y + 5.4), (bx + 12.3, y + 5.4), lw=0.6, ms=4)
            brain_inset(ax, bx + 12.6, y + 1.0, 8.0, sigma=3.2)
        txt(ax, bx + 23.0, y + bh - 3.4, t, size=6.2, bold=True, ha="left")
        txt(ax, bx + 23.0, y + 4.0, sub, size=5.5, ha="left", linespacing=1.15)
        tops.append(y + bh / 2)
    # (2) agent loop
    ax0, aw = 76.0, 56.0
    rbox(ax, ax0, 3.0, aw, H - 8.0, fc=ps.WHITE, ec=ps.INK, lw=0.7)
    txt(ax, ax0 + 6.4, H - 9.0, "Agentic falsification (POPPER)", size=6.3, bold=True, ha="left")
    txt(ax, ax0 + 6.4, H - 13.0, "the LLM writes its own tests", size=5.5, ha="left")
    agent_loop(ax, ax0 + aw / 2, 22.5, 15.5, 9.5, ["propose a sub-test", "write + run code", "p-value → e-value"])
    txt(ax, ax0 + aw / 2, 21.0, "LLM", size=6.0, bold=True)
    txt(ax, ax0 + aw / 2, 6.5, "repeat until E ≥ 1/α (validated)\nor the test budget is spent", size=5.5, linespacing=1.15)
    step(ax, ax0 + 3.6, H - 9.0, 2)
    xb = bx + bw + 4.0   # bus: the three test beds feed the same agent
    for yb in tops:
        ax.plot([bx + bw, xb], [yb, yb], color=ps.INK, lw=0.7, zorder=3)
    ax.plot([xb, xb], [min(tops), max(tops)], color=ps.INK, lw=0.7, zorder=3)
    ax.add_patch(Circle((xb, tops[1]), 0.55, fc=ps.INK, ec="none", zorder=4))
    arrow(ax, (xb, 22.0), (ax0 - 0.3, 22.0), lw=0.9, ms=6)
    # (3) scoring against the oracle
    sx, sw = 140.0, 39.0
    rbox(ax, sx, 8.0, sw, H - 18.0, fc=ps.FILL["lilac"], ec=ps.MUTED, lw=0.6)
    txt(ax, sx + 6.4, H - 14.5, "Scored against the oracle", size=6.3, bold=True, ha="left")
    txt(ax, sx + sw / 2, H - 21.5, "agent verdict  vs  pre-specified\ncorrect test on the same data", size=5.5,
        linespacing=1.15)
    for i, lab in enumerate(["Type-I (false claims validated)", "power (true claims validated)", "localisation (which region)"]):
        yy = 22.5 - i * 4.6
        ax.add_patch(Circle((sx + 4.0, yy), 0.7, fc=ps.INK, ec="none", zorder=5))
        txt(ax, sx + 6.0, yy, lab, size=5.5, ha="left")
    step(ax, sx + 3.6, H - 14.5, 3)
    arrow(ax, (ax0 + aw + 0.3, 22.0), (sx - 0.3, 22.0), lw=1.0, ms=6.5)


# ----------------------------------------------------------------------------------------------------------- Fig 2a
def fig2a(ax, W=180.0, H=58.0):
    mono = "DejaVu Sans Mono"
    # lane labels
    txt(ax, 1.0, H - 2.6, "Free-form agent (Fig. 1)", size=6.3, bold=True, ha="left")
    txt(ax, 1.0, H - 21.8, "Typed claims (this work)", size=6.3, bold=True, ha="left", color=ps.ACCENT)
    # ---- top lane: POPPER, neutral
    y0 = H - 17.0
    rbox(ax, 1.0, y0, 34.0, 11.0, fc=ps.FILL["grey"], ec=ps.MUTED)
    txt(ax, 18.0, y0 + 5.5, "claim + data", size=5.8)
    rbox(ax, 42.0, y0, 52.0, 11.0, fc=ps.WHITE, ec=ps.MUTED)
    txt(ax, 68.0, y0 + 7.4, "LLM designs sub-tests, writes and runs code", size=5.6)
    txt(ax, 68.0, y0 + 3.3, "median 50 LLM calls per claim", size=5.4, color=ps.INK2)
    for k in range(4):
        rbox(ax, 101.0 + k * 0.9, y0 + k * 0.7, 25.5, 8.6, fc=ps.WHITE, ec=ps.MUTED, lw=0.45, r=0.8, z=2 + k)
    txt(ax, 114.6, y0 + 7.0, "k sub-tests", size=5.6, z=9)
    txt(ax, 114.6, y0 + 3.9, "own variables + direction", size=5.0, z=9)
    rbox(ax, 136.0, y0, 43.0, 11.0, fc=ps.WHITE, ec=ps.MUTED)
    txt(ax, 157.5, y0 + 5.5, "e-values combined → verdict", size=5.8)
    for a, b in ((35.0, 42.0), (94.0, 100.5), (131.2, 136.0)):
        arrow(ax, (a + 0.3, y0 + 5.5), (b - 0.3, y0 + 5.5), lw=0.7, color=ps.MUTED)
    # ---- bottom lane: typed, accent
    yb, hb = 2.0, 30.0
    # claim card
    rbox(ax, 1.0, yb, 36.0, hb, fc=ps.FILL["grey"], ec=ps.MUTED)
    txt(ax, 19.0, yb + hb - 3.6, "Claim + data dictionary", size=6.0, bold=True)
    txt(ax, 19.0, yb + 15.5, "“Higher entorhinal tau is\nassociated with worse\nmemory.”", size=5.6, style="italic",
        linespacing=1.15)
    txt(ax, 19.0, yb + 4.2, "no rows, no statistics", size=5.2, color=ps.INK2)
    # LLM chip
    rbox(ax, 41.0, yb + 11.5, 10.0, 7.0, fc=ps.WHITE, ec=ps.ACCENT, lw=0.8, r=3.0)
    txt(ax, 46.0, yb + 15.0, "LLM", size=6.0, bold=True, color=ps.ACCENT)
    txt(ax, 46.0, yb + 8.6, "1 call", size=5.2, color=ps.INK2)
    # typed record card
    rx, rw = 55.0, 50.0
    rbox(ax, rx, yb, rw, hb, fc=ps.ACCENT_FILL, ec=ps.ACCENT, lw=0.8)
    txt(ax, rx + rw / 2, yb + hb - 3.6, "Typed record", size=6.0, bold=True)
    rows = [("type", "association"), ("exposure", "tau_entorhinal  ↑"), ("outcome", "memory  worse"),
            ("population", "all"), ("adjust", "age, sex")]
    for i, (k, v) in enumerate(rows):
        yy = yb + hb - 8.6 - i * 3.75
        txt(ax, rx + 3.0, yy, k, size=5.3, ha="left", family=mono, color=ps.INK2)
        txt(ax, rx + 19.5, yy, v, size=5.3, ha="left", family=mono)
    txt(ax, rx + rw / 2, yb + 1.9, "one of 4 types; direction as worse / better", size=5.0, color=ps.INK2)
    # system box
    sx, sw = 109.0, 48.0
    rbox(ax, sx, yb, sw, hb, fc=ps.WHITE, ec=ps.INK, lw=0.8)
    txt(ax, sx + sw / 2, yb + hb - 3.6, "System (frozen code)", size=6.0, bold=True)
    rbox(ax, sx + 2.5, yb + 12.2, sw - 5.0, 11.2, fc=ps.FILL["lilac"], ec="none", r=0.8)
    txt(ax, sx + 4.5, yb + 21.2, "polarity table", size=5.6, bold=True, ha="left")
    txt(ax, sx + 4.5, yb + 17.6, "memory: higher = better", size=5.1, family=mono, ha="left")
    txt(ax, sx + 4.5, yb + 14.4, "⇒ 'worse' means β < 0", size=5.1, family=mono, ha="left")
    arrow(ax, (sx + sw / 2, yb + 11.9), (sx + sw / 2, yb + 10.3), lw=0.6, ms=4)
    txt(ax, sx + sw / 2, yb + 8.3, "memory ~ tau_entorhinal + age + sex", size=5.1, family=mono)
    txt(ax, sx + sw / 2, yb + 4.2, "one pre-specified one-sided test of β < 0", size=5.4)
    # verdict
    vx = 161.0
    rbox(ax, vx, yb + 8.0, 18.0, 14.0, fc=ps.FILL["grey"], ec=ps.MUTED)
    txt(ax, vx + 9.0, yb + 17.5, "Verdict", size=6.0, bold=True)
    txt(ax, vx + 9.0, yb + 12.0, "p, e-value", size=5.5)
    for a, b, yy in ((37.0, 41.0, yb + 15.0), (51.0, rx, yb + 15.0), (rx + rw, sx, yb + 15.0), (sx + sw, vx, yb + 15.0)):
        arrow(ax, (a + 0.3, yy), (b - 0.3, yy), lw=1.0, color=ps.ACCENT if a < sx else ps.INK, ms=6.5)
    step(ax, 46.0, yb + 23.5, 1)
    step(ax, rx + rw - 3.6, yb + hb - 3.6, 2)
    step(ax, sx + sw - 3.6, yb + hb - 3.6, 3)
    # divider
    ax.plot([1.0, W - 1.0], [H - 19.6, H - 19.6], color=ps.LIGHT, lw=0.5, ls=(0, (2, 2)))
