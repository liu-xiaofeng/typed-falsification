"""Vector schematic primitives + the schematic panels (Fig 1a, 2a, 4a), drawn at final size in mm (y up).
Rules: white canvas; colour only for the three methods (paperstyle) ; dark ink text; bold only for block names;
every directed edge has an arrowhead; PET insets are SYNTHETIC drawings (no participant data)."""
import numpy as np
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

import paperstyle as ps


def box(ax, x, y, w, h, fc=ps.WHITE, ec=ps.INK, lw=0.5, r=1.0, z=1, ls="-"):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls, zorder=z)
    ax.add_patch(p)
    return p


def txt(ax, x, y, s, size=6.0, bold=False, ha="center", va="center", color=ps.INK, z=6, **kw):
    return ax.text(x, y, s, fontsize=size, fontweight="bold" if bold else "normal", ha=ha, va=va, color=color, zorder=z, **kw)


def arrow(ax, p0, p1, lw=0.6, color=ps.INK, rad=0.0, ms=5, z=3, ls="-", style="-|>"):
    a = FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms, lw=lw, color=color, ls=ls,
                        connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=z)
    ax.add_patch(a)
    return a


CHIP = "#EDEFF2"


def header(ax, x, H, text, w=None, size=6.5):
    """Column header of a schematic: bold text, left-aligned, in a light-grey rounded chip at the top of a canvas of height H."""
    if w is None:
        from matplotlib.font_manager import FontProperties
        from matplotlib.textpath import TextPath
        fp = FontProperties(family="Nimbus Sans", weight="bold", size=size)
        w = TextPath((0, 0), text, prop=fp).get_extents().width * 0.3528 + 2.2
    txt(ax, x + 0.2, H - 1.8, text, size=6.4, bold=True, ha="left")      # v7: plain bold column heading (house style), no chip


def chip(ax, cx, cy, text="LLM", color=ps.INK, w=8.0, h=4.4, size=5.8, fc=None):
    """v8: a filled chip with white bold text (fc given: that fill and ink text)."""
    box(ax, cx - w / 2, cy - h / 2, w, h, fc=color if fc is None else fc, ec=color, lw=0.8, r=h / 2, z=4)
    txt(ax, cx, cy - 0.05, text, size=size, bold=True, z=6, color=ps.WHITE if fc is None else ps.INK)


def headcard(ax, x, y, w, h, title, color, fc=ps.WHITE, hh=4.6, size=6.0):
    """v8: card with a filled header band in the colour of its role and a white bold title."""
    box(ax, x, y, w, h, fc=fc, ec=color, lw=0.9, r=1.4, z=1)
    box(ax, x, y + h - hh, w, hh, fc=color, ec=color, lw=0.9, r=1.4, z=2)
    ax.add_patch(Rectangle((x, y + h - hh), w, hh / 2, fc=color, ec=color, lw=0.9, zorder=2))
    txt(ax, x + w / 2, y + h - hh / 2 - 0.05, title, size=size, bold=True, color=ps.WHITE, z=6)


def testcard(ax, x, y, w=6.0, h=7.0, color=ps.INK, z=4, n=3, fc=ps.WHITE, show_p=True):
    """A small 'analysis' card: a few code-like lines and a p-value slot."""
    box(ax, x, y, w, h, fc=fc, ec=color, lw=0.6, r=0.7, z=z)
    for i in range(n):
        yy = y + h - 1.4 - i * 1.25
        ax.plot([x + 0.9, x + w - (1.0 if i % 2 == 0 else 2.2)], [yy, yy], color=ps.G3, lw=0.7, solid_capstyle="butt", zorder=z + 1)
    if show_p:
        txt(ax, x + w / 2, y + 1.25, "p", size=5.2, z=z + 2, style="italic")


def mini_scatter(ax, x, y, s, rho, seed, color=ps.G1, n=18):
    rng = np.random.default_rng(seed)
    u = rng.normal(size=n)
    v = rho * u + np.sqrt(1 - rho ** 2) * rng.normal(size=n)
    u, v = np.clip(u, -1.7, 1.7), np.clip(v, -1.7, 1.7)
    ax.plot([x, x, x + s], [y + s, y, y], color=ps.INK, lw=0.4, zorder=3)
    ax.plot(x + s * (0.52 + u / 4.2), y + s * (0.52 + v / 4.2), "o", ms=1.3, mfc=color, mec="none", zorder=4)


def dag(ax, x, y, s=1.0):
    """Z -> X, Z -> Y, no X -> Y edge: 'X is associated with Y independently of Z' is false by construction."""
    P = {"Z": (x + 7.0 * s, y + 9.4 * s), "X": (x + 1.8 * s, y + 1.8 * s), "Y": (x + 12.2 * s, y + 1.8 * s)}
    rr = 1.75 * s
    for k, (cx, cy) in P.items():
        ax.add_patch(Circle((cx, cy), rr, fc=ps.WHITE, ec=ps.INK, lw=0.5, zorder=4))
        txt(ax, cx, cy - 0.05, k, size=5.6, style="italic", z=6)
    for a, b in (("Z", "X"), ("Z", "Y")):
        (x0, y0), (x1, y1) = P[a], P[b]
        d = np.hypot(x1 - x0, y1 - y0)
        ux, uy = (x1 - x0) / d, (y1 - y0) / d
        arrow(ax, (x0 + rr * ux, y0 + rr * uy), (x1 - (rr + 0.2) * ux, y1 - (rr + 0.2) * uy), lw=0.5, ms=4)
    (x0, y0), (x1, y1) = P["X"], P["Y"]
    ax.plot([x0 + rr, x1 - rr], [y0, y1], color=ps.G2, lw=0.5, ls=(0, (2, 1.5)), zorder=3)
    cx = (x0 + x1) / 2
    for dx in (-1, 1):
        ax.plot([cx - 0.8, cx + 0.8], [y0 - 0.8 * dx, y0 + 0.8 * dx], color=ps.INK, lw=0.7, zorder=5)


def _brain_xy(n=240):
    th = np.linspace(0, 2 * np.pi, n)
    x = 0.80 * np.cos(th) * (1 + 0.035 * np.cos(2 * th))
    y = 1.00 * np.sin(th)
    y = y - 0.13 * np.exp(-(x / 0.09) ** 2) * np.sign(y) * (np.abs(y) > 0.6)
    return x, y


def brain(ax, x, y, w, blur=0.0, labels=False):
    """Stylised axial slice (synthetic). A hot spot is planted in target region k; with blur it spills into neighbour j."""
    import matplotlib as mpl
    bx, by = _brain_xy()
    sx = w / 1.66
    cx, cy = x + w / 2, y + sx * 1.0
    outer = Polygon(np.c_[cx + bx * sx, cy + by * sx], closed=True, fc="#E4E4E4", ec=ps.G1, lw=0.5, zorder=2)
    ax.add_patch(outer)
    ax.add_patch(Polygon(np.c_[cx + bx * sx * 0.80, cy + by * sx * 0.82], closed=True, fc="#F5F5F5", ec="none", zorder=2))
    for sgn in (-1, 1):
        ax.add_patch(Ellipse((cx + sgn * 0.11 * sx, cy + 0.02 * sx), 0.10 * sx, 0.42 * sx, angle=-sgn * 12, fc=ps.G4, ec="none", zorder=2))
    n = 90
    yy, xx = np.mgrid[-1.05:1.05:n * 1j, -0.87:0.87:n * 1j]
    k, j = (0.58, 0.18), (0.52, -0.38)
    sig = 0.11 + blur
    amp = 1.0 if not blur else 0.8
    I = amp * np.exp(-(((xx - k[0]) / sig) ** 2 + ((yy - k[1]) / (sig * 1.25)) ** 2))
    rgba = mpl.colormaps["YlOrRd"](0.25 + 0.75 * np.clip(I, 0, 1))
    rgba[..., 3] = np.clip(I * 1.6, 0, 1)
    im = ax.imshow(rgba, extent=(cx - 0.87 * sx, cx + 0.87 * sx, cy - 1.05 * sx, cy + 1.05 * sx), origin="lower", zorder=3,
                   interpolation="bilinear")
    im.set_clip_path(outer)
    for (px, py), ls in ((k, "-"), (j, (0, (1.5, 1.2)))):
        ax.add_patch(Ellipse((cx + px * sx, cy + py * sx), 0.30 * sx, 0.40 * sx, fc="none", ec=ps.INK, lw=0.45, ls=ls, zorder=5))
    if labels:
        txt(ax, cx + 0.93 * sx, cy + 0.20 * sx, "k", size=5.2, style="italic", ha="left")
        txt(ax, cx + 0.88 * sx, cy - 0.42 * sx, "j", size=5.2, style="italic", ha="left")
    return cx, cy, sx


def step(ax, x, y, n, r=1.6):
    ax.add_patch(Circle((x, y), r, fc=ps.INK, ec="none", zorder=6))
    txt(ax, x, y - 0.05, str(n), size=5.8, bold=True, color=ps.WHITE, z=7)


def lane(ax, x, y, w, h, color, title, sub=None):
    box(ax, x, y, w, h, fc=ps.tint(color, 0.93), ec=color, lw=0.7, r=1.2)
    ax.add_patch(Rectangle((x + 1.6, y + h - 3.55), 1.5, 1.5, fc=color, ec="none", zorder=5))
    txt(ax, x + 4.0, y + h - 2.8, title, size=6.0, bold=True, ha="left")
    if sub:
        txt(ax, x + w - 1.6, y + h - 2.8, sub, size=5.3, ha="right")


# =========================================================================================================== Fig 1a
def fig1a(ax, W=177.0, H=47.0):
    top = H - 4.6
    # ---------------- test beds
    cw, gap, ch = 21.0, 1.5, 32.5
    header(ax, 0.0, H, "Test beds with known truth", w=3 * cw + 2 * gap)
    y0 = top - ch
    beds = [("Permutation null", "outcome shuffled,\nno structure left"),
            ("Structured null", "simulated outcome:\nthe claim is false"),
            ("PET spike-in", "planted signal, then\nscanner blur")]
    for i, (name, cap) in enumerate(beds):
        x = i * (cw + gap)
        box(ax, x, y0, cw, ch, fc=ps.WHITE, ec=ps.G3, lw=0.5, r=1.2)
        txt(ax, x + cw / 2, y0 + 10.6, name, size=6.0, bold=True)
        txt(ax, x + cw / 2, y0 + 5.2, cap, size=5.3, linespacing=1.15)
        gy = y0 + 14.2
        if i == 0:
            mini_scatter(ax, x + 1.7, gy + 3.6, 7.8, 0.85, 3)
            arrow(ax, (x + 9.9, gy + 7.4), (x + 11.3, gy + 7.4), lw=0.5, ms=4)
            mini_scatter(ax, x + 11.9, gy + 3.6, 7.8, 0.0, 11)
        elif i == 1:
            dag(ax, x + 2.6, gy + 2.2, s=1.13)
        else:
            brain(ax, x + 0.7, gy + 2.2, 8.4)
            arrow(ax, (x + 9.3, gy + 7.4), (x + 10.7, gy + 7.4), lw=0.5, ms=4)
            brain(ax, x + 10.9, gy + 2.2, 8.4, blur=0.12, labels=True)
    xb = 3 * cw + 2 * gap
    txt(ax, xb / 2, y0 - 3.0, "878 claim-dataset runs, identical for every agent", size=5.3)
    # ---------------- who designs the test
    lx, lw_ = 72.5, 66.5
    header(ax, lx, H, "Who designs the test?", w=lw_)
    h1, h2, h3, g = 17.0, 11.0, 10.0, 1.7
    y1 = top - h1
    y2 = y1 - g - h2
    y3 = y2 - g - h3
    # lane 1: sequential agent
    lane(ax, lx, y1, lw_, h1, ps.POPPER, "Sequential agent (POPPER)")
    cy = y1 + 6.4
    chip(ax, lx + 7.5, cy, color=ps.POPPER)
    for k in range(3):
        testcard(ax, lx + 17.0 + k * 1.5, cy - 4.2 + k * 0.7, color=ps.POPPER, z=4 + 3 * k, show_p=(k == 2))
    arrow(ax, (lx + 11.8, cy), (lx + 16.6, cy), lw=0.6, color=ps.INK)
    arrow(ax, (lx + 21.0, cy - 4.6), (lx + 8.5, cy - 2.6), lw=0.5, rad=-0.35, ms=4)
    txt(ax, lx + 36.3, cy + 2.0, "k sub-tests, each with", size=5.3)
    txt(ax, lx + 36.3, cy - 0.3, "its own variables", size=5.3)
    txt(ax, lx + 36.3, cy - 2.6, "and direction", size=5.3)
    arrow(ax, (lx + 26.4, cy), (lx + 27.8, cy), lw=0.6)
    arrow(ax, (lx + 44.9, cy), (lx + 46.9, cy), lw=0.6)
    box(ax, lx + 47.3, cy - 3.3, 18.0, 6.6, fc=ps.WHITE, ec=ps.POPPER, lw=0.6, r=0.8, z=4)
    txt(ax, lx + 56.3, cy + 1.2, "e-values multiplied", size=5.3)
    txt(ax, lx + 56.3, cy - 1.3, "validated if E ≥ 1/α", size=5.3)
    # lane 2: one-shot agent
    lane(ax, lx, y2, lw_, h2, ps.ONESHOT, "One-shot agent")
    cy = y2 + 3.9
    chip(ax, lx + 7.5, cy, color=ps.ONESHOT)
    arrow(ax, (lx + 11.8, cy), (lx + 16.6, cy), lw=0.6)
    testcard(ax, lx + 17.0, cy - 3.2, h=6.4, color=ps.ONESHOT)
    arrow(ax, (lx + 23.6, cy), (lx + 28.6, cy), lw=0.6)
    txt(ax, lx + 29.4, cy, "one analysis; the LLM states the verdict", size=5.3, ha="left")
    # lane 3: oracle
    lane(ax, lx, y3, lw_, h3, ps.ORACLE, "Oracle")
    cy = y3 + 3.6
    testcard(ax, lx + 17.0, cy - 2.9, h=5.8, color=ps.ORACLE, n=2)
    arrow(ax, (lx + 23.6, cy), (lx + 28.6, cy), lw=0.6)
    txt(ax, lx + 29.4, cy, "the pre-specified correct test, p < α", size=5.3, ha="left")
    # bus from test beds to lanes
    xm = (xb + lx) / 2
    ax.plot([xb + 0.6, xm], [y0 + ch / 2] * 2, color=ps.INK, lw=0.6, zorder=3)
    ax.plot([xm, xm], [y3 + h3 / 2, y1 + h1 / 2], color=ps.INK, lw=0.6, zorder=3)
    for yy in (y1 + h1 / 2, y2 + h2 / 2, y3 + h3 / 2):
        arrow(ax, (xm, yy), (lx - 0.4, yy), lw=0.6, ms=4.5)
    # ---------------- scoring
    sx = lx + lw_ + 6.0
    sw = W - 0.8 - sx
    header(ax, sx, H, "Scored against truth", w=sw)
    cwid, chei = 9.6, 7.4
    gx, gy = sx + sw - 2 * cwid, top - 5.2 - 2 * chei
    txt(ax, gx + cwid, top - 1.6, "verdict", size=5.3)
    txt(ax, gx + cwid / 2, top - 4.0, "validated", size=5.3)
    txt(ax, gx + 1.5 * cwid, top - 4.0, "not", size=5.3)
    for r, rl in enumerate(("claim\nfalse", "claim\ntrue")):
        yy = gy + (1 - r) * chei
        txt(ax, gx - 1.0, yy + chei / 2, rl, size=5.3, ha="right", linespacing=1.05)
        for c in range(2):
            hot = c == 0
            ax.add_patch(Rectangle((gx + c * cwid, yy), cwid, chei, fc=(ps.G1 if r == 0 else ps.G4) if hot else ps.WHITE,
                                   ec=ps.INK, lw=0.5, zorder=2))
    txt(ax, gx + cwid / 2, gy + 1.5 * chei, "Type-I\nerror", size=5.3, color=ps.WHITE, linespacing=1.05, bold=True)
    txt(ax, gx + cwid / 2, gy + 0.5 * chei, "power", size=5.3, bold=True)
    txt(ax, sx + sw / 2, gy - 3.2, "and localisation: validated", size=5.3)
    txt(ax, sx + sw / 2, gy - 5.7, "for the right region?", size=5.3)
    for yy in (y1 + h1 / 2, y2 + h2 / 2, y3 + h3 / 2):
        ax.plot([lx + lw_ + 0.4, lx + lw_ + 2.6], [yy, yy], color=ps.INK, lw=0.6, zorder=3)
    ax.plot([lx + lw_ + 2.6] * 2, [y3 + h3 / 2, y1 + h1 / 2], color=ps.INK, lw=0.6, zorder=3)
    arrow(ax, (lx + lw_ + 2.6, gy + chei), (gx - 8.2, gy + chei), lw=0.6, ms=4.5)


# =========================================================================================================== Fig 2a
def fig2a(ax, W=176.5, H=41.0):
    mono = "DejaVu Sans Mono"
    top = H - 4.6
    y0, hh = 1.0, top - 1.0
    ym = y0 + hh / 2
    # ---- claim
    header(ax, 0.0, H, "The model reads the claim", w=40.4)
    headcard(ax, 0.0, y0, 28.0, hh, "Claim", "#00A087", fc="#E3F3EF")   # 12-03 (author): the reference style teal band                 # v11: the claim is neutral text (no amber)
    txt(ax, 14.0, y0 + hh - 13.5, "\u201cHigher entorhinal tau\nis associated with\nworse memory in\namyloid-positive adults,\nafter adjustment for\nage and sex.\u201d", size=5.6,
        style="italic", linespacing=1.15)       # the claim states the covariates that the record carries (adjust: age, sex)
    ax.plot([3.0, 25.0], [y0 + 10.4] * 2, color=ps.G3, lw=0.5)
    txt(ax, 14.0, y0 + 7.8, "+ data dictionary", size=5.6, bold=True)
    txt(ax, 14.0, y0 + 3.5, "column names, units,\ncoding (no data rows)", size=5.2, linespacing=1.1)
    # ---- LLM
    arrow(ax, (28.4, ym), (31.2, ym), lw=0.9, color=ps.TYPED, ms=6)
    chip(ax, 36.0, ym, color=ps.TYPED, w=8.8, h=4.8)
    txt(ax, 36.0, ym - 5.0, "1 call", size=5.3)
    arrow(ax, (40.8, ym), (43.6, ym), lw=0.9, color=ps.TYPED, ms=6)
    # ---- typed record
    rx, rw = 44.0, 37.5
    header(ax, rx, H, "\u2026 and writes a typed record", w=rw)
    headcard(ax, rx, y0, rw, hh, "Typed record", ps.TYPED, fc=ps.tint(ps.TYPED, 0.90))
    # 12-07 (review 4): a record with an adjustment set is an independent association in the grammar (Methods), so the
    # example uses that type; the type runs over two rows like the directions, and the rows are 2.75 mm apart to fit
    rows = [("type", "independent"), ("", "association"), ("exposure", "tau_entorhinal"), ("", "higher"), ("outcome", "memory_score"),
            ("", "worse"), ("population", "amyloid = positive"), ("adjust", "age, sex")]
    yy = y0 + hh - 7.6
    for k, v in rows:
        if k:
            txt(ax, rx + 2.2, yy, k, size=5.1, ha="left", family=mono, color=ps.INK2)
        txt(ax, rx + 15.5, yy, v, size=5.1, ha="left", family=mono)
        yy -= 2.75
    txt(ax, rx + rw / 2, y0 + 3.6, "4 claim types; direction as\nworse / better, never as a sign", size=5.2, linespacing=1.1)
    # ---- system
    sx, sw = rx + rw + 3.6, 44.5
    arrow(ax, (rx + rw + 0.4, ym), (sx - 0.4, ym), lw=0.9, color=ps.TYPED, ms=6)
    header(ax, sx, H, "The system owns the test", w=sw)
    headcard(ax, sx, y0, sw, hh, "Fixed code", "#3C5488", fc="#EEF0F6")   # 12-03 (author): the reference style navy band
    px, pw = sx + 2.5, sw - 5.0
    py = y0 + hh - 15.2
    box(ax, px, py, pw, 9.6, fc=ps.WHITE, ec="none", r=0.6)   # 12-03: white table on the navy band
    txt(ax, px + 1.6, py + 7.6, "polarity table", size=5.5, bold=True, ha="left")
    for i, (c, v) in enumerate((("memory_score", "higher = better"), ("cdr_sb", "higher = worse"))):
        txt(ax, px + 1.6, py + 4.7 - i * 2.8, c, size=5.0, ha="left", family=mono)
        txt(ax, px + pw - 1.6, py + 4.7 - i * 2.8, v, size=5.0, ha="right", family=mono)
    arrow(ax, (sx + sw / 2, py - 0.3), (sx + sw / 2, py - 2.0), lw=0.6, ms=4)
    txt(ax, sx + sw / 2, py - 3.9, "memory_score ~ tau_entorhinal", size=5.0, family=mono)
    txt(ax, sx + sw / 2, py - 6.6, "+ age + sex", size=5.0, family=mono)
    arrow(ax, (sx + sw / 2, py - 8.1), (sx + sw / 2, py - 9.8), lw=0.6, ms=4)
    txt(ax, sx + sw / 2, py - 11.8, "a single test: slope < 0", size=5.4)
    txt(ax, sx + sw / 2, y0 + 2.6, "p-value, e-value, verdict", size=5.4, bold=True)
    # ---- division of labour
    mx = sx + sw + 4.2
    header(ax, mx, H, "Who decides what", w=W - mx)
    cols = [("Sequential", ps.POPPER), ("One-shot", ps.ONESHOT), ("Typed", ps.TYPED)]
    rws = [("variables", "LLL"), ("sign of effect", "LLC"), ("test", "LLC"), ("no. of tests", "k>=1"), ("verdict", "CLC")]
    CW, RH = 8.7, 4.5
    cx0 = W - 3 * CW + CW / 2
    yr0 = top - 9.2                                    # centre of the first body row
    yh1, yh0 = top - 0.4, yr0 + RH / 2                 # header band: top, bottom
    ax.add_patch(Rectangle((mx, yh0), W - mx, yh1 - yh0, fc="#F4F4F4", ec="none", zorder=1))
    ax.plot([mx, W], [yh1] * 2, color=ps.INK, lw=0.6, zorder=3)
    ax.plot([mx, W], [yh0] * 2, color=ps.INK, lw=0.4, zorder=3)
    for j, (cn, cc) in enumerate(cols):
        cx = cx0 + j * CW
        ax.add_patch(Rectangle((cx - 0.9, yh1 - 2.5), 1.8, 1.8, fc=cc, ec="none", zorder=5))
        txt(ax, cx, yh1 - 4.6, cn, size=5.0)
    for i, (rn, code) in enumerate(rws):
        yy = yr0 - i * RH
        txt(ax, mx + 1.0, yy, rn, size=5.4, ha="left")
        if i:
            ax.plot([mx, W], [yy + RH / 2] * 2, color=ps.G4, lw=0.4, zorder=2)
        for j, (cn, cc) in enumerate(cols):
            cx = cx0 + j * CW
            if rn == "no. of tests":
                txt(ax, cx, yy, ("k", "\u2265 1", "1")[j], size=5.6, bold=(j == 2))
            elif code[j] == "L":
                ax.add_patch(Circle((cx, yy), 1.2, fc=cc, ec="none", zorder=5))
            else:
                ax.add_patch(Rectangle((cx - 1.1, yy - 1.1), 2.2, 2.2, fc=ps.WHITE, ec=ps.INK, lw=0.7, zorder=5))
    yl = yr0 - 5 * RH
    ax.plot([mx, W], [yl + RH / 2] * 2, color=ps.INK, lw=0.6, zorder=3)
    ax.add_patch(Circle((mx + 2.1, yl - 0.2), 1.1, fc=ps.G2, ec="none", zorder=5))
    txt(ax, mx + 4.1, yl - 0.2, "LLM", size=5.3, ha="left")
    ax.add_patch(Rectangle((mx + 12.1, yl - 1.2), 2.0, 2.0, fc=ps.WHITE, ec=ps.INK, lw=0.7, zorder=5))
    txt(ax, mx + 15.3, yl - 0.2, "fixed code", size=5.3, ha="left")


# =========================================================================================================== Fig 4a
def paper_icon(ax, x, y, w=7.0, h=9.0, n=3):
    for k in range(n):
        xx, yy = x + k * 1.1, y + k * 0.9
        ax.add_patch(Rectangle((xx, yy), w, h, fc=ps.WHITE, ec=ps.INK, lw=0.5, zorder=3 + k))
        if k == n - 1:
            for i in range(5):
                ly = yy + h - 1.5 - i * 1.4
                ax.plot([xx + 1.0, xx + w - (1.0 if i % 3 else 2.4)], [ly, ly], color=ps.G3, lw=0.6, zorder=3 + k)


def person(ax, cx, cy, s=1.0, color=ps.INK):
    ax.add_patch(Circle((cx, cy + 2.3 * s), 1.15 * s, fc=ps.WHITE, ec=color, lw=0.6, zorder=5))
    th = np.linspace(0, np.pi, 30)
    ax.plot(cx + 2.1 * s * np.cos(th), cy - 1.6 * s + 2.6 * s * np.sin(th), color=color, lw=0.6, zorder=5)
    ax.plot([cx - 2.1 * s, cx + 2.1 * s], [cy - 1.6 * s] * 2, color=color, lw=0.6, zorder=5)


def check(ax, cx, cy, s=1.0, color=ps.INK):
    ax.plot([cx - 0.9 * s, cx - 0.2 * s, cx + 1.1 * s], [cy, cy - 0.8 * s, cy + 0.9 * s], color=color, lw=0.9, zorder=7,
            solid_capstyle="round", solid_joinstyle="round")


def pill(ax, x, y, w, h, text, fc=ps.WHITE, ec=ps.INK, size=5.3, lw=0.5, bold=False):
    box(ax, x, y, w, h, fc=fc, ec=ec, lw=lw, r=h / 2, z=4)
    txt(ax, x + w / 2, y + h / 2 - 0.05, text, size=size, bold=bold)


def fig4a(ax, grid, W=176.5, H=50.0):
    """grid: DataFrame with columns cohort (display name), external (bool), amy, tau, fdg (people per block; 0 = none)."""
    top = H - 4.6
    # ---------------- 1 claims
    header(ax, 0.0, H, "Published claims", w=33.0)
    paper_icon(ax, 0.6, top - 13.5)
    txt(ax, 5.4, top - 16.2, "164 papers", size=5.3)
    arrow(ax, (11.6, top - 8.0), (14.2, top - 8.0), lw=0.6)
    chip(ax, 19.0, top - 8.0, color=ps.TYPED, w=8.4, h=4.4)
    txt(ax, 19.0, top - 12.4, "drafts", size=5.3)
    box(ax, 26.4, top - 10.4, 5.0, 4.8, fc=ps.WHITE, ec=ps.INK, lw=0.6, r=0.7, z=4)     # curation against the gold standard
    check(ax, 28.9, top - 8.0, s=0.9, color=ps.TYPED)
    txt(ax, 29.4, top - 12.4, "curation", size=5.3)
    arrow(ax, (23.6, top - 8.0), (26.0, top - 8.0), lw=0.6)
    for k in range(3):
        box(ax, 6.0 + k * 1.2, 4.8 + k * 1.0, 21.0, 9.6, fc=ps.tint(ps.TYPED, 0.84), ec=ps.TYPED, lw=0.7, r=0.8, z=3 + k)
    txt(ax, 18.9, 13.8, "curated typed records", size=5.3, z=9)
    txt(ax, 18.9, 10.6, "266 claims", size=6.0, bold=True, z=9)
    arrow(ax, (18.9, top - 14.8), (18.9, 17.6), lw=0.6)
    # ---------------- 2 readings
    x2 = 40.0
    header(ax, x2, H, "Every admissible reading", w=39.5)
    box(ax, x2, top - 30.0, 17.0, 22.0, fc=ps.ZEBRA, ec=ps.G2, lw=0.7, r=1.4)            # v11: neutral claim card
    txt(ax, x2 + 8.5, top - 19.0, "“Tau is\nassociated\nwith faster\ncognitive\ndecline.”", size=5.4, style="italic", linespacing=1.15)
    for i, lab in enumerate(("CDR-SB slope", "MMSE slope", "ADAS-Cog slope")):
        yy = top - 12.4 - i * 7.0
        pill(ax, x2 + 22.0, yy, 17.5, 4.6, lab, ec=ps.TYPED, fc=ps.tint(ps.TYPED, 0.86))
        arrow(ax, (x2 + 17.3, top - 19.0), (x2 + 21.6, yy + 2.3), lw=0.5, ms=4)
    txt(ax, x2 + 19.8, 6.9, "851 readings", size=6.0, bold=True)
    txt(ax, x2 + 19.8, 3.7, "the claim does not say which", size=5.3)
    arrow(ax, (27.6 + 2.6, 10.0), (x2 - 0.6 + 0.0, top - 19.0), lw=0.6, rad=-0.25)
    # ---------------- 3 cohorts
    x3 = 87.0
    header(ax, x3, H, "Cohorts outside the source", w=49.5)
    gx, gy, cw, rh = x3 + 14.5, 5.4, 7.6, 3.05
    n = len(grid)
    vmax = float(np.nanmax(grid[["amy", "tau", "fdg"]].to_numpy()))
    FAM = (ps.TRACER["amyloid"], ps.TRACER["tau"], ps.TRACER["fdg"])   # v11 (R6): amyloid sky, tau slate-lilac, FDG mint
    for j, cn in enumerate(("amyloid", "tau", "FDG")):
        txt(ax, gx + (j + 0.5) * cw, top - 1.3, cn, size=5.3, bold=True, color=FAM[j])
    yrow = {}
    for i, r in enumerate(grid.itertuples()):
        yy = top - 4.4 - i * rh - (1.2 if r.external else 0.0)
        yrow[r.cohort] = yy
        txt(ax, gx - 1.0, yy, r.cohort, size=5.0, ha="right")
        for j, v in enumerate((r.amy, r.tau, r.fdg)):
            cx = gx + (j + 0.5) * cw
            if v and v > 0:
                if i == 0:   # the example claim's source cohort: shown open = not used for this claim
                    ax.add_patch(Circle((cx, yy), 0.35 + 1.05 * np.sqrt(v / vmax) - 0.2, fc=ps.WHITE, ec=ps.G2, lw=0.6, zorder=4))
                else:
                    ax.add_patch(Circle((cx, yy), 0.35 + 1.05 * np.sqrt(v / vmax), fc=FAM[j], ec="none", zorder=4))
            else:
                ax.plot([cx - 0.5, cx + 0.5], [yy, yy], color=ps.G4, lw=0.5, zorder=3)
    # source cohort of the example claim struck out
    ys = yrow[grid.cohort.iloc[0]]
    txt(ax, gx + 3 * cw + 1.2, ys, "source cohort\nof the claim:\nexcluded", size=5.0, ha="left", linespacing=1.0)
    yext = [v for k, v in yrow.items() if k in set(grid[grid.external].cohort)]
    if yext:
        txt(ax, gx + 3 * cw + 1.2, float(np.mean(yext)), "external", size=5.0, ha="left")
    txt(ax, gx + 3 * cw + 1.2, yrow[grid.cohort.iloc[3]], "4,052 people,\n59 blocks", size=5.0, ha="left", linespacing=1.1)
    arrow(ax, (x2 + 40.2, top - 19.0), (x3 + 1.0, top - 19.0), lw=0.6)
    # ---------------- 4 evidence
    x4 = 139.5
    header(ax, x4, H, "Evidence that accumulates", w=W - x4)
    steps = [("one typed test per block", "e-value"), ("across blocks", "multiply"), ("across readings", "take the minimum"),
             ("across claims", "e-BH, q = 0.10")]
    bw = W - x4
    for i, (a, b) in enumerate(steps):
        yy = top - 6.6 - i * 7.7
        box(ax, x4, yy, bw, 6.0, fc=ps.G5 if i < 3 else ps.WHITE, ec="none" if i < 3 else ps.INK, lw=0.6, r=0.8)
        txt(ax, x4 + 1.6, yy + 3.0, a, size=5.3, ha="left")
        txt(ax, x4 + bw - 1.6, yy + 3.0, b, size=5.3, ha="right", bold=True)
        if i < 3:
            arrow(ax, (x4 + bw / 2, yy - 0.2), (x4 + bw / 2, yy - 1.5), lw=0.5, ms=3.5)
    yv = top - 6.6 - 3 * 7.7 - 7.4
    arrow(ax, (x4 + bw / 2, yv + 7.2), (x4 + bw / 2, yv + 5.6), lw=0.5, ms=3.5)
    pill(ax, x4, yv, 13.6, 4.8, "supported", fc=ps.TYPED, ec=ps.TYPED)
    ax.texts[-1].set_color(ps.WHITE)
    pill(ax, x4 + 14.6, yv, 9.6, 4.8, "not", fc=ps.WHITE, ec=ps.G2)
    pill(ax, x4 + 25.2, yv, bw - 25.2, 4.8, "reversed", fc=ps.WHITE, ec=ps.INK)
    yb0, yb1 = top - 6.6 - 3 * 7.7, top - 0.6
    ax.plot([x4 - 1.6] * 2, [yb0, yb1], color=ps.INK, lw=0.6, zorder=3)
    ya = yrow[grid.cohort.iloc[6]]
    arrow(ax, (gx + 3 * cw + 1.6, ya), (x4 - 1.9, ya), lw=0.6)
