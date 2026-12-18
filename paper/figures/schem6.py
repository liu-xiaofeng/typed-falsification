"""Schematic panels, figure system v6 (2026-11-25): Fig 1a concept panel, Fig 2a, Fig 4a.

Look taken from current Nature Portfolio papers on AI agents (2026): a left-to-right flow of input, system and output;
large rounded containers with a pale tint and a thin outline; white cards inside; sentence-case labels; thin dark arrows;
one colour per role. Colour still encodes WHO DECIDES THE TEST (paperstyle): vermillion sequential agent, green one-shot
agent, blue typed falsification, black correct test. Every drawing is synthetic (no participant data); numbers shown inside
a schematic are illustrations and are labelled as such in the legend.
All coordinates are millimetres at final size (y up)."""
import numpy as np
from matplotlib.patches import Circle, Ellipse, Rectangle

import paperstyle as ps
import schem
from schem import arrow, box, chip, header, txt

CARD_EC = "#B5BAC1"
SOFT = "#F4F5F7"


# ----------------------------------------------------------------------------------------------------------- primitives
def cross(ax, cx, cy, s=1.0, color=ps.POPPER, lw=1.1):
    for d in (-1, 1):
        ax.plot([cx - 0.9 * s, cx + 0.9 * s], [cy - 0.9 * s * d, cy + 0.9 * s * d], color=color, lw=lw, zorder=7, solid_capstyle="round")


def tick(ax, cx, cy, s=1.0, color=ps.TYPED, lw=1.1):
    ax.plot([cx - 1.0 * s, cx - 0.25 * s, cx + 1.15 * s], [cy - 0.05 * s, cy - 0.85 * s, cy + 0.95 * s], color=color, lw=lw, zorder=7,
            solid_capstyle="round", solid_joinstyle="round")


def soft(c, alpha=0.62):
    """2026-12-16 (author): the two comparison lanes of Fig. 1a drawn as if semi-transparent over white (same hue as in
    panels b-f, only lighter), so that typed falsification stands out."""
    return ps.tint(c, 1.0 - alpha)


def textw(s, size, bold=False):
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath
    fp = FontProperties(family="Nimbus Sans", weight="bold" if bold else "normal", size=size)
    return TextPath((0, 0), s, prop=fp).get_extents().width * 0.3528


def tag(ax, x, cy, text, color, filled=False, size=5.0, h=2.9):
    """Small rounded label; returns its right edge."""
    w = textw(text, size) + 2.4
    box(ax, x, cy - h / 2, w, h, fc=color if filled else ps.WHITE, ec=color, lw=0.5, r=h / 2, z=5)
    txt(ax, x + w / 2, cy - 0.05, text, size=size, color=ps.WHITE if filled else color, z=7)
    return x + w


def tab(ax, x, cy, title, color, size=6.0, h=3.6):
    """v8: filled title tab of a lane (white bold text); returns its right edge."""
    w = textw(title, size, bold=True) + 3.4
    box(ax, x, cy - h / 2, w, h, fc=color, ec="none", r=1.0, z=5)
    txt(ax, x + w / 2, cy - 0.05, title, size=size, bold=True, color=ps.WHITE, z=7)
    return x + w


def lane(ax, x, y, w, h, color, title, tagtext=None, sub=None, strong=False, fill=None, lw=None, tagfilled=False):
    box(ax, x, y, w, h, fc=ps.tint(color, fill if fill is not None else (0.82 if strong else 0.87)), ec=color,
        lw=lw if lw is not None else (1.2 if strong else 0.7), r=1.6)
    ty = y + h - 2.9
    xe = tab(ax, x + 1.3, ty, title, color)
    if tagtext:
        tag(ax, xe + 1.4, ty, tagtext, color, filled=tagfilled)
    if sub:
        txt(ax, x + w - 2.0, ty, sub, size=5.2, ha="right", color=ps.INK)


def flat_scatter(ax, x, y, s, seed=11, n=22):
    """No association: a flat cloud with a flat fitted line."""
    rng = np.random.default_rng(seed)
    u, v = np.clip(rng.normal(size=n), -1.7, 1.7), np.clip(rng.normal(size=n), -1.7, 1.7)
    ax.plot([x, x, x + s], [y + s, y, y], color=ps.INK, lw=0.45, zorder=3)
    ax.plot(x + s * (0.52 + u / 4.2), y + s * (0.52 + v / 4.2), "o", ms=1.35, mfc=ps.G2, mec="none", zorder=4)
    ax.plot([x + 0.08 * s, x + 0.96 * s], [y + 0.52 * s] * 2, color=ps.INK, lw=0.6, zorder=5)


def two_causes(ax, x, y, w=11.0, h=9.6):
    """Regions A and B drive the outcome Y equally: 'A is more strongly related to Y than B' is false by construction."""
    r = 1.55
    A, B, Y = (x + r, y + h - r), (x + r, y + r), (x + w - r, y + h / 2)
    for (cx, cy), lab in ((A, "A"), (B, "B"), (Y, "Y")):
        ax.add_patch(Circle((cx, cy), r, fc=ps.WHITE, ec=ps.INK, lw=0.5, zorder=4))
        txt(ax, cx, cy - 0.05, lab, size=5.2, style="italic", z=6)
    for (x0, y0) in (A, B):
        d = np.hypot(Y[0] - x0, Y[1] - y0)
        ux, uy = (Y[0] - x0) / d, (Y[1] - y0) / d
        arrow(ax, (x0 + r * ux, y0 + r * uy), (Y[0] - (r + 0.15) * ux, Y[1] - (r + 0.15) * uy), lw=0.8, ms=4.5)
    txt(ax, x + w * 0.44, y + h / 2 - 0.05, "=", size=6.0, z=6)


def subtest_table(ax, x, y, w, h, rows, color):
    """White card listing the agent's sub-tests: index, test in words, p value."""
    box(ax, x, y, w, h, fc=ps.WHITE, ec=color, lw=0.6, r=0.9, z=4)
    n = len(rows)
    rh = h / n
    for i, (idx, what, p, grey) in enumerate(rows):
        yy = y + h - (i + 0.5) * rh
        if i:
            ax.plot([x + 0.9, x + w - 0.9], [yy + rh / 2] * 2, color=ps.G4, lw=0.4, zorder=5)
        txt(ax, x + 2.0, yy - 0.05, idx, size=5.0, color=ps.INK2, style="italic" if idx == "k" else "normal")
        txt(ax, x + 4.3, yy - 0.05, what, size=5.0, ha="left", color=ps.G2 if grey else ps.INK, style="italic" if grey else "normal")
        if p:
            txt(ax, x + w - 1.5, yy - 0.05, p, size=5.0, ha="right")


def kv_card(ax, x, y, w, h, title, rows, color, kx=1.6, vx=11.6, pitch=2.65, size=5.0):
    box(ax, x, y, w, h, fc=ps.WHITE, ec=color, lw=0.8, r=0.9, z=4)
    box(ax, x, y + h - 3.3, w, 3.3, fc=color, ec=color, lw=0.8, r=0.9, z=5)          # v8: filled header band
    ax.add_patch(Rectangle((x, y + h - 3.3), w, 1.6, fc=color, ec=color, lw=0.8, zorder=5))
    txt(ax, x + kx, y + h - 1.7, title, size=5.3, bold=True, ha="left", color=ps.WHITE, z=7)
    yy = y + h - 5.3
    for k, v in rows:
        txt(ax, x + kx, yy, k, size=size, ha="left", color=ps.INK2)
        txt(ax, x + vx, yy, v, size=size, ha="left")
        yy -= pitch


def verdict(ax, x, cy, w, text, color, filled, h=4.8):
    box(ax, x, cy - h / 2, w, h, fc=color if filled else ps.WHITE, ec=color, lw=0.7, r=h / 2, z=4)
    txt(ax, x + w / 2, cy - 0.05, text, size=5.4, bold=True, color=ps.WHITE if filled else color, z=7)


# =========================================================================================================== Fig 1a
def scatter_fit(ax, x, y, w, h, color, seed=5, n=20, rho=0.8):
    """Mini scatter with a fitted line: one variable against the outcome."""
    rng = np.random.default_rng(seed)
    u = np.clip(rng.normal(size=n), -1.6, 1.6)
    v = np.clip(rho * u + np.sqrt(1 - rho ** 2) * rng.normal(size=n), -1.6, 1.6)
    ax.plot([x, x, x + w], [y + h, y, y], color=ps.INK, lw=0.45, zorder=5)
    ax.plot(x + w * (0.52 + u / 3.9), y + h * (0.50 + v / 3.9), "o", ms=1.45, mfc=ps.tint(color, 0.35), mec="none", zorder=6)
    b = np.polyfit(u, v, 1)
    xs = np.array([-1.7, 1.7])
    ax.plot(x + w * (0.52 + xs / 3.9), y + h * (0.50 + (b[0] * xs + b[1]) / 3.9), color=color, lw=0.9, zorder=7, solid_capstyle="round")


def two_bars(ax, x, y, w, h, color, labels=("ent.", "hip.")):
    """Mini bar pair of equal height: the two slopes do not differ."""
    ax.plot([x, x + w], [y, y], color=ps.INK, lw=0.45, zorder=5)
    bw = w * 0.30
    for k, lab in enumerate(labels):
        bx = x + w * (0.12 + 0.46 * k)
        hh = h * (0.74 if k == 0 else 0.70)
        ax.add_patch(Rectangle((bx, y), bw, hh, fc=ps.tint(color, 0.30), ec=color, lw=0.6, zorder=6))
        ax.plot([bx + bw / 2] * 2, [y + hh - h * 0.15, y + hh + h * 0.15], color=ps.INK, lw=0.5, zorder=7)
        txt(ax, bx + bw / 2, y - 1.35, lab, size=5.0, color=ps.INK2)


def numchip(ax, cx, cy, s, color, w=4.6, h=5.4):
    box(ax, cx - w / 2, cy - h / 2, w, h, fc=ps.WHITE, ec=color, lw=0.8, r=0.8, z=4)
    txt(ax, cx, cy - 0.05, s, size=5.2, bold=True, color=color, style="italic" if s == "k" else "normal")


def colhead(ax, x, H, text, sub=None):
    """Column heading of the concept panel: bold, with an optional grey qualifier on the same line."""
    txt(ax, x, H - 1.7, text, size=6.4, bold=True, ha="left")
    if sub:
        txt(ax, x + textw(text, 6.4, bold=True) + 1.4, H - 1.75, sub, size=5.2, ha="left", color=ps.INK2)


def fig1a(ax, W=176.5, H=53.0):
    """The problem at a glance: one claim, three ways to a verdict, and the test that each way runs."""
    top = H - 4.0
    # ---------------------------------------------------------------- column 1: the claim and the test beds
    c1 = 41.5   # 12-02 (author): use the room on the right
    colhead(ax, 0.0, H, "A claim, and data with known truth")
    ch = 12.0
    box(ax, 0.0, top - ch, c1, ch, fc=ps.ZEBRA, ec=ps.G2, lw=0.8, r=1.4)                   # v11: neutral claim card
    txt(ax, 2.0, top - 2.2, "Claim", size=5.6, bold=True, ha="left")
    txt(ax, c1 / 2, top - 7.4, "“Entorhinal tau is more strongly\nrelated to memory decline\nthan hippocampal tau.”", size=5.4,
        style="italic", linespacing=1.15)
    gap = 1.0
    y_hi = top - ch - 1.3
    rh = (y_hi - 0.2 - 2 * gap) / 3
    beds = [("Shuffled data", "outcome shuffled:\nunrelated to every exposure"),   # 12-09: matches the text (outcome block permuted)
            ("Realistic false claim", "real exposures, simulated\noutcome: the claim is false"),
            ("Planted signal", "signal added to one region,\nblurred into its neighbour")]
    ymid = {}
    for i, (name, cap) in enumerate(beds):
        y = y_hi - (i + 1) * rh - i * gap
        ymid[i] = y + rh / 2
        ex = i == 1
        kc = (ps.KIND["shuffled"], ps.KIND["realistic"], ps.KIND["planted"])[i]
        kb = (ps.KIND_BAND["shuffled"], ps.KIND_BAND["realistic"], ps.KIND_BAND["planted"])[i]   # v11 (R4): card tint + tab edge
        box(ax, 0.0, y, c1, rh, fc=kb, ec=ps.INK if ex else kc, lw=1.0 if ex else 0.7, r=1.4)
        txt(ax, 14.2, y + rh - 2.7, name, size=5.6, bold=True, ha="left")
        txt(ax, 14.2, y + rh - 7.0, cap, size=5.0, ha="left", linespacing=1.12, color=ps.INK)
        if i == 0:
            flat_scatter(ax, 2.8, y + rh / 2 - 4.1, 8.2)
        elif i == 1:
            two_causes(ax, 1.8, y + rh / 2 - 4.5, w=10.6, h=9.0)
        else:
            schem.brain(ax, 2.8, y + rh / 2 - 5.0, 8.0, blur=0.12)
    # ---------------------------------------------------------------- column 2: who writes the test, and the test that is run
    lx, lw_ = 47.0, 100.5
    pw = 30.0
    px = lx + lw_ - 2.0 - pw
    colhead(ax, lx, H, "Who writes the test?")
    colhead(ax, px, H, "The test that is run")
    h1, h2, h3, g = 16.0, 7.2, 22.4, 1.6   # 12-16 (author): 2.6 mm moved from the sequential lane to typed falsification
    P1, O1 = soft(ps.POPPER), soft(ps.ONESHOT)
    y1 = top - h1
    y2 = y1 - g - h2
    y3 = y2 - g - h3
    # --- lane 1: sequential agent
    lane(ax, lx, y1, lw_, h1, P1, "The agent, test after test", tagtext="Sequential agent (POPPER)", fill=0.90, lw=0.6)
    cy1 = y1 + 6.9
    chip(ax, lx + 6.8, cy1, color=P1, w=8.2, h=4.6)
    arrow(ax, (lx + 11.2, cy1), (lx + 13.6, cy1))
    for s, dx in (("1", 16.4), ("2", 21.8), ("k", 30.6)):
        numchip(ax, lx + dx, cy1, s, P1)
    txt(ax, lx + 26.2, cy1 - 0.3, "…", size=6.0)
    arrow(ax, (lx + 30.6, cy1 - 2.9), (lx + 7.4, cy1 - 2.5), lw=0.5, rad=-0.26, ms=4)
    txt(ax, lx + 34.0, cy1 - 5.2, "each chosen after the last result", size=5.0, color=ps.INK2, ha="left")
    arrow(ax, (lx + 33.4, cy1), (px - 0.5, cy1))
    xm1 = (lx + 33.4 + px) / 2
    txt(ax, xm1 + 0.4, cy1 + 1.6, "evidence multiplied", size=5.0, color=ps.INK2)
    ph1 = 10.0
    box(ax, px, cy1 - ph1 / 2, pw, ph1, fc=ps.WHITE, ec=P1, lw=0.6, r=0.9, z=4)
    scatter_fit(ax, px + 2.2, cy1 - ph1 / 2 + 2.8, 9.0, 6.0, P1)
    txt(ax, px + 6.7, cy1 - ph1 / 2 + 1.25, "entorhinal", size=5.0, color=ps.INK2)
    txt(ax, px + 13.2, cy1 + 2.3, "one region alone", size=5.3, bold=True, ha="left")
    txt(ax, px + 13.2, cy1 - 0.9, "p = 0.002", size=5.0, ha="left")
    # --- lane 2: one-shot agent
    box(ax, lx, y2, lw_, h2, fc=ps.tint(O1, 0.90), ec=O1, lw=0.6, r=1.6)
    cy2 = y2 + h2 / 2
    xe2 = tab(ax, lx + 1.3, cy2, "The agent, one test", O1)
    xe2 = tag(ax, xe2 + 1.4, cy2, "One-shot agent", O1, filled=False)
    cx2 = xe2 + 2.4 + 4.1
    chip(ax, cx2, cy2, color=O1, w=8.2, h=4.2)
    arrow(ax, (cx2 + 4.4, cy2), (cx2 + 6.8, cy2))
    numchip(ax, cx2 + 9.6, cy2, "1", O1, h=4.4)
    arrow(ax, (cx2 + 12.4, cy2), (px - 0.5, cy2))
    box(ax, px, cy2 - 2.3, pw, 4.6, fc=ps.WHITE, ec=O1, lw=0.6, r=0.9, z=4)
    txt(ax, px + pw / 2, cy2 - 0.05, "one reported test of its own choice", size=5.0)   # 12-09: matches Fig. 3a (>= 1 executed)
    # --- lane 3: typed falsification
    lane(ax, lx, y3, lw_, h3, ps.TYPED, "The model reads, fixed code tests", tagtext="Typed falsification (this work)",
         sub="interpretation and test kept apart", strong=True, fill=0.76, lw=1.7, tagfilled=True)   # 12-15: method emphasised
    cy3 = y3 + 8.6
    chip(ax, lx + 6.8, cy3, color=ps.TYPED, w=8.6, h=5.0)
    txt(ax, lx + 6.8, cy3 - 4.3, "sees no data", size=5.0, color=ps.INK2)
    arrow(ax, (lx + 11.2, cy3), (lx + 14.0, cy3), color=ps.TYPED, lw=0.8)
    rx, rw, rhh = lx + 14.4, 30.2, 14.8
    kv_card(ax, rx, cy3 - rhh / 2, rw, rhh, "Typed record", [("type", "comparison"), ("stronger", "entorhinal tau"),
                                                            ("than", "hippocampal tau"), ("outcome", "memory decline: worse")],
            ps.TYPED, vx=10.2, pitch=2.75, size=5.2)
    arrow(ax, (rx + rw + 0.4, cy3), (rx + rw + 2.8, cy3), color=ps.TYPED, lw=0.8)
    fx, fw, fh = rx + rw + 3.2, 13.9, 12.0
    box(ax, fx, cy3 - fh / 2, fw, fh, fc=ps.INK, ec=ps.INK, lw=0.7, r=0.9, z=4)
    txt(ax, fx + fw / 2, cy3 + 2.7, "Fixed code", size=5.3, bold=True, color=ps.WHITE)
    txt(ax, fx + fw / 2, cy3 - 1.2, "model, sign,\none test", size=5.0, linespacing=1.15, color=ps.WHITE)
    arrow(ax, (fx + fw + 0.4, cy3), (px - 0.5, cy3), color=ps.TYPED, lw=0.8)
    ph3 = 13.8
    box(ax, px, cy3 - ph3 / 2, pw, ph3, fc=ps.WHITE, ec=ps.TYPED, lw=0.9, r=0.9, z=4)
    two_bars(ax, px + 2.4, cy3 - ph3 / 2 + 3.4, 9.4, 7.2, ps.TYPED)
    txt(ax, px + 13.2, cy3 + 3.3, "the two regions", size=5.3, bold=True, ha="left")
    txt(ax, px + 13.2, cy3 + 0.9, "compared", size=5.3, bold=True, ha="left")
    txt(ax, px + 13.2, cy3 - 2.3, "p = 0.41", size=5.0, ha="left")
    # --- bus from the example test bed to the three lanes
    xm = (c1 + lx) / 2
    ax.plot([c1 + 0.5, xm], [ymid[1]] * 2, color=ps.INK, lw=0.6, zorder=3)
    ax.plot([xm, xm], [cy3, cy1], color=ps.INK, lw=0.6, zorder=3)
    for yy in (cy1, cy2, cy3):
        arrow(ax, (xm, yy), (lx - 0.4, yy), ms=4.5)
    # ---------------------------------------------------------------- column 3: the verdicts
    sx = lx + lw_ + 4.5
    colhead(ax, sx, H, "Verdict")
    txt(ax, sx, top - 1.7, "the claim is false here", size=5.0, color=ps.INK2, ha="left")
    pwv = 19.5
    for cy, text, col, filled, cap, mark in ((cy1, "Supported", P1, True, "false support", "x"),
                                             (cy2, "Its own verdict", O1, True, "the agent picks the test\nand the verdict", None),
                                             (cy3, "Not supported", ps.TYPED, True, "the verdict of\nthe correct test", "v")):
        arrow(ax, (lx + lw_ + 0.4, cy), (sx - 0.4, cy), ms=4.5)
        verdict(ax, sx, cy, pwv, text, col, filled)
        if mark == "x":
            cross(ax, sx + pwv + 3.4, cy, s=1.2)
        elif mark == "v":
            tick(ax, sx + pwv + 3.4, cy, s=1.2)
        txt(ax, sx if cy == cy2 else sx + pwv / 2, cy - 4.1 - (1.1 if "\n" in cap else 0.0), cap, size=5.0, color=ps.INK2, linespacing=1.1,
            ha="left" if cy == cy2 else "center")
