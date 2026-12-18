#!/usr/bin/env python3
"""Supplementary Fig. 4 | How changes to a claim affect the corresponding record.

Copy of experiments/1_sequential_agent/decisive_subtest/occlusion/scripts/oc_figure.py (left untouched; analysis outputs read-only from experiments/1_sequential_agent/decisive_subtest/occlusion/results and
units), recoloured to the colour rules v9.1: 'No test' = deep amber (blocked), 'Claim type' = navy, Exposure moved off amber
to green; field cells stay cobalt; no grey or black data cells or bars; rotated column headers spaced so they do not overlap.
a  set A: slot occluded x record field changed (share of claims; own cells outlined)
b  set L: word maps of the rule-selected example claims (each word: which fields changed when it was deleted)
c  set B: share of single-word deletions that changed each field (published claims vs benchmark E1 claims)
Output: SuppFig4.pdf / .svg / .tiff / .png and source_data/SuppFig4.xlsx."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
P3 = HERE.parents[1]
ROOT = P3 / "experiments/1_sequential_agent/decisive_subtest/occlusion"                    # read-only inputs
sys.path.insert(0, str(HERE))
import paperstyle as ps  # noqa: E402

ps.apply()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402
from matplotlib.textpath import TextPath  # noqa: E402

FIELDS = ["type", "exposure", "outcome", "direction", "adjustment", "population", "modifier"]
FLAB = {"type": "Claim type", "exposure": "Exposure", "outcome": "Outcome", "direction": "Direction",
        "adjustment": "Adjustment", "population": "Population", "modifier": "Modifier", "notest": "No test"}
# v11 (R8): seven distinct field hues without yellow or brown; 'no test' = slate (blocked, R3); models keep marker shapes
# v12: each field in its own hue family (navy, green, sky, pink, mint, violet accent), no test = neutral grey; the own-field cells
# of the heatmap and the summary bars take the field's hue, off-target cells stay light grey
FCOL = {"type": ps.NAVY, "exposure": "#8491B4", "outcome": "#4DBBD5", "direction": ps.PINK_L, "adjustment": "#F2A63B",   # 12-02: no green next to pink
        "population": ps.VIOLET_T, "modifier": ps.VIOLET_T, "notest": "#9AA0A8"}
SD = ps.Source("SuppFig4")
OPLAB = {"DIR-flip": "Direction word flipped", "EXP": "Exposure removed", "OUT-ALL": "Outcome removed",
         "ADJ": "Adjustment phrase deleted", "CMP": "Comparator deleted", "MOD": "Modifier deleted",
         "DIR-del": "Direction word deleted", "OUT-HEAD": "Outcome concept removed", "OUT-OP": "Outcome definition deleted"}
OWN = {"DIR-flip": ["direction"], "DIR-del": ["direction"], "EXP": ["exposure"], "OUT-ALL": ["outcome"],
       "OUT-HEAD": ["outcome"], "OUT-OP": ["outcome"], "ADJ": ["adjustment", "type"], "CMP": ["exposure", "type"],
       "MOD": ["modifier", "type"]}
FP = FontProperties(family="Nimbus Sans", size=6.0)


def tw(s, size=6.0):
    """text width in mm"""
    return TextPath((0, 0), s, prop=FontProperties(family="Nimbus Sans", size=size)).get_extents().width * 0.3528


def panel_a(F, M, x0, y0, cw=8.0, ch=4.4):
    ops = [o for o in OPLAB if o in set(M.op)]
    cols = FIELDS + ["notest"]
    lw_ = 33.0
    xs = lw_ + cw * len(cols) + 2.2          # summary column
    a = F.canvas(x0, y0, xs + 11.0, ch * (len(ops) + 1) + 9)
    H = ch * (len(ops) + 1) + 9
    cmap, cmapg = ps.ramp(ps.TYPED), ps.ramp(ps.SL_MID)      # v11 (R3): no test = slate-lilac ramp
    for j, c in enumerate(cols):
        a.text(lw_ + cw * (j + 0.5) - 1.0, H - 1.0, FLAB[c], rotation=52, ha="left", va="bottom", fontsize=5.6,   # v9.1: 52 deg, no overlap
               rotation_mode="anchor")
    a.text(xs + 4.6, H - 1.0, "Own element or no test", rotation=40, ha="left", va="bottom", fontsize=5.6,
           rotation_mode="anchor", fontweight="bold", color=ps.INK)
    gap = 0.0
    for i, o in enumerate(ops):
        r = M[M.op == o].iloc[0]
        if o in ("DIR-del",):
            gap = 1.6
            a.plot([0.5, lw_ + cw * len(cols)], [H - 9 - ch * i - 0.8, H - 9 - ch * i - 0.8], color=ps.G3, lw=0.4, ls=(0, (2, 1.5)))
        yy = H - 9 - ch * (i + 1) - gap
        a.text(lw_ - 1.2, yy + ch / 2, f"{OPLAB[o]} (n = {int(r.n)})", ha="right", va="center", fontsize=5.8,
               color=ps.INK if r.primary else ps.INK2)
        for j, c in enumerate(cols):
            v = float(r[c])
            own = c in OWN[o]
            col = (ps.ramp(FCOL[c]) if own else ps.ramp("#B5BAC1"))(min(1.0, v / 0.8))   # v12: own cell = field hue
            a.add_patch(Rectangle((lw_ + cw * j + 0.25, yy + 0.25), cw - 0.5, ch - 0.5, fc=col, ec="none"))
            if c in OWN[o]:
                a.add_patch(Rectangle((lw_ + cw * j + 0.25, yy + 0.25), cw - 0.5, ch - 0.5, fc="none", ec=ps.INK, lw=0.9))
            txt = f"{v:.2f}".lstrip("0") if v > 0 else "0"
            a.text(lw_ + cw * (j + 0.5), yy + ch / 2, txt if v < 1 else "1", ha="center", va="center", fontsize=5.4,
                   color=ps.WHITE if ps.lum(col) < 0.55 else ps.INK, fontweight="bold" if c in OWN[o] else "normal")
        v = float(r.own_rate)
        t_ = ps.tones(FCOL[OWN[o][0]])                         # v12: the row's own field
        a.add_patch(Rectangle((xs, yy + 0.7), 9.2, ch - 1.4, fc=t_["pale"], ec="none"))
        a.add_patch(Rectangle((xs, yy + 0.7), 9.2 * v, ch - 1.4, fc=t_["body"] if r.primary else ps.tint(t_["body"], 0.5), ec="none"))
        a.text(xs + 9.6, yy + ch / 2, f"{v:.2f}", ha="left", va="center", fontsize=5.4, fontweight="bold",
               color=t_["deep"] if r.primary else ps.INK2)
    return a


def panel_b(F, C, B, ex, x0, y0, w):
    """word maps; returns height used (mm)"""
    W1 = B[B.op == "word1"]
    a = F.canvas(x0, y0, w, 60)
    yc = 60 - 2.0
    for cid in ex:
        c = C[cid]
        toks = c["claim"].split(" ")
        g = W1[W1.cid == cid]
        eff = {}
        for r in g.itertuples():
            i = json.loads(r.tok_idx)[0]
            eff[i] = [k for k in FIELDS if getattr(r, k)] + (["notest"] if r.notest else [])
        gt = (c.get("gold") or [{}])[0].get("type", "").replace("_", " ")
        a.text(0, yc, gt[:1].upper() + gt[1:], fontsize=5.6, color=ps.INK2, va="top", fontweight="bold")
        yc -= 3.4
        x = 0.0
        for i, t in enumerate(toks):
            wd = tw(t, 6.0) + 1.4
            if x + wd > w:
                x, yc = 0.0, yc - 6.2
            fs = eff.get(i, [])
            fc = ps.tint(ps.TYPED, 0.86) if fs else ps.WHITE
            a.add_patch(FancyBboxPatch((x, yc - 3.4), wd, 3.4, boxstyle="round,pad=0,rounding_size=0.6", fc=fc,
                                       ec=ps.tint(ps.TYPED, 0.55) if fs else ps.G4, lw=0.4))
            a.text(x + wd / 2, yc - 1.7, t, ha="center", va="center", fontsize=6.0, color=ps.INK)
            for k, f in enumerate(fs[:3]):
                seg = wd / max(1, min(3, len(fs)))
                a.add_patch(Rectangle((x + k * seg, yc - 4.5), seg - 0.2, 0.8, fc=FCOL[f], ec="none"))
            x += wd + 0.8
        yc -= 7.6
    return 60 - yc


def panel_c(F, B, x0, y0, w, h):
    ax = F.ax(x0, y0, w, h)
    rows = FIELDS + ["notest"]
    rows_c = []
    for s, (m, filled, dy) in {"B-L": ("o", True, -0.16), "B-E1": ("o", False, 0.16)}.items():
        g = B[(B.op == "word1") & (B.set == s)]
        n = len(g)
        for i, k in enumerate(rows):
            kk = int(g[k].sum())
            lo, hi = ps.cp(kk, n)
            ps.pt(ax, kk / n, i + dy, lo, hi, c=FCOL[k] if k != "notest" else ps.G1, m=m, filled=filled, horiz=True)   # v12: field hue
            rows_c.append(dict(set="published claims (random and enriched samples)" if s == "B-L" else "test-bed claims, free wording (E1)",
                               field=FLAB[k], deletions=n, changed=kk, share=kk / n, lo=lo, hi=hi))
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([FLAB[k] for k in rows])
    for t, k in zip(ax.get_yticklabels(), rows):
        t.set_color(ps.tones(FCOL[k])["deep"] if k != "notest" else ps.G1)
    ax.invert_yaxis()
    hi = max(ax.get_xlim()[1], 0.05)
    ax.set_xlim(0, hi * 1.02)
    ax.set_xticks([t for t in (0, 0.05, 0.10, 0.15, 0.20, 0.25) if t <= hi])
    ax.set_xticklabels([f"{t:.2f}".rstrip("0").rstrip(".") if t else "0" for t in ax.get_xticks()])
    ax.set_xlabel("Share of single-word deletions")
    ps.grid(ax, "x")
    SD.add("c", pd.DataFrame(rows_c))
    return ax


def main():
    tag = ""
    M = pd.read_csv(ROOT / f"results/OC_A_matrix{tag}.csv")
    B = pd.read_csv(ROOT / f"results/OC_B_units{tag}.csv")
    ex = json.load(open(ROOT / f"results/OC_examples{tag}.json"))["examples"]
    C = {c["cid"]: c for c in map(json.loads, open(ROOT / "units/oc_claims.jsonl"))}
    # 2026-12-17 (NMI round): the word-level panels (old b, word maps; old c, single words) are left out: deleting a word also
    # changes the grammar, so they cannot show which words a model relies on; panel_b / panel_c kept above for the record
    ops = [o for o in OPLAB if o in set(M.op)]
    cw, ch = 11.0, 5.2
    Ha = ch * (len(ops) + 1) + 9
    F = ps.Fig(15.0 + Ha + 12.0)
    F.label("", 0, 0, "Editing one phrase mostly changes the element that the phrase states", dx=0.0,   # 12-17: single panel, no letter
            sub="Templated test-bed claims; share of claims whose element changed (outlined: the phrase's own element)")
    panel_a(F, M, 2.0, 15.0, cw=cw, ch=ch)
    SD.add("a", M)
    key = [("box", FCOL[k], FLAB[k]) for k in ["type", "exposure", "outcome", "direction", "adjustment", "modifier", "notest"]]
    key[5] = ("box", FCOL["population"], "Population or modifier")
    F.key(2.0, 15.0 + Ha + 6.0, key)
    SD.save()
    ps.save(F, "SuppFig4")


if __name__ == "__main__":
    main()
