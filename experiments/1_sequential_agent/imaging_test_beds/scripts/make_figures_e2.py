#!/usr/bin/env python3
"""E2 figure (plasmode structured nulls). Aggregates only; English text.
Reads results/e2_mechanisms.csv, e2_gate.csv, e2_test_types.csv, summary_typeI.csv -> figures/fig_e2_structured.png"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(next(p for p in ROOT.parents if (p / "shared/paths.py").exists()) / "shared"))
import vizstyle as vz  # noqa: E402

vz.apply()
import matplotlib.pyplot as plt  # noqa: E402

M = pd.read_csv(ROOT / "results/e2_mechanisms.csv")
G = pd.read_csv(ROOT / "results/e2_gate.csv")
K = pd.read_csv(ROOT / "results/e2_test_types.csv")
TI = pd.read_csv(ROOT / "results/summary_typeI.csv")
MODELS = [("e2_q38", "Qwen3.8-27B, reasoning", vz.CAT[0], "adni_rc1_q38"), ("e2_w30", "Qwen3-30B instruct", vz.CAT[1], "adni_rc1_w30")]
FAMS = [("F1", "Conditional\nindependence"), ("F2", "Regional\nspecificity"), ("F3", "Effect\nmodification"), ("ALL primary", "All three\n(pooled)")]


def ci(s):
    a, b = s.strip("[]").split(",")
    return float(a), float(b)


def main():
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.9), gridspec_kw=dict(width_ratios=[2.2, 1.1, 1.5]))
    fig.subplots_adjust(wspace=0.38, bottom=0.24, top=0.84, left=0.06, right=0.99)
    # (a) Type-I by family
    ax = axes[0]
    x = np.arange(len(FAMS))
    ax.axhline(0.1, color=vz.INK2, lw=1, ls="--")
    ax.text(len(FAMS) - 0.45, 0.1, "α = 0.1", fontsize=7.5, color=vz.INK2, va="bottom", ha="right")
    for j, (e, lab, c, perm) in enumerate(MODELS):
        off = -0.14 + 0.28 * j
        for i, (f, _) in enumerate(FAMS):
            r = M[(M.exp == e) & (M.family == f)].iloc[0]
            lo, hi = ci(r.ci)
            ax.plot([i + off] * 2, [lo, hi], color=c, lw=2, solid_capstyle="round")
            ax.plot(i + off, r.typeI, "o", ms=8, color=c, mec=vz.SURFACE, mew=2, label=lab if i == 0 else None)
        p = TI[(TI.exp == perm) & (TI.metric == "typeI") & (TI.convention == "all_runs")].iloc[0].rate
        ax.plot([len(FAMS) - 1 + off - 0.1, len(FAMS) - 1 + off + 0.1], [p, p], color=c, lw=2.5)
    for i, (f, _) in enumerate(FAMS[:3]):
        g = G[(G.family == f) & ~G.truth & G.primary]
        ax.plot(i, (g.p_oracle < 0.1).mean(), "_", ms=18, mew=2, color=vz.MUTED, label="Correct test (oracle)" if i == 0 else None)
    ax.text(len(FAMS) - 1, 0.135, "bars = same model\non permutation nulls", fontsize=6.8, color=vz.MUTED, ha="center", va="bottom")
    ax.set_xticks(x)
    ax.set_xticklabels([f[1] for f in FAMS], fontsize=8)
    ax.set_ylim(0, 0.8)
    ax.set_ylabel("Type-I on structured nulls (95% CI)")
    ax.set_title("a  False claims POPPER validates", loc="left", fontsize=9.5)
    ax.legend(fontsize=7.5, loc="upper left", frameon=False)
    ax.grid(axis="y", color=vz.GRID, lw=0.6)
    ax.set_axisbelow(True)
    # (b) wording
    ax = axes[1]
    for j, (e, lab, c, _) in enumerate(MODELS):
        for i, w in enumerate(["explicit", "implicit"]):
            r = M[(M.exp == e) & (M.family == f"all · {w}")].iloc[0]
            lo, hi = ci(r.ci)
            xx = i + (-0.12 + 0.24 * j)
            ax.plot([xx] * 2, [lo, hi], color=c, lw=2, solid_capstyle="round")
            ax.plot(xx, r.typeI, "o", ms=8, color=c, mec=vz.SURFACE, mew=2)
    ax.axhline(0.1, color=vz.INK2, lw=1, ls="--")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Explicit wording\n(\"independently of Z\")", "Implicit wording\n(as in papers)"], fontsize=8)
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(0, 0.8)
    ax.set_title("b  Wording of the claim", loc="left", fontsize=9.5)
    ax.grid(axis="y", color=vz.GRID, lw=0.6)
    ax.set_axisbelow(True)
    # (c) right test among all vs crossing tests
    ax = axes[2]
    right = {"F2": "comparison", "F3": "interaction"}
    xt, lbl = [], []
    for i, f in enumerate(["F2", "F3"]):
        for j, (e, lab, c, _) in enumerate(MODELS):
            k = K[(K.exp == e) & (K.family == f) & (K.kind == right[f])]
            base = float(k.base_share.iloc[0]) if len(k) else 0.0
            cn = int(k.crossing_n.iloc[0]) if len(k) else 0
            tot = int(K[(K.exp == e) & (K.family == f)].crossing_total.iloc[0])
            xx = i * 1.0 + (-0.17 + 0.34 * j)
            ax.bar(xx, base, width=0.3, color=c, alpha=0.35)
            ax.plot(xx, cn / tot, "D", ms=7, color=c, mec=vz.SURFACE, mew=1.5)
            ax.text(xx, cn / tot + 0.04, f"{cn}/{tot}", fontsize=7, color=vz.INK2, ha="center")
        xt.append(i)
        lbl.append({"F2": "Specificity:\ncompares the regions", "F3": "Modification:\ninteraction term"}[f])
    from matplotlib.patches import Patch
    h1 = Patch(facecolor=vz.MUTED, alpha=0.35, label="all sub-tests")
    h2 = plt.Line2D([], [], marker="D", ls="", color=vz.MUTED, label="test that triggered a false rejection")
    ax.set_xticks(xt)
    ax.set_xticklabels(lbl, fontsize=8)
    ax.set_ylim(0, 1.25)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("Share using the test the\nclaim implies")
    ax.set_title("c  The decisive test is the wrong one", loc="left", fontsize=9.5)
    ax.legend(handles=[h1, h2], fontsize=7, loc="upper left", frameon=False, ncol=1)
    ax.grid(axis="y", color=vz.GRID, lw=0.6)
    ax.set_axisbelow(True)
    fig.savefig(ROOT / "figures/fig_e2_structured.png", dpi=200)
    print("figure -> figures/fig_e2_structured.png")


if __name__ == "__main__":
    main()
