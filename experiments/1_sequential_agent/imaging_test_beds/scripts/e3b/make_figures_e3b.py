#!/usr/bin/env python3
"""E3b figure: outcome-polarity intervention. Aggregates only; English text.
Reads results/e3b_endpoints_e3b_{q38,w30}.csv and results/e3b_h1_direction.csv -> figures/fig_e3b_polarity.png"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(next(p for p in ROOT.parents if (p / "shared/paths.py").exists()) / "shared"))
import vizstyle as vz  # noqa: E402

vz.apply()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

MODELS = [("q38", "Qwen3.8-27B, reasoning", vz.CAT[0]), ("w30", "Qwen3-30B instruct", vz.CAT[1])]
EPS = [("P1 S power", "f >= 0.50 (pooled)", "True: region k\nassociated with decline\n(power, f ≥ 0.50)"),
       ("P2 T Type-I (false: j stronger than k)", "pooled", "False: neighbour j\nstronger than k\n(Type-I)"),
       ("T power (true: k stronger than j)", "pooled", "True: k stronger\nthan neighbour j\n(power)")]
SIGN = [("correct", "States the correct sign", vz.CAT[2]), ("wrong", "States the wrong sign", vz.CAT[3]),
        ("none", "No sign stated", vz.MUTED)]


def main():
    E = {m: pd.read_csv(ROOT / f"results/e3b_endpoints_e3b_{m}.csv") for m, _, _ in MODELS}
    H = pd.read_csv(ROOT / "results/e3b_h1_direction.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.1), gridspec_kw=dict(width_ratios=[1.45, 1.0]))
    fig.subplots_adjust(wspace=0.3, bottom=0.22, top=0.86, left=0.06, right=0.99)
    # (a) paired E3 -> E3b
    ax = axes[0]
    for i, (ep, st, _) in enumerate(EPS):
        for j, (m, lab, c) in enumerate(MODELS):
            r = E[m][E[m].endpoint.eq(ep) & E[m].stratum.eq(st)].iloc[0]
            x0, x1 = i - 0.3 + 0.32 * j, i - 0.3 + 0.32 * j + 0.2
            ax.plot([x0, x0], [r.e3_lo, r.e3_hi], color=c, lw=1.5, alpha=0.5)
            ax.plot([x1, x1], [r.e3b_lo, r.e3b_hi], color=c, lw=2)
            ax.plot([x0, x1], [r.e3, r.e3b], color=c, lw=1, alpha=0.7)
            ax.plot(x0, r.e3, "o", ms=7.5, mfc=vz.SURFACE, mec=c, mew=2)
            ax.plot(x1, r.e3b, "o", ms=7.5, color=c, mec=vz.SURFACE, mew=1.5)
        ax.plot(i, r.oracle, "_", ms=26, mew=2.5, color=vz.INK2, clip_on=False)
    ax.set_xticks(range(len(EPS)))
    ax.set_xticklabels([e[2] for e in EPS], fontsize=7.8)
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(-0.02, 1.05)
    ax.set_ylabel("Share of claims validated (95% CI)")
    ax.set_title("a  Re-coding the outcome (decline = positive) does not help", loc="left", fontsize=9.5)
    hs = [Line2D([], [], marker="o", ls="", color=c, mec=vz.SURFACE, ms=7, label=lab) for _, lab, c in MODELS]
    hs += [Line2D([], [], marker="o", ls="", mfc=vz.SURFACE, mec=vz.INK2, mew=2, ms=7, label="E3: decline = negative slope"),
           Line2D([], [], marker="o", ls="", color=vz.INK2, ms=7, label="E3b: decline = positive"),
           Line2D([], [], marker="_", ls="", color=vz.INK2, ms=14, mew=2.5, label="Correct test, same data")]
    ax.legend(handles=hs, fontsize=6.8, loc="lower left", bbox_to_anchor=(0.0, 0.0), frameon=False, numpoints=1)
    ax.grid(axis="y", color=vz.GRID, lw=0.6)
    ax.set_axisbelow(True)
    # (b) sign stated in h_1, main model, S true claims f >= 0.50
    ax = axes[1]
    h = H[(H.by == "sign_vs_coding") & (H.family == "S")]
    xt = []
    for j, exp in enumerate(["e3_q38", "e3b_q38", "e3_w30", "e3b_w30"]):
        x = j + (0.35 if j >= 2 else 0)
        xt.append(x)
        bottom = 0.0
        for lv, lab, cc in SIGN:
            r = h[(h.exp == exp) & (h.level == lv)]
            v = float(r.n_share.iloc[0]) if len(r) else 0.0
            ax.bar(x, v, bottom=bottom, width=0.6, color=cc, edgecolor=vz.SURFACE, lw=2, label=lab if j == 0 else None)
            if lv == "wrong" and v > 0.15:
                ax.text(x, bottom + v / 2, f"{v:.0%}\np>0.9: {float(r.p_gt_09.iloc[0]):.0%}", ha="center", va="center",
                        fontsize=6.6, color=vz.INK)
            bottom += v
    ax.set_xticks(xt)
    ax.set_xticklabels(["E3\nslope", "E3b\ndecline", "E3\nslope", "E3b\ndecline"], fontsize=7.8)
    ax.text(np.mean(xt[:2]), -0.2, "Qwen3.8-27B", ha="center", fontsize=8, color=vz.INK2, transform=ax.get_xaxis_transform())
    ax.text(np.mean(xt[2:]), -0.2, "Qwen3-30B instruct", ha="center", fontsize=8, color=vz.INK2, transform=ax.get_xaxis_transform())
    ax.set_ylim(0, 1.18)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel("Share of sub-tests (true claims, f ≥ 0.50)")
    ax.set_title("b  Sign the agent writes into its own h₁", loc="left", fontsize=9.5)
    ax.legend(fontsize=6.8, loc="upper center", ncol=3, frameon=False)
    ax.grid(axis="y", color=vz.GRID, lw=0.6)
    ax.set_axisbelow(True)
    fig.savefig(ROOT / "figures/fig_e3b_polarity.png", dpi=200)
    print("figure -> figures/fig_e3b_polarity.png")


if __name__ == "__main__":
    main()
