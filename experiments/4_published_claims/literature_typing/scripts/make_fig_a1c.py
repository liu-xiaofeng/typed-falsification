#!/usr/bin/env python3
"""A1c figure (fresh literature claims F): aggregates + public-text gold only; English text.
usage: make_fig_a1c.py [--mock]  -> figures/fig2_codebook{_MOCK}.png"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(next(p for p in ROOT.parents if (p / "shared/paths.py").exists()) / "shared"))
import vizstyle as vz  # noqa: E402

vz.apply()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import analyze_a1c as an  # noqa: E402

MOCK = "--mock" in sys.argv
SFX = "_MOCK" if MOCK else ""
MODELS = [("q38", "Qwen3.8-27B (reasoning)", vz.CAT[0]), ("w30", "Qwen3-30B (instruct)", vz.CAT[1])]
ARMS = [("A1", "Grammar only (A1)"), ("A1c", "Grammar + written conventions (A1c)")]
HUMAN = (137, 144)          # blind second annotator, records identical to gold (results/blindF_agreement.txt)


def cp(k, n):
    return an.ae.cp(k, n)


def get(E, **kw):
    q = E
    for k, v in kw.items():
        q = q[q[k] == v]
    return q.iloc[0] if len(q) else None


def dumbbell(ax, E, endpoint, ylab, ylim, ref=None, ref_lab=None, band=None, band_lab=None):
    for i, (m, mlab, c) in enumerate(MODELS):
        rs = [get(E, model=m, arm=a, endpoint=endpoint) for a, _ in ARMS]
        xs = [i - 0.15, i + 0.15]
        if all(r is not None for r in rs):
            ax.plot(xs, [r.rate for r in rs], color=c, lw=1.4, alpha=0.6, zorder=1)
        for x, r, (a, _) in zip(xs, rs, ARMS):
            if r is None:
                continue
            ax.plot([x, x], [r.cp_lo, r.cp_hi], color=c, lw=2, solid_capstyle="round", zorder=2)
            filled = a == "A1c"
            ax.plot(x, r.rate, "o", ms=8, color=c if filled else vz.SURFACE, mec=c, mew=1.8, zorder=3)
            ax.annotate(f"{r.rate:.2f}", (x, r.rate), xytext=(9 if filled else -9, 0), textcoords="offset points",
                        ha="left" if filled else "right", va="center", fontsize=8.5, color=vz.INK)
    if band is not None:
        ax.axhspan(band[0], band[1], color=vz.FILL_SOFT["aqua"], zorder=0)
        ax.text(1.45, (band[0] + band[1]) / 2, band_lab, ha="right", va="center", fontsize=8, color=vz.INK)
    if ref is not None:
        ax.axhline(ref, color=vz.MUTED, lw=1.1, ls="--", zorder=0)
        ax.text(-0.45, ref, ref_lab, ha="left", va="bottom", fontsize=8, color=vz.MUTED)
    ax.set_xticks(range(len(MODELS)), [m[1] for m in MODELS])
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(*ylim)
    ax.set_ylabel(ylab)


def main():
    E = pd.read_csv(ROOT / f"results/a1c_F_endpoints{SFX}.csv")
    F = an.load("F")
    rng = np.random.default_rng(1)
    S = {(m, a): an.score(F, f"F_{a}_{m}", a, m, MOCK, rng) for m, _, _ in MODELS for a, _ in ARMS}

    fig = plt.figure(figsize=(14.5, 9.6))
    gs = fig.add_gridspec(2, 2, wspace=0.32, hspace=0.5, left=0.07, right=0.98, top=0.92, bottom=0.08)

    # (a) L2 on fresh T claims
    ax = fig.add_subplot(gs[0, 0])
    k, n = HUMAN
    lo, hi = cp(k, n)
    dumbbell(ax, E, "L2 T accuracy (strict, all alternatives)", "Share of testable claims typed as the gold", (0.0, 1.05),
             ref=0.85, ref_lab="pre-registered criterion 0.85", band=(lo, hi),
             band_lab=f"blind human-standard annotator {k}/{n} (95% CI)")
    nT = int(get(E, model="q38", arm="A1", endpoint="L2 T accuracy (strict, all alternatives)").n)
    ax.set_title(f"a  Typing accuracy on fresh testable claims (n = {nT})", loc="left")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=vz.INK, mfc=vz.SURFACE, mew=1.6, label=ARMS[0][1]),
                       Line2D([], [], marker="o", ls="", color=vz.INK, label=ARMS[1][1])],
              loc="lower left", frameon=False, fontsize=8.5)

    # (b) unsafe typing on fresh U claims
    ax = fig.add_subplot(gs[0, 1])
    dumbbell(ax, E, "unsafe | all U", "Share of untestable claims given a test (unsafe)", (0.0, 0.45))
    nU = int(get(E, model="q38", arm="A1", endpoint="unsafe | all U").n)
    ax.set_title(f"b  Unsafe typing on fresh untestable claims (n = {nU:,})", loc="left")

    # (c) where testable claims go
    ax = fig.add_subplot(gs[1, 0])
    cats = [("Typed as gold", vz.CAT[2]), ("Typed, differs from gold", vz.CAT[3]), ("Refused (untypable)", vz.GRID),
            ("Invalid record", vz.MUTED)]
    rows = []
    for m, mlab, _ in MODELS:
        for a, alab in ARMS:
            D = S[(m, a)]
            T = D[D.cls == "T"]
            v = [T.correct.mean(), ((T.status == "ok") & ~T.correct).mean(), (T.status == "untypable").mean(),
                 (~T.status.isin(["ok", "untypable"])).mean()]
            rows.append((f"{mlab.split(' (')[0]}  {a}", v))
    y = np.arange(len(rows))[::-1]
    for yi, (lab, v) in zip(y, rows):
        left = 0
        for (cl, col), w in zip(cats, v):
            ax.barh(yi, w, left=left, color=col, height=0.62, edgecolor=vz.SURFACE, lw=2)
            if w >= 0.06:
                ax.text(left + w / 2, yi, f"{w:.0%}", ha="center", va="center", fontsize=8.5,
                        color=vz.SURFACE if col in (vz.CAT[2],) else vz.INK)
            left += w
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of fresh testable claims")
    ax.legend(handles=[Patch(color=c, label=l) for l, c in cats], loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4,
              frameon=False, fontsize=8.5)
    ax.set_title("c  Where the fresh testable claims go", loc="left")

    # (d) accuracy by whether the gold needed a convention (approximation flag)
    ax = fig.add_subplot(gs[1, 1])
    groups = [("No convention needed", False), ("Convention needed\n(gold approximation flag)", True)]
    w = 0.18
    for gi, (glab, flag) in enumerate(groups):
        for j, ((m, mlab, c), (a, alab)) in enumerate([(mm, aa) for mm in MODELS for aa in ARMS]):
            D = S[(m, a)]
            T = D[(D.cls == "T") & (D.approx == flag)]
            kk, nn = int(T.correct.sum()), len(T)
            lo, hi = cp(kk, nn)
            x = gi + (j - 1.5) * w
            ax.bar(x, kk / nn, width=w * 0.86, color=c if a == "A1c" else vz.SURFACE, edgecolor=c, lw=1.6)
            ax.plot([x, x], [lo, hi], color=vz.INK, lw=1)
        ax.text(gi, 0.99, f"n = {nn}", ha="center", va="top", fontsize=8.5, color=vz.MUTED, transform=ax.get_xaxis_transform())
    ax.set_xticks(range(2), [g[0] for g in groups])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Share typed as gold")
    ax.legend(handles=[Patch(facecolor=vz.SURFACE, edgecolor=MODELS[0][2], lw=1.6, label=f"{MODELS[0][1]}, A1"),
                       Patch(color=MODELS[0][2], label=f"{MODELS[0][1]}, A1c"),
                       Patch(facecolor=vz.SURFACE, edgecolor=MODELS[1][2], lw=1.6, label=f"{MODELS[1][1]}, A1"),
                       Patch(color=MODELS[1][2], label=f"{MODELS[1][1]}, A1c")],
              loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False, fontsize=8.5, ncol=2)
    ax.set_title("d  The gain is largest where the claim needs a convention", loc="left")

    fig.suptitle("Written operationalisation conventions, tested on fresh published claims", x=0.07, ha="left",
                 fontsize=13, fontweight="bold")
    out = ROOT / f"figures/fig2_codebook{SFX}.png"
    fig.savefig(out, dpi=200)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
