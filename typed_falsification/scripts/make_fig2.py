#!/usr/bin/env python3
"""Fig 2 prototype figure (aggregates only; English text).
Reads results/fig2_endpoints.csv, results/fig2_typing_summary.csv -> figures/fig2_typed.png"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(next(p for p in ROOT.parents if (p / "shared/paths.py").exists()) / "shared"))
import vizstyle as vz  # noqa: E402

vz.apply()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

MODELS = [("q38", "Qwen3.8-27B, reasoning", vz.CAT[0]), ("w30", "Qwen3-30B instruct", vz.CAT[1])]
EPS = [("P1a S power", "E3 f >= 0.50", "P1a  True claim,\nregion k (E3)\npower, f ≥ 0.50", (">=", 0.91)),
       ("P1b S power", "E3b f >= 0.50", "P1b  Same, outcome\nre-coded (E3b)\npower", (">=", 0.91)),
       ("P2a T Type-I (false: j stronger)", "E3 + E3b", "P2a  False claim,\nneighbour j stronger\nType-I", ("<=", 0.10)),
       ("P2b E2 Type-I", "false primary, pooled", "P2b  False claims,\nconfounding / rev. /\nsubgroup (E2) Type-I", ("<=", 0.12)),
       ("P3 E3 vs E3b same verdict", None, "P3  Same verdict on\nidentical data\n(E3 vs E3b)", (">=", 0.95))]
ERRS = [("direction", "Direction / sign", vz.CAT[3]), ("adjust", "Adjustment set", vz.CAT[2]),
        ("population", "Population", vz.CAT[4]), ("outcome", "Outcome", vz.CAT[6]), ("invalid", "Invalid record", vz.MUTED)]


def row(E, m, arm, ep, st, scale="p<0.10"):
    q = E[(E.model == m) & (E.arm == arm) & (E.scale == scale) & (E.endpoint == ep)]
    return q[q.stratum == st].iloc[0] if st else q


def main():
    E = pd.read_csv(ROOT / "results/fig2_endpoints.csv")
    T = pd.read_csv(ROOT / "results/fig2_typing_summary.csv")
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5), gridspec_kw=dict(width_ratios=[1.75, 0.8, 1.05]))
    fig.subplots_adjust(wspace=0.32, bottom=0.25, top=0.87, left=0.05, right=0.99)

    # (a) POPPER -> typed A1, both models, five primary endpoints
    ax = axes[0]
    for i, (ep, st, _, (op, thr)) in enumerate(EPS):
        for j, (m, lab, c) in enumerate(MODELS):
            x0, x1 = i - 0.32 + 0.34 * j, i - 0.32 + 0.34 * j + 0.2
            if ep.startswith("P3"):
                q = row(E, m, "A1", ep, None).set_index("stratum")
                pp, ty = q.loc["POPPER"], q.loc["typed"]
                pv, plo, phi, tv, tlo, thi, orc = pp.rate, pp.ci_lo, pp.ci_hi, ty.rate, ty.ci_lo, ty.ci_hi, 1.0
            else:
                r = row(E, m, "A1", ep, st)
                k = round(r.popper * r.n)
                from scipy import stats
                plo = stats.beta.ppf(0.025, k, r.n - k + 1) if k > 0 else 0.0
                phi = stats.beta.ppf(0.975, k + 1, r.n - k) if k < r.n else 1.0
                pv, tv, tlo, thi, orc = r.popper, r.rate, r.ci_lo, r.ci_hi, r.oracle
            ax.plot([x0, x0], [plo, phi], color=c, lw=1.5, alpha=0.5)
            ax.plot([x1, x1], [tlo, thi], color=c, lw=2)
            ax.plot([x0, x1], [pv, tv], color=c, lw=1, alpha=0.7)
            ax.plot(x0, pv, "o", ms=7.5, mfc=vz.SURFACE, mec=c, mew=2)
            ax.plot(x1, tv, "o", ms=7.5, color=c, mec=vz.SURFACE, mew=1.5)
        ax.plot(i, orc, "_", ms=30, mew=3, color=vz.MUTED, alpha=0.6, clip_on=False, zorder=1)
        ax.plot([i - 0.42, i + 0.42], [thr, thr], color=vz.INK2, lw=1, ls=(0, (2, 2)), zorder=1)
        ax.text(i - 0.42, thr - 0.012, ("≥ " if op == ">=" else "≤ ") + f"{thr:.2f}", fontsize=6.3, color=vz.INK2, va="top")
    ax.set_xticks(range(len(EPS)))
    ax.set_xticklabels([e[2] for e in EPS], fontsize=7.4)
    ax.set_xlim(-0.55, len(EPS) - 0.35)
    ax.set_ylim(-0.02, 1.2)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("Share of claims validated / agreeing (95% CI)")
    ax.set_title("a  Typed claims, compiled test: all five pre-registered criteria met", loc="left", fontsize=9.5)
    hs = [Line2D([], [], marker="o", ls="", color=c, mec=vz.SURFACE, ms=7, label=lab) for _, lab, c in MODELS]
    hs += [Line2D([], [], marker="o", ls="", mfc=vz.SURFACE, mec=vz.INK2, mew=2, ms=7, label="POPPER (agent writes the tests)"),
           Line2D([], [], marker="o", ls="", color=vz.INK2, ms=7, label="Typed A1 (agent types the claim)"),
           Line2D([], [], marker="_", ls="", color=vz.MUTED, alpha=0.6, ms=14, mew=3, label="Correct test, same data"),
           Line2D([], [], ls=(0, (2, 2)), color=vz.INK2, lw=1, label="Pre-registered criterion")]
    ax.legend(handles=hs, fontsize=6.6, loc="upper center", bbox_to_anchor=(0.5, 1.01), frameon=False, numpoints=1, ncol=3)
    ax.grid(axis="y", color=vz.GRID, lw=0.6)
    ax.set_axisbelow(True)

    # (b) typing errors by type, model x arm
    ax = axes[1]
    xt, labs = [], []
    for j, (m, lab, c) in enumerate(MODELS):
        for a, arm in enumerate(("A1", "A2")):
            x = j * 2.4 + a
            xt.append(x)
            labs.append({"A1": "A1\nworse/\nbetter", "A2": "A2\nraw\nsign"}[arm])
            t = T[(T.model == m) & (T.arm == arm) & (T.bench == "all")].iloc[0]
            cnt = {e: int(t[f"err_{e}"]) for e, _, _ in ERRS if e != "invalid"}
            cnt["invalid"] = int(t.units - t.units_correct - sum(cnt.values()))
            bottom = 0.0
            for e, elab, cc in ERRS:
                v = cnt[e] / t.units
                if v > 0:
                    ax.bar(x, v, bottom=bottom, width=0.72, color=cc, edgecolor=vz.SURFACE, lw=1.5)
                bottom += v
            ax.text(x, bottom + 0.006, f"{1 - t.unit_acc:.1%}", ha="center", va="bottom", fontsize=7, color=vz.INK)
    ax.set_xticks(xt)
    ax.set_xticklabels(labs, fontsize=7.2)
    for j, (m, lab, c) in enumerate(MODELS):
        ax.text(j * 2.4 + 0.5, -0.27, lab.replace(", ", "\n"), ha="center", fontsize=7.4, color=vz.INK2,
                transform=ax.get_xaxis_transform())
    ax.set_ylabel("Share of 1,022 units typed wrongly")
    ax.set_ylim(0, 0.31)
    ax.set_title("b  Typing errors", loc="left", fontsize=9.5)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=cc) for _, _, cc in ERRS], labels=[l for _, l, _ in ERRS],
              fontsize=6.6, loc="upper left", frameon=False)
    ax.grid(axis="y", color=vz.GRID, lw=0.6)
    ax.set_axisbelow(True)

    # (c) weak model: POPPER vs A1 vs A2 on the direction-sensitive endpoints
    ax = axes[2]
    EPC = [("P1a S power", "E3 f >= 0.50", "S power\nE3"), ("T power (true: k stronger)", "E3b", "T power\nE3b"),
           ("P2a T Type-I (false: j stronger)", "E3 + E3b", "T Type-I\nE3 + E3b"), ("P3 E3 vs E3b same verdict", "typed", "Same verdict\nE3 vs E3b")]
    m, lab, c = MODELS[1]
    for i, (ep, st, _) in enumerate(EPC):
        for k, (arm, mk, mf) in enumerate((("POPPER", "o", vz.SURFACE), ("A1", "o", c), ("A2", "s", c))):
            x = i - 0.24 + 0.24 * k
            if arm == "POPPER":
                if ep.startswith("P3"):
                    r = row(E, m, "A1", ep, "POPPER"); v, lo, hi = r.rate, r.ci_lo, r.ci_hi
                else:
                    r = row(E, m, "A1", ep, st)
                    from scipy import stats
                    kk = round(r.popper * r.n)
                    v = r.popper
                    lo = stats.beta.ppf(0.025, kk, r.n - kk + 1) if kk > 0 else 0.0
                    hi = stats.beta.ppf(0.975, kk + 1, r.n - kk) if kk < r.n else 1.0
            else:
                r = row(E, m, arm, ep, st); v, lo, hi = r.rate, r.ci_lo, r.ci_hi
            ax.plot([x, x], [lo, hi], color=c, lw=1.5 if arm == "POPPER" else 2, alpha=0.5 if arm == "POPPER" else 1)
            ax.plot(x, v, mk, ms=7, mfc=mf, mec=c if arm == "POPPER" else vz.SURFACE, mew=2 if arm == "POPPER" else 1.2,
                    color=c)
        orc = 1.0 if ep.startswith("P3") else row(E, m, "A1", ep, st).oracle
        ax.plot(i, orc, "_", ms=28, mew=3, color=vz.MUTED, alpha=0.6, zorder=1)
    ax.set_xticks(range(len(EPC)))
    ax.set_xticklabels([e[2] for e in EPC], fontsize=7.4)
    ax.set_xlim(-0.5, len(EPC) - 0.5)
    ax.set_ylim(-0.02, 1.05)
    ax.set_ylabel("Share (95% CI)")
    ax.set_title("c  Qwen3-30B: raw-sign typing (A2) brings the error back", loc="left", fontsize=9.5)
    hs = [Line2D([], [], marker="o", ls="", mfc=vz.SURFACE, mec=c, mew=2, ms=7, label="POPPER"),
          Line2D([], [], marker="o", ls="", color=c, mec=vz.SURFACE, ms=7, label="Typed A1 (worse / better)"),
          Line2D([], [], marker="s", ls="", color=c, mec=vz.SURFACE, ms=7, label="Typed A2 (raw coefficient sign)"),
          Line2D([], [], marker="_", ls="", color=vz.MUTED, alpha=0.6, ms=14, mew=3, label="Correct test")]
    ax.legend(handles=hs, fontsize=6.6, loc="center", bbox_to_anchor=(0.5, 0.42), frameon=False, numpoints=1)
    ax.grid(axis="y", color=vz.GRID, lw=0.6)
    ax.set_axisbelow(True)

    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures/fig2_typed.png", dpi=200)
    print("figure -> figures/fig2_typed.png")


if __name__ == "__main__":
    main()
