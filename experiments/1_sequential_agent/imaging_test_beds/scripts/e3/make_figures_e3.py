#!/usr/bin/env python3
"""E3 figure (Fig 1c, real-PET spike-in). Aggregates only; English text.
Reads results/e3_endpoints_<exp>.csv, results/summary_runs.csv, results/summary_subtests.csv (agent run summaries),
results/e3_gate.csv. Writes figures/fig_e3_spikein.png and results/e3_miss_causes.csv, results/e3_paired_models.csv."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(next(p for p in ROOT.parents if (p / "shared/paths.py").exists()) / "shared"))
import vizstyle as vz  # noqa: E402

vz.apply()
import matplotlib.pyplot as plt  # noqa: E402

MODELS = [("e3_q38", "Qwen3.8-27B, reasoning", vz.CAT[0]), ("e3_w30", "Qwen3-30B instruct", vz.CAT[1])]
FS = [0.10, 0.25, 0.50, 0.75]
CAUSE = [("polarity", "Wrong direction\n(most sub-test p > 0.9)", vz.CAT[3]),
         ("weak", "Right direction, too weak\n(best p 0.0025-0.10; e < 10)", vz.CAT[2]),
         ("other", "Other (best p > 0.10\nor run error)", vz.MUTED)]


def miss_causes():
    R = pd.read_csv(ROOT / "results/summary_runs.csv", low_memory=False)
    S = pd.read_csv(ROOT / "results/summary_subtests.csv", low_memory=False)
    rows = []
    for e, _, _ in MODELS:
        r = R[R.exp.eq(e) & R.family.eq("S") & (R.f >= 0.5)]
        s = S[S.exp.eq(e) & S.run_id.isin(r.run_id)].copy()
        g = s.groupby("run_id").agg(hi=("p", lambda p: (p > 0.9).mean() >= 0.5), pmin=("p", "min"))
        miss = r[~r.res.astype(bool)].join(g, on="run_id")
        cause = np.where(miss.hi.fillna(False), "polarity", np.where(miss.pmin.le(0.10).fillna(False), "weak", "other"))
        for c, _, _ in CAUSE:
            rows.append(dict(exp=e, cause=c, n=int((cause == c).sum()), n_runs=len(r), share_of_runs=(cause == c).sum() / len(r)))
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results/e3_miss_causes.csv", index=False)
    return out


def paired_models():
    R = pd.read_csv(ROOT / "results/summary_runs.csv", low_memory=False)
    a = R[R.exp.eq("e3_q38")].set_index("hyp_id")
    b = R[R.exp.eq("e3_w30")].set_index("hyp_id")
    idx = a.index.intersection(b.index)
    d = pd.DataFrame({"fam": a.loc[idx, "family"], "truth": a.loc[idx, "truth"].astype(bool),
                      "q": a.loc[idx, "res"].astype(float), "w": b.loc[idx, "res"].astype(float),
                      "cl": a.loc[idx, "world"].astype(str) + "_" + a.loc[idx, "dataset"].astype(str).str.extract(r"_s(\d+)$")[0]})
    rng = np.random.default_rng(0)
    rows = []
    for lab, m in (("S power", d.fam.eq("S")), ("T false", d.fam.eq("T") & ~d.truth), ("T true", d.fam.eq("T") & d.truth),
                   ("R false", d.fam.eq("R"))):
        x = d[m]
        diff = (x.w - x.q).mean()
        g = x.assign(dd=x.w - x.q).groupby("cl").dd.agg(["sum", "count"])
        ii = rng.integers(0, len(g), (2000, len(g)))
        bs = g["sum"].to_numpy()[ii].sum(1) / g["count"].to_numpy()[ii].sum(1)
        rows.append(dict(endpoint=lab, n=len(x), weak_minus_strong=round(diff, 3), lo=round(np.percentile(bs, 2.5), 3),
                         hi=round(np.percentile(bs, 97.5), 3)))
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results/e3_paired_models.csv", index=False)
    return out


def main():
    E = {e: pd.read_csv(ROOT / f"results/e3_endpoints_{e}.csv") for e, _, _ in MODELS}
    G = pd.read_csv(ROOT / "results/e3_gate.csv")
    MC = miss_causes()
    PM = paired_models()
    print(MC.to_string(index=False))
    print(PM.to_string(index=False))
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0), gridspec_kw=dict(width_ratios=[1.5, 1.45, 1.0]))
    fig.subplots_adjust(wspace=0.36, bottom=0.2, top=0.86, left=0.055, right=0.99)
    # (a) power vs f
    ax = axes[0]
    e0 = E["e3_q38"]
    sp = e0[e0.endpoint.eq("S power") & e0.stratum.str.startswith("f=")].reset_index(drop=True)
    x = np.arange(len(FS))
    ax.plot(x, sp.oracle_sim, color=vz.INK2, lw=2, label="Correct test, α = 0.1 (200 sims / cell)")
    ax.plot(x, sp.oracle_ecal_sim, color=vz.MUTED, lw=2, ls="--", label="Correct test at POPPER's single-test bar (p ≤ 0.0025)")
    for j, (e, lab, c) in enumerate(MODELS):
        s = E[e][E[e].endpoint.eq("S power") & E[e].stratum.str.startswith("f=")].reset_index(drop=True)
        xx = x + (-0.08 + 0.16 * j)
        for i in range(len(s)):
            ax.plot([xx[i]] * 2, [s.ci_lo[i], s.ci_hi[i]], color=c, lw=2, solid_capstyle="round")
        ax.plot(xx, s.rate, "o-", ms=8, color=c, mec=vz.SURFACE, mew=2, lw=1.2, label=f"POPPER · {lab}")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{f:.2f}" for f in FS])
    ax.set_xlabel("Planted effect f (share of target-region variance, before PET blur)")
    ax.set_ylabel("Power on true claims (95% CI)")
    ax.set_ylim(0, 1.05)
    ax.set_title("a  Sensitivity: POPPER misses strong signals", loc="left", fontsize=9.5)
    ax.legend(fontsize=7, loc="lower right", frameon=False)
    ax.grid(axis="y", color=vz.GRID, lw=0.6)
    ax.set_axisbelow(True)
    # (b) localisation
    ax = axes[1]
    cats = [("T Type-I (false: j stronger than k)", "pooled", "False:\nneighbour j stronger\nthan target k", False),
            ("T power (true: k stronger than j)", "pooled", "True:\ntarget k stronger\nthan neighbour j", True),
            ("R Type-I (remote region)", "pooled", "False:\nremote region r\nassociated", False)]
    for i, (ep, st, _, truth) in enumerate(cats):
        for j, (e, lab, c) in enumerate(MODELS):
            r = E[e][E[e].endpoint.eq(ep) & E[e].stratum.eq(st)].iloc[0]
            xx = i + (-0.12 + 0.24 * j)
            ax.plot([xx] * 2, [r.ci_lo, r.ci_hi], color=c, lw=2, solid_capstyle="round")
            ax.plot(xx, r.rate, "o", ms=8, color=c, mec=vz.SURFACE, mew=2)
            ax.text(xx + (-0.07 if j == 0 else 0.07), r.rate, f"{r.rate:.2f}", fontsize=7, color=vz.INK2, va="center",
                    ha="right" if j == 0 else "left")
        fam = "T" if ep.startswith("T") else "R"
        g = G[G.family.eq(fam) & G.truth.eq(truth)]
        ax.plot(i, (g.p_oracle <= 0.1).mean(), "_", ms=16, mew=2.5, color=vz.INK2, clip_on=False,
                label="Correct test, same data" if i == 0 else None)
        if i == 0:
            ax.plot(i, (g.p_naive <= 0.1).mean(), "x", ms=7, mew=1.8, color=vz.MUTED, label="Marginal test of j alone")
    ax.axhline(0.1, color=vz.INK2, lw=1, ls="--")
    ax.text(-0.45, 0.1, "α = 0.1", fontsize=7.5, color=vz.INK2, va="bottom", ha="left")
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels([c[2] for c in cats], fontsize=7.8)
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(-0.02, 1.05)
    ax.set_ylabel("Share of claims validated (95% CI)")
    ax.set_title("b  Localisation: the wrong region wins", loc="left", fontsize=9.5)
    ax.legend(fontsize=7, loc="upper right", frameon=False, numpoints=1)
    ax.grid(axis="y", color=vz.GRID, lw=0.6)
    ax.set_axisbelow(True)
    # (c) causes of misses at f >= 0.50
    ax = axes[2]
    for j, (e, lab, c) in enumerate(MODELS):
        bottom = 0.0
        for k, (cz, clab, cc) in enumerate(CAUSE):
            v = float(MC[(MC.exp == e) & (MC.cause == cz)].share_of_runs.iloc[0])
            n = int(MC[(MC.exp == e) & (MC.cause == cz)].n.iloc[0])
            ax.bar(j, v, bottom=bottom, width=0.55, color=cc, edgecolor=vz.SURFACE, lw=2, label=clab if j == 0 else None)
            if n >= 3:
                ax.text(j, bottom + v / 2, str(n), ha="center", va="center", fontsize=7.5, color=vz.INK)
            bottom += v
        ax.text(j, bottom + 0.01, f"{bottom:.2f}", ha="center", va="bottom", fontsize=7.5, color=vz.INK2)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([m[1].replace(", ", "\n") for m in MODELS], fontsize=7.8)
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(0, 0.62)
    ax.set_ylabel("Share of true claims missed, f ≥ 0.50")
    ax.set_title("c  Why the misses happen", loc="left", fontsize=9.5)
    ax.legend(fontsize=6.8, loc="upper right", frameon=False)
    ax.grid(axis="y", color=vz.GRID, lw=0.6)
    ax.set_axisbelow(True)
    fig.savefig(ROOT / "figures/fig_e3_spikein.png", dpi=200)
    print("figure -> figures/fig_e3_spikein.png")


if __name__ == "__main__":
    main()
