#!/usr/bin/env python3
"""E1 figure (capability ladder on permutation nulls). Aggregates only; English text.
Reads results/summary_typeI.csv, summary_subtests.csv, failure_mechanisms.csv -> figures/fig_e1_ladder.png"""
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

T = pd.read_csv(ROOT / "results/summary_typeI.csv")
S = pd.read_csv(ROOT / "results/summary_subtests.csv")
D = pd.read_csv(ROOT / "results/failure_mechanisms.csv")
ARMS = [("adni_rc1_w30", "Qwen3-30B instruct\n(2025, no reasoning)"), ("adni_rc1_q38off", "Qwen3.8-27B\nreasoning off"),
        ("adni_rc1_q38", "Qwen3.8-27B\nreasoning on (medium)")]
C_RUN, C_GRD = vz.CAT[0], vz.MUTED


def cp(k, n):
    return (stats.beta.ppf(.025, k, n - k + 1) if k else 0.0, stats.beta.ppf(.975, k + 1, n - k) if k < n else 1.0)


def main():
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4))
    fig.subplots_adjust(wspace=0.45, bottom=0.25, top=0.82, left=0.08, right=0.98)
    x = np.arange(len(ARMS))
    ax = axes[0]
    ax.axhline(0.1, color=vz.INK2, lw=1, ls="--")
    ax.text(len(ARMS) - 0.5, 0.1, " α = 0.1", fontsize=7.5, color=vz.INK2, va="bottom", ha="right")
    for i, (e, _) in enumerate(ARMS):
        for off, metric, c, lab in [(-0.12, "typeI", C_RUN, "as run"), (0.12, "typeI_drop_unsupported_p", C_GRD, "only executed p-values")]:
            r = T[(T.exp == e) & (T.metric == metric) & (T.convention == "all_runs")].iloc[0]
            ax.plot([i + off] * 2, [r.ci_lo, r.ci_hi], color=c, lw=2, solid_capstyle="round")
            ax.plot(i + off, r.rate, "o", ms=8, color=c, mec=vz.SURFACE, mew=2, label=lab if i == 0 else None)
            ax.text(i + off + 0.06, r.rate, f"{r.rate:.3f}", fontsize=7.5, color=vz.INK2, va="center")
    ax.set_xticks(x)
    ax.set_xticklabels([a[1] for a in ARMS], fontsize=8)
    ax.set_ylabel("Type-I (95% CI)")
    ax.set_ylim(0, 0.25)
    ax.set_title("a  False rejection rate, 250 null runs each", loc="left", fontsize=9.5)
    ax.legend(fontsize=7.5, loc="upper left", frameon=False)
    ax.grid(axis="y", color=vz.GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax = axes[1]
    for i, (e, _) in enumerate(ARMS):
        s = S[(S.exp == e) & (S.status == "success") & S.p.notna() & (S.p < 1)]
        k, n = int(s.p_in_output.eq(False).sum()), len(s)
        lo, hi = cp(k, n)
        ax.bar(i, k / n, width=0.55, color=C_RUN)
        ax.plot([i, i], [lo, hi], color=vz.INK2, lw=1)
        d = D[D.exp == e]
        cross = s.merge(d[["run_id", "crossing_attempt"]], left_on=["run_id", "attempt"], right_on=["run_id", "crossing_attempt"])
        kc, nc = int(cross.p_in_output.eq(False).sum()), len(cross)
        ax.plot(i, kc / nc, "D", ms=7, color=vz.CAT[1], mec=vz.SURFACE, mew=1.5, label="tests that triggered a false rejection" if i == 0 else None)
        ax.text(i + 0.32, k / n, f"{k}/{n}", fontsize=7.5, color=vz.INK2, va="center")
        ax.text(i + 0.12, kc / nc, f" {kc}/{nc}", fontsize=7.5, color=vz.INK2, va="center")
    ax.bar([], [], color=C_RUN, label="all implemented sub-tests")
    ax.set_xticks(x)
    ax.set_xticklabels([a[1] for a in ARMS], fontsize=8)
    ax.set_ylabel("Share with a p-value no executed\ncode printed")
    ax.set_ylim(0, 0.8)
    ax.set_title("b  Evidence without execution basis", loc="left", fontsize=9.5)
    ax.legend(fontsize=7.5, loc="upper left", frameon=False)
    ax.grid(axis="y", color=vz.GRID, lw=0.6)
    ax.set_axisbelow(True)
    fig.savefig(ROOT / "figures/fig_e1_ladder.png", dpi=200)
    print("figure -> figures/fig_e1_ladder.png")


if __name__ == "__main__":
    main()
