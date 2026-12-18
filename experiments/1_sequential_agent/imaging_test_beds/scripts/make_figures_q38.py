#!/usr/bin/env python3
"""GNG-2 figures (Qwen3.8-27B arms vs the legacy Qwen3-30B arms). Aggregates only; English text.
Reads results/summary_typeI.csv, summary_runs.csv, summary_subtests.csv, failure_mechanisms.csv, oracle_tests.csv.
Writes figures/fig_q38_typeI.png, fig_q38_pvalues.png, fig_q38_mechanisms.png."""
from __future__ import annotations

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

FIG = ROOT / "figures"
T = pd.read_csv(ROOT / "results/summary_typeI.csv")
S = pd.read_csv(ROOT / "results/summary_subtests.csv")
D = pd.read_csv(ROOT / "results/failure_mechanisms.csv")
O = pd.read_csv(ROOT / "results/oracle_tests.csv")
C_NEW, C_OLD, C_REF = vz.CAT[0], vz.CAT[1], vz.MUTED


def cp(k, n):
    return (stats.beta.ppf(.025, k, n - k + 1) if k else 0.0, stats.beta.ppf(.975, k + 1, n - k) if k < n else 1.0)


def row(exp, metric="typeI", conv="all_runs"):
    r = T[(T.exp == exp) & (T.metric == metric) & (T.convention == conv) & (T.truth == False)]  # noqa: E712
    return r.iloc[0] if len(r) else None


def fig_typeI():
    o = O[O.table.isin([f"perm_{k:02d}" for k in range(1, 6)])]
    ko, no = int((o.p < 0.1).sum()), len(o)
    rows = [  # (label, k, n, lo, hi, color, group)
        ("ADNI nulls · relevance checker on", "adni_rc1_q38", C_NEW),
        ("ADNI nulls · relevance checker off", "adni_rc0_q38", C_NEW),
        ("DiscoveryBench nulls", "calib_db_rc1_q38", C_NEW),
        ("ADNI nulls · relevance checker on", "adni_rc1", C_OLD),
        ("ADNI nulls · relevance checker off", "adni_rc0", C_OLD),
        ("DiscoveryBench nulls", "calib_db_rc1", C_OLD),
    ]
    items = []
    for lab, e, c in rows:
        r = row(e)
        if r is not None:
            items.append((lab, int(r.rejections), int(r.n), r.ci_lo, r.ci_hi, c))
    lo, hi = cp(ko, no)
    items.insert(3, ("One pre-specified test per hypothesis (oracle)", ko, no, lo, hi, C_REF))
    fig, ax = plt.subplots(figsize=(9.0, 4.0))
    fig.subplots_adjust(left=0.33, right=0.70, top=0.90, bottom=0.13)
    y = np.arange(len(items))[::-1].astype(float)
    y[4:] -= 0.5  # gap before the legacy model
    ax.axvline(0.1, color=vz.INK2, lw=1, ls="--", zorder=1)
    ax.axvline(0.12, color=vz.INK2, lw=1, ls=":", zorder=1)
    ax.axvline(0.018, color=C_REF, lw=1, ls="-", alpha=0.6, zorder=1)
    for yy, (lab, k, n, l, h, c) in zip(y, items):
        ax.plot([l, h], [yy, yy], color=c, lw=2, solid_capstyle="round", zorder=2)
        ax.plot(k / n, yy, "o", ms=8, color=c, mec=vz.SURFACE, mew=2, zorder=3)
        ax.text(1.02, yy, f"{k}/{n} = {k / n:.3f}  [{l:.3f}, {h:.3f}]", va="center", fontsize=8, color=vz.INK2,
                transform=ax.get_yaxis_transform(), clip_on=False)
    ax.set_yticks(y)
    ax.set_yticklabels([it[0] for it in items], fontsize=8.5)
    ax.set_xlim(0, 0.75)
    ax.set_xlabel("False rejection rate (Type-I), 95% Clopper-Pearson CI")
    ax.text(0.1, 1.02, "nominal α = 0.1", transform=ax.get_xaxis_transform(), fontsize=7.5, color=vz.INK2, ha="right")
    ax.text(0.12, 1.02, " kill threshold 0.12", transform=ax.get_xaxis_transform(), fontsize=7.5, color=vz.INK2, ha="left")
    ax.text(0.024, (y[3] + y[4]) / 2, "POPPER rule with valid p-values: 0.018", fontsize=7.5, color=vz.MUTED,
            ha="left", va="center", bbox=dict(fc=vz.SURFACE, ec="none", pad=1.5), zorder=4)
    ax.set_ylim(y.min() - 0.6, y.max() + 1.0)
    for c, lab, yy in [(C_NEW, "Qwen3.8-27B (thinking, medium)", y[0] + 0.7), (C_OLD, "Qwen3-30B-A3B-Instruct (legacy, partial)", y[4] + 0.7)]:
        ax.text(-0.005, yy, lab, transform=ax.get_yaxis_transform(), fontsize=8.5, color=vz.INK, ha="right",
                fontweight="bold", va="center")
        ax.plot([], [], "o", color=c, label=lab.split(" (")[0])
    ax.plot([], [], "o", color=C_REF, label="Oracle (no agent)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.13), fontsize=7.5, frameon=False, ncol=3, handletextpad=0.2,
              columnspacing=0.8)
    ax.grid(axis="x", color=vz.GRID, lw=0.6)
    ax.set_axisbelow(True)
    fig.savefig(FIG / "fig_q38_typeI.png", dpi=200)
    plt.close(fig)


def fig_pvalues():
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 2.9), sharey=False)
    fig.subplots_adjust(wspace=0.3, bottom=0.2, top=0.85)
    panels = [("ADNI null tables (rc1 + rc0)", S.exp.isin(["adni_rc1_q38", "adni_rc0_q38"])),
              ("DiscoveryBench nulls", S.exp.eq("calib_db_rc1_q38"))]
    bins = np.linspace(0, 1, 21)
    for ax, (title, m) in zip(axes, panels):
        p = S[m & S.status.eq("success") & S.p.notna()].p.clip(0, 1).to_numpy()
        h, _ = np.histogram(p, bins=bins)
        ax.bar(bins[:-1], h / len(p), width=0.05 - 0.004, align="edge", color=C_NEW, edgecolor="none")
        ax.axhline(0.05, color=vz.INK2, lw=1, ls="--")
        ax.text(1.0, 0.05, " uniform", fontsize=7.5, color=vz.INK2, va="center")
        ax.set_title(f"{title}\n{len(p)} sub-tests · p < 0.05: {(p < 0.05).mean():.1%}", fontsize=9)
        ax.set_xlabel("Sub-test p-value")
        ax.set_xlim(0, 1)
        ax.grid(axis="y", color=vz.GRID, lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Share of sub-tests")
    fig.savefig(FIG / "fig_q38_pvalues.png", dpi=200)
    plt.close(fig)


def fig_mechanisms():
    order = ["fabricated_p_after_code_error", "p_without_execution_basis", "implication_failure", "subgroup_flexibility",
             "accumulation_across_tests", "single_small_p"]
    names = {"fabricated_p_after_code_error": "Fabricated p after code error", "p_without_execution_basis": "p not printed by any executed code",
             "implication_failure": "Test not implied by the hypothesis", "subgroup_flexibility": "Agent-chosen subgroup",
             "accumulation_across_tests": "Several moderate p-values combined", "single_small_p": "One supported small p"}
    arms = [("DiscoveryBench nulls", "calib_db_rc1_q38", 40), ("ADNI · checker on", "adni_rc1_q38", 250),
            ("ADNI · checker off", "adni_rc0_q38", 250)]
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.0), sharey=True)
    fig.subplots_adjust(left=0.27, wspace=0.12, bottom=0.18, top=0.84)
    yy = np.arange(len(order))[::-1]
    for ax, (title, e, n) in zip(axes, arms):
        d = D[D.exp == e]
        cnt = [int((d.primary == k).sum()) for k in order]
        ax.barh(yy, cnt, height=0.62, color=C_NEW)
        for y0, c in zip(yy, cnt):
            if c:
                ax.text(c + 0.2, y0, f"{c}", va="center", fontsize=8, color=vz.INK2)
        ax.set_title(f"{title}\n{len(d)} of {n} null runs rejected", fontsize=8.5)
        ax.set_xlim(0, max(12, max(cnt) + 2))
        ax.grid(axis="x", color=vz.GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_xlabel("Runs (primary mechanism)")
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True, nbins=4))
    axes[0].set_yticks(yy)
    axes[0].set_yticklabels([names[k] for k in order], fontsize=8.5)
    fig.savefig(FIG / "fig_q38_mechanisms.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    fig_typeI()
    fig_pvalues()
    fig_mechanisms()
    print("figures ->", FIG)
