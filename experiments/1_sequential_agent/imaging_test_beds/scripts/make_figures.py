#!/usr/bin/env python3
"""Figures for report.md (English text; reference palette via shared/vizstyle.py). Reads results/summary_*.csv."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "shared/paths.py").exists()) / "shared"))  # path map
from paths import resolve, resolve_str  # noqa: E402
import vizstyle as vz  # noqa: E402

vz.apply()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.transforms import blended_transform_factory as blended  # noqa: E402

FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
T = pd.read_csv(ROOT / "results/summary_typeI.csv")
R = pd.read_csv(ROOT / "results/summary_runs.csv")
S = pd.read_csv(ROOT / "results/summary_subtests.csv")
LAB = {"calib_db_rc1": "DiscoveryBench\nrelevance checker on", "adni_rc1": "ADNI null tables\nrelevance checker on",
       "adni_rc0": "ADNI null tables\nrelevance checker off"}
C_RC = {1: vz.CAT[0], 0: vz.CAT[1]}


def fig_typeI():
    t = T[(T.convention == "all_runs")]
    arms = [("calib_db_rc1", False), ("adni_rc1", False), ("adni_rc0", False)]
    arms = [a for a in arms if ((t.exp == a[0]) & (t.truth == a[1])).any()]
    fig, ax = plt.subplots(figsize=(7.6, 3.3))
    fig.subplots_adjust(right=0.78)
    ax.axvline(0.1, color=vz.INK2, lw=1, ls="--")
    ax.text(0.1, len(arms) - 0.35, "  nominal α = 0.1", color=vz.INK2, fontsize=8, va="bottom")
    for i, (e, tr) in enumerate(arms[::-1]):
        r = t[(t.exp == e) & (t.truth == tr)].iloc[0]
        col = vz.CAT[2] if e.startswith("calib") else C_RC[int(e[-1])]
        ax.plot([r.ci_lo, r.ci_hi], [i, i], color=col, lw=2, solid_capstyle="round")
        ax.plot(r.rate, i, "o", ms=8, color=col, mec=vz.SURFACE, mew=2)
        ax.text(1.02, i, f"{r.rate:.3f}  ({int(r.rejections)}/{int(r.n)})\n95% CI {r.ci_lo:.3f}–{r.ci_hi:.3f}",
                va="center", fontsize=8, color=vz.INK, transform=blended(ax.transAxes, ax.transData))
    ax.set_yticks(range(len(arms)))
    ax.set_yticklabels([LAB[e] for e, _ in arms[::-1]])
    ax.plot(0.103, len(arms) - 1, marker="|", ms=14, color=vz.MUTED)
    ax.text(0.103, len(arms) - 1 + 0.18, "paper 0.103", fontsize=7.5, color=vz.MUTED, ha="center")
    ax.axvline(0.323, color=vz.MUTED, lw=1, ls=":")
    ax.text(0.323, -0.6, "simulation S3 (adaptive reuse) 0.323", fontsize=7.5, color=vz.MUTED, ha="center")
    ax.set_xlim(0, 0.6)
    ax.set_ylim(-0.8, len(arms) - 0.2)
    ax.set_xlabel("Empirical Type-I error (share of null hypotheses POPPER rejected)")
    ax.set_title("POPPER Type-I error, local Qwen3-30B-A3B, α = 0.1", loc="left")
    fig.savefig(FIG / "fig_typeI.png")
    plt.close(fig)


def fig_pvalues():
    ok = S[(S.status == "success") & S.exp.str.startswith("adni") & S.p.notna()]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.2), sharey=True)
    bins = np.linspace(0, 1, 21)
    for ax, rc in zip(axes, (1, 0)):
        p = ok[ok.relevance == rc].p.clip(0, 1)
        if len(p) == 0:
            continue
        w = np.ones(len(p)) / len(p) / (bins[1] - bins[0])
        ax.hist(p, bins=bins, weights=w, color=C_RC[rc], edgecolor=vz.SURFACE, linewidth=2)
        ax.axhline(1, color=vz.INK2, lw=1, ls="--")
        ax.text(0.99, 1.04, "uniform (valid null p)", ha="right", fontsize=7.5, color=vz.INK2,
                transform=ax.get_yaxis_transform())
        ax.set_title(f"Relevance checker {'on' if rc else 'off'}: {len(p)} sub-tests", loc="left", fontsize=10)
        ax.set_xlabel("Sub-test p-value reported to the e-value")
        ax.text(0.98, 0.85, f"p < 0.05: {(p < 0.05).mean():.1%}\np = 1 (gave up): {(p >= 1).mean():.1%}",
                transform=ax.transAxes, ha="right", va="top", fontsize=8, color=vz.INK)
    axes[0].set_ylabel("Density")
    fig.suptitle("Sub-test p-values on the ADNI null tables", x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "fig_subtest_pvalues.png")
    plt.close(fig)


def fig_failure_modes():
    ok = S[(S.status == "success") & S.exp.str.startswith("adni") & S.p.notna()].copy()
    if not len(ok):
        return
    ok["no_outcome"] = ~ok.uses_outcome.astype(bool)
    feats = [("no_outcome", "uses no outcome column\n(tests an association the null keeps)"),
             ("outcome_switch", "switches to another outcome"),
             ("multi_outcome", "uses ≥ 2 outcome columns"),
             ("subgroup_filter", "subsets / stratifies rows"),
             ("p_mismatch", "reported p not found in code output")]
    ok["multi_outcome"] = ok.n_outcomes_used >= 2
    ok["p_mismatch"] = ok.p_in_output.eq(False)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4), sharey=True)
    y = np.arange(len(feats))[::-1]
    for k, rc in enumerate((1, 0)):
        g = ok[ok.relevance == rc]
        if not len(g):
            continue
        share = [g[f].astype(bool).mean() for f, _ in feats]
        sig = [(g[g[f].astype(bool)].p < 0.05).mean() if g[f].astype(bool).any() else np.nan for f, _ in feats]
        h = 0.36
        axes[0].barh(y + (h / 2 if rc else -h / 2), share, height=h, color=C_RC[rc],
                     label=f"relevance checker {'on' if rc else 'off'}")
        axes[1].barh(y + (h / 2 if rc else -h / 2), sig, height=h, color=C_RC[rc])
    base = (ok.p < 0.05).mean()
    axes[1].axvline(0.05, color=vz.INK2, lw=1, ls="--")
    axes[1].text(0.05, len(feats) - 0.4, " 0.05 expected", fontsize=7.5, color=vz.INK2)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([lab for _, lab in feats], fontsize=8)
    axes[0].set_xlabel("Share of implemented sub-tests")
    axes[1].set_xlabel("Share of those sub-tests with p < 0.05")
    axes[0].legend(loc="lower right")
    axes[0].set_title("What the sub-tests did", loc="left", fontsize=10)
    axes[1].set_title(f"How often they 'found' something (all: {base:.1%})", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "fig_failure_modes.png")
    plt.close(fig)


def fig_evalue_paths():
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.2), sharey=True)
    for ax, rc in zip(axes, (1, 0)):
        g = R[(R.exp == f"adni_rc{rc}")]
        for _, r in g.iterrows():
            p = np.array(json.loads(r.p_values), float)
            if not len(p):
                continue
            e = np.cumprod(0.5 * np.clip(p, 1e-300, 1) ** -0.5)
            col = vz.CAT[7] if r.res else vz.MUTED
            ax.plot(np.arange(1, len(e) + 1), np.log10(e), color=col, lw=1.6 if r.res else 0.8,
                    alpha=0.95 if r.res else 0.35)
        ax.axhline(1, color=vz.INK2, lw=1, ls="--")
        ax.text(5.05, 1.05, "reject: E ≥ 1/α = 10", fontsize=7.5, color=vz.INK2, ha="right", va="bottom")
        ax.set_xticks(range(1, 6))
        ax.set_xlabel("Sub-test number")
        ax.set_title(f"Relevance checker {'on' if rc else 'off'} "
                     f"({int(g.res.sum())} of {len(g)} runs rejected, red)", loc="left", fontsize=10)
    axes[0].set_ylabel("log10 cumulative e-value")
    fig.tight_layout()
    fig.savefig(FIG / "fig_evalue_paths.png")
    plt.close(fig)


if __name__ == "__main__":
    fig_typeI()
    fig_pvalues()
    fig_failure_modes()
    fig_evalue_paths()
    print("figures ->", FIG)
