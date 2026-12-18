#!/usr/bin/env python3
"""Fig 3 phase A figure (aggregates only; English text): the test bed for auditing published claims out of cohort.
(a) source cohorts of the 266 gold-T claims; (b) measure availability by cohort (D); (c) eligible non-source chunks
per claim (D projection); (d) claims testable in each cohort (D projection). -> figures/fig3a_testbed.png"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
F3 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(next(p for p in F3.parents if (p / "shared/paths.py").exists()) / "shared"))
import vizstyle as vz  # noqa: E402

vz.apply()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

COH = ["ADNI", "SCAN", "HABS_HD", "MCSA", "A4LEARN", "POINTER", "HABS", "ADNI_DOD"]
MEAS = [("Amyloid PET", "amyloid_cortical_composite_suvr"), ("Tau PET", "tau_temporal_metaroi_suvr"),
        ("FDG PET", "fdg_metaroi_suvr"), ("Hippocampal vol.", "hippocampus_volume_mm3"), ("Diagnosis", "diagnosis"),
        ("MMSE", "mmse"), ("CDR-SB", "cdr_sb"), ("ADAS-Cog 13", "adas_cog13"), ("CDR-SB slope", "cdr_sb_slope_per_year"),
        ("MMSE slope", "mmse_slope_per_year"), ("Progression", "progressed_to_worse_diagnosis"), ("APOE e4", "apoe4_carrier")]


def main():
    A = pd.read_csv(F3 / "results/availability_D_matrix.csv")
    A = A[A.family == "any"].set_index("cohort").reindex(COH)
    E = pd.read_csv(F3 / "results/eligibility_D_readings.csv")
    S = pd.read_csv(F3 / "lit/t_claims_sources.csv", dtype=str).fillna("")

    fig = plt.figure(figsize=(15, 10.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.35], height_ratios=[0.8, 1], wspace=0.28, hspace=0.42,
                          left=0.07, right=0.98, top=0.91, bottom=0.08)

    # (a) sources of the claims
    ax = fig.add_subplot(gs[0, 0])
    cat = np.select([S.rule.str.startswith("no full text, unnamed"), S.source_cohorts.str.contains("ADNI"),
                     S.source_cohorts != ""], ["ADNI assumed (no full text, unnamed)", "ADNI named in the paper",
                                               "Another of our cohorts"], "None of our cohorts")
    order = [("ADNI named in the paper", vz.CAT[0]), ("ADNI assumed (no full text, unnamed)", vz.BLUE_SEQ[1]),
             ("Another of our cohorts", vz.CAT[1]), ("None of our cohorts", vz.CAT[2])]
    left = 0
    for lab, col in order:
        k = int((cat == lab).sum())
        ax.barh(0, k, left=left, color=col, height=0.8, edgecolor=vz.SURFACE, lw=2)
        if k >= 12:
            ax.text(left + k / 2, 0, str(k), ha="center", va="center", fontsize=9,
                    color=vz.SURFACE if col in (vz.CAT[0], vz.CAT[1]) else vz.INK)
        left += k
    ax.set_xlim(0, len(S))
    ax.set_yticks([])
    ax.set_ylim(-1.7, 0.55)
    ax.set_xlabel(f"Published testable claims (n = {len(S)}, {S.pmid.nunique()} papers)")
    ax.legend(handles=[Patch(color=c, label=l) for l, c in order], loc="lower center", bbox_to_anchor=(0.5, 0.0),
              ncol=2, frameon=False, fontsize=8.5)
    ax.set_title("a  Which of our cohorts each claim's paper used", loc="left")

    # (b) availability heatmap
    ax = fig.add_subplot(gs[0, 1])
    M = np.array([[A.loc[c, m] / A.loc[c, "people"] if c in A.index and A.loc[c, "people"] > 0 else np.nan
                   for _, m in MEAS] for c in COH], dtype=float)
    cmap = LinearSegmentedColormap.from_list("b", [vz.SURFACE] + vz.BLUE_SEQ)
    ax.imshow(M, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(len(COH)):
        for j in range(len(MEAS)):
            v = M[i, j]
            ax.text(j, i, "–" if not v > 0 else "<1%" if v < 0.005 else f"{v:.0%}" if v < 0.995 else "all",
                    ha="center", va="center",
                    fontsize=7.8, color=vz.SURFACE if v > 0.6 else vz.INK)
    ax.set_xticks(range(len(MEAS)), [m for m, _ in MEAS], rotation=35, ha="right")
    ax.set_yticks(range(len(COH)), [f"{c} ({int(A.loc[c, 'people']):,})" for c in COH])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("b  Share of discovery-role participants with each measure", loc="left")

    # (c) eligible non-source chunks per claim
    ax = fig.add_subplot(gs[1, 0])
    ok = E[E.eligible & ~E.source]
    per_claim = ok.groupby("claim_id").chunk.nunique().reindex(S.claim_id, fill_value=0)
    reads = E.groupby("claim_id").reading.nunique()
    tr = ok.groupby("claim_id").reading.nunique().reindex(reads.index, fill_value=0)
    allr = (tr == reads).reindex(S.claim_id, fill_value=False)
    bins = [0, 1, 2, 3, 5, 8, 100]
    labs = ["0", "1", "2", "3-4", "5-7", "8+"]
    b = pd.cut(per_claim, bins=[-0.5, 0.5, 1.5, 2.5, 4.5, 7.5, 1000], labels=labs)
    x = np.arange(len(labs))
    full = [int(((b == l) & allr.values).sum()) for l in labs]
    part = [int(((b == l) & ~allr.values).sum()) for l in labs]
    ax.bar(x, full, color=vz.CAT[0], width=0.7, label="every reading testable")
    ax.bar(x, part, bottom=full, color=vz.BLUE_SEQ[1], width=0.7, label="some readings not testable")
    for xi, f, p in zip(x, full, part):
        ax.text(xi, f + p + 1.5, str(f + p), ha="center", va="bottom", fontsize=8.5, color=vz.INK)
    ax.set_xticks(x, labs)
    ax.set_ylim(0, max(np.add(full, part)) * 1.15)
    ax.set_xlabel("Eligible cohort x tracer chunks outside the source cohorts (any reading)")
    ax.set_ylabel("Claims")
    ax.legend(loc="upper left", frameon=False, fontsize=8.5)
    ax.set_title("c  How many independent chunks can test each claim (projection on D)", loc="left")

    # (d) claims testable per cohort
    ax = fig.add_subplot(gs[1, 1])
    pc = ok.groupby("cohort").claim_id.nunique().reindex(COH, fill_value=0)
    src = E[E.source].groupby("cohort").claim_id.nunique().reindex(COH, fill_value=0)
    y = np.arange(len(COH))[::-1]
    ax.barh(y, pc.values, color=vz.CAT[0], height=0.62, label="testable (eligible, cohort not a source)")
    ax.barh(y, src.values, left=pc.values, color=vz.GRID, height=0.62, label="excluded: cohort is the claim's source")
    for yi, a, s_ in zip(y, pc.values, src.values):
        ax.text(a - 3, yi, f"{a}", va="center", ha="right", fontsize=8.5, color=vz.SURFACE)
        if s_ > 0:
            ax.text(a + s_ + 2, yi, f"+{s_} source", va="center", fontsize=8, color=vz.MUTED)
    ax.set_yticks(y, COH)
    ax.set_xlim(0, len(S))
    ax.set_xlabel("Claims (of 266) with >= 1 eligible reading in the cohort")
    ax.legend(loc="lower right", frameon=False, fontsize=8.5)
    ax.set_title("d  Claims each cohort can test (projection on D)", loc="left")

    fig.suptitle("Fig 3 test bed: published claims meet cohorts their authors never used", x=0.07, ha="left",
                 fontsize=13, fontweight="bold")
    out = F3 / "figures/fig3a_testbed.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=200)
    print("wrote", out)


if __name__ == "__main__":
    main()
