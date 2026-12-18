#!/usr/bin/env python3
"""Extended Data Fig. 9 | Audit: positive controls, permutation null and where verdicts vary.  Aggregates only:
  experiments/4_published_claims/imaging_audit/results/audit/CONF_controls_readings.csv, CONF_controls_summary.txt   six positive controls and their flips
  experiments/4_published_claims/imaging_audit/results/audit/CONF_confirmed_N2.txt                                   discoveries in 20 outcome permutations
  experiments/4_published_claims/imaging_audit/results/audit/CONF_confirmed_claims.csv + analyze_audit.features()    discovery share by claim feature (E4)
  experiments/4_published_claims/imaging_audit/results/audit/CONF_confirmed_contested_sensitivity.txt                E1 without the two contested claims
  paper/supplementary/ST6_readings.csv                                             matched readings that differ only in using
                                                                                   hippocampal volume vs the volume ratio
-> ED9.pdf / .svg / .tiff / .png, source_data/ED9.xlsx"""
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import paperstyle as ps  # noqa: E402

F3 = ps.P3 / "experiments/4_published_claims/imaging_audit"
sys.path.insert(0, str(F3 / "scripts/audit"))
sys.path.insert(0, str(next(p for p in F3.parents if (p / "shared/paths.py").exists()) / "shared"))
ps.apply()
from analyze_audit import features  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

A = F3 / os.environ.get("FIG3_AUDIT_SUBDIR", "results/audit_sv")  # 12-12 NOTE S-V2d: corrected audit primary
SD = ps.Source("ED9")
CTRL = {"K1": "Amyloid higher in dementia than in controls", "K2": "Higher tau, worse CDR-SB", "K3": "Older age, lower hippocampal ratio",
        "K4": "FDG lower in dementia than in controls", "K5": "More APOE ε4 alleles, higher amyloid", "K6": "Amyloid-positive, higher tau"}


def panel_a(ax):
    R = pd.read_csv(A / "CONF_controls_readings.csv")
    summ = (A / "CONF_controls_summary.txt").read_text()
    rows = []
    for i, k in enumerate(CTRL):
        r = R[R.claim_id.str.startswith(k + " ") & ~R.claim_id.str.endswith("[FLIPPED]")].iloc[0]
        line = next(x for x in summ.splitlines() if x.strip().startswith(k + " ") and "[FLIPPED]" not in x)
        fl = next(x for x in summ.splitlines() if x.strip().startswith(k + " ") and "[FLIPPED]" in x)
        disc, dflip = "discovered True" in line, "discovered True" in fl
        le = float(re.search(r"log10 e\s+([\-\d.]+)", line)[1])
        lo, hi = r.d_re - 1.96 * r.se_re, r.d_re + 1.96 * r.se_re
        ps.pt(ax, r.d_re, i, lo, hi, c=ps.TYPED, filled=disc, horiz=True)
        ax.text(1.04, i, f"{le:.0f}", transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=5.6)
        ax.text(1.33, i, f"{int(r.n_chunks)}", transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=5.6)
        ax.text(1.56, i, f"{int(r.n_total):,}", transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=5.6)
        rows.append(dict(control=CTRL[k], d_pooled=r.d_re, lo=lo, hi=hi, log10_e=le, blocks=int(r.n_chunks), people=int(r.n_total),
                         discovered=disc, discovered_when_flipped=dflip))
    for x, t in ((1.04, "log10 e"), (1.33, "blocks"), (1.56, "people")):
        ax.text(x, -0.85, t, transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=5.6)
    ax.axvline(0, color=ps.G3, lw=0.5, zorder=0)
    ps.cats(ax, list(CTRL.values()), axis="y", pad=0.65)
    ax.set_xlim(-0.05, 0.65)
    ax.set_xticks([0, 0.2, 0.4, 0.6])
    ax.set_xlabel("Pooled standardised effect in the stated direction")
    SD.add("a", pd.DataFrame(rows))
    return sum(r["discovered"] for r in rows), sum(r["discovered_when_flipped"] for r in rows)


def panel_b(ax):
    t = (A / "CONF_confirmed_N2.txt").read_text()
    d = [int(x) for x in re.search(r"per permutation \[([\d, ]+)\]", t)[1].split(",")]
    rv = [int(x) for x in re.search(r"reversals \[([\d, ]+)\]", t)[1].split(",")]
    x = np.arange(1, len(d) + 1)
    ax.bar(x, d, width=0.7, color=ps.G1, lw=0)
    ax.plot(x[np.array(d) == 0], np.zeros(sum(v == 0 for v in d)), "o", ms=2.2, mfc=ps.WHITE, mec=ps.G2, mew=0.5, clip_on=False, zorder=3)
    ax.set_xlim(0.2, len(d) + 0.8)
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.set_ylim(0, 3)
    ax.set_yticks([0, 1, 2, 3])
    ax.set_xlabel("Outcome permutation")
    ax.set_ylabel("False discoveries\n(per permutation)")
    SD.add("b", pd.DataFrame(dict(permutation=x, discoveries=d, reversals=rv)))
    return sum(v > 0 for v in d), len(d)


def panel_c(ax):
    C = pd.read_csv(A / "CONF_confirmed_claims.csv").merge(features(), on="claim_id")
    C["pop"] = C.population.where(C.population.isin(["none", "CN", "MCI", "Dementia"]), "other")
    groups = [("Exposure", "exposure_family", [("MRI", "MRI"), ("tau", "Tau PET"), ("amyloid", "Amyloid PET"), ("group", "Clinical group"),
                                               ("other (demographic, genetic, clinical)", "Demographic, genetic"), ("FDG", "FDG PET")]),
              ("Outcome", "outcome_family", [("cognition", "Cognition"), ("diagnosis/progression", "Diagnosis or progression"), ("imaging", "Imaging")]),
              ("Population", "pop", [("none", "Whole cohort"), ("CN", "Cognitively normal"), ("MCI", "Mild cognitive impairment"),
                                     ("Dementia", "Dementia"), ("other", "Other subgroup")]),
              ("Gold standard", "approx", [(False, "No approximation needed"), (True, "Approximation flagged")])]
    y, ticks, rows = 0.0, [], []
    for gname, col, levels in groups:
        ax.text(-0.03, y, gname, transform=ax.get_yaxis_transform(), fontsize=6.0, fontweight="bold", ha="right", va="center")
        y += 0.8
        for lv, lab in levels:
            d = C[C[col] == lv]
            k, n = int(d.disc.sum()), len(d)
            lo, hi = ps.cp(k, n)
            ps.pt(ax, k / n, y, lo, hi, c=ps.TYPED, horiz=True)
            ax.text(1.04, y, f"{k}/{n}", transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=5.6)
            ticks.append((y, lab))
            rows.append(dict(group=gname, level=lab, supported=k, n=n, share=k / n, lo=lo, hi=hi))
            y += 1.0
        y += 0.3
    ax.set_yticks([t[0] for t in ticks])
    ax.set_yticklabels([t[1] for t in ticks])
    ax.tick_params(axis="y", length=0, pad=2.5)
    ax.set_ylim(y - 0.7, -0.5)
    ps.unit(ax, "x", lim=(0, 1.0))
    ax.set_xlabel("Claims supported")
    SD.add("c", pd.DataFrame(rows))


def panel_d(ax):
    s = (A / "CONF_confirmed_summary.txt").read_text()
    t = (A / "CONF_confirmed_contested_sensitivity.txt").read_text()
    a = re.search(r"E1 discovered (\d+)/(\d+)", s)
    b = re.search(r"excluding contested \((\d+) removed\): E1 (\d+)/(\d+)", t)
    rows = []
    for i, (lab, k, n) in enumerate((("All testable claims", int(a[1]), int(a[2])), (f"Without {b[1]} contested claims", int(b[2]), int(b[3])))):
        lo, hi = ps.cp(k, n)
        ps.pt(ax, k / n, i, lo, hi, c=ps.TYPED, horiz=True, filled=(i == 0))
        ax.text(1.04, i, f"{k}/{n}", transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=5.6)
        rows.append(dict(analysis=lab, supported=k, n=n, share=k / n, lo=lo, hi=hi))
    ps.cats(ax, [r["analysis"] for r in rows], axis="y", pad=0.7)
    ps.unit(ax, "x", lim=(0, 1.0))
    ax.set_xlabel("Claims supported")
    SD.add("d", pd.DataFrame(rows))


def panel_e(ax):
    S = pd.read_csv(ps.P3 / "paper/supplementary/ST6_readings.csv")
    S["t"] = S.testable.astype(str).str.lower().isin(["yes", "true"])
    S["d"] = S.discovered_reading_parametric.astype(str).str.lower().isin(["yes", "true"])
    T = S[S.t].copy()
    T["key"] = T.record.str.replace("hippocampus_volume_mm3", "HIPPO").str.replace("hippocampus_icv_ratio", "HIPPO")
    V = T[T.record.str.contains("hippocampus_volume_mm3")].set_index(["claim_id", "key"]).d
    R = T[T.record.str.contains("hippocampus_icv_ratio")].set_index(["claim_id", "key"]).d
    P = pd.concat([V.rename("vol"), R.rename("ratio")], axis=1, join="inner")
    M = np.array([[int((P.vol & P.ratio).sum()), int((P.vol & ~P.ratio).sum())], [int((~P.vol & P.ratio).sum()), int((~P.vol & ~P.ratio).sum())]])
    vmax = M.max()
    for i in range(2):
        for j in range(2):
            agree = i == j
            col = ps.tint(ps.TYPED if agree else ps.G1, 1 - (0.85 if agree else 0.75) * (M[i, j] / vmax) ** 0.5)
            ax.add_patch(Rectangle((j, i), 1, 1, fc=col, ec=ps.WHITE, lw=1.2))
            ax.text(j + 0.5, i + 0.5, str(M[i, j]), ha="center", va="center", fontsize=7.0,
                    color=ps.WHITE if (agree and M[i, j] / vmax > 0.35) else ps.INK, fontweight="normal" if agree else "bold")
    ax.set_xlim(0, 2)
    ax.set_ylim(2, 0)
    ax.set_xticks([0.5, 1.5])
    ax.set_xticklabels(["supported", "not\nsupported"], linespacing=1.0)
    ax.set_yticks([0.5, 1.5])
    ax.set_yticklabels(["supported", "not\nsupported"], linespacing=1.0)
    ax.tick_params(length=0, pad=2)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.xaxis.set_label_position("top")
    ax.xaxis.tick_top()
    ax.set_xlabel("Volume ÷ brain-mask volume", labelpad=3)
    ax.set_ylabel("Raw hippocampal volume")
    SD.add("e", pd.DataFrame(M, index=["volume: supported", "volume: not supported"], columns=["ratio: supported", "ratio: not supported"]).reset_index())
    return len(P), P.index.get_level_values(0).nunique()


def main():
    F = ps.Fig(122.0)
    F.label("a", 0, 0.5, "Six positive controls")
    kd, kf = panel_a(F.ax(52.0, 9.0, 30.0, 26.0))
    F.text(52.0, 45.5, f"{kd}/6 discovered; {kf}/6 discovered when the stated direction is flipped", fontsize=5.8)
    F.label("b", 114.0, 0.5, "Permutation null: outcomes shuffled within block")
    k, n = panel_b(F.ax(128.0, 9.0, 50.0, 14.0))
    F.text(128.0, 30.5, f"{k} of {n} permutations gave one false discovery each;\nno reversal in any permutation", fontsize=5.8, linespacing=1.1)
    F.label("d", 114.0, 40.5, "Excluding contested claims")
    panel_d(F.ax(148.0, 46.0, 22.0, 8.0))
    F.label("c", 0, 56.0, "Where claims replicate (descriptive)")
    panel_c(F.ax(52.0, 62.0, 30.0, 50.0))
    F.label("e", 114.0, 66.0, "Hippocampal atrophy, two readings of the same claim")
    npair, ncl = panel_e(F.ax(138.0, 81.0, 26.0, 22.0))
    F.text(126.0, 106.5, f"{npair} matched pairs of readings from {ncl} claims", fontsize=5.8)
    SD.save()
    ps.save(F, "ED9")
    print("pairs", npair, "claims", ncl, "| controls", kd, kf, "| N2", k, n)


if __name__ == "__main__":
    main()
