#!/usr/bin/env python3
"""Fig 5 | The verdict on a published claim depends on how the sentence is mapped onto data (2026-12-13 panel map:
a schematic, b claims supported, c effect and evidence, d curated record vs model draft, e fidelity of the tested readings,
f discordant readings, g one outcome read three ways). The health-survey panel is Extended Data Fig. 9; claims by exposure
family are in Extended Data Fig. 8c.
2026-12-17 (NMI round): c = the original analyses reconstructed from the full texts (the effect-and-evidence scatter moved to
Supplementary Fig. 6f, make_supp6.py); b intervals = cluster bootstrap over papers, as in the text.  Aggregates only:
  experiments/4_published_claims/imaging_audit/results/audit_sv: CONF_confirmed_{claims,readings,tests,summary}, CONF_raw_claims.csv
  experiments/4_published_claims/imaging_audit/fidelity/results/FC_figure_aggregates.csv (panel e; written by experiments/4_published_claims/imaging_audit/scripts/audit/fc_figure_aggregates.py)
  experiments/4_published_claims/full_text_analyses/results/retest_original_claims.csv + gold_claims.csv (panel c; written by experiments/4_published_claims/full_text_analyses/scripts/retest_original.py and
      analyze_gold.py) and experiments/4_published_claims/imaging_audit/lit/t_claim_readings.jsonl (spec keys of the readings)
  paper/supplementary/ST6_readings.csv (reading records, for the instrument example)
  experiments/4_published_claims/imaging_audit/scripts/audit/analyze_audit.py (features(): exposure / outcome family of each claim; cluster_boot())
-> Fig5.pdf / .svg / .tiff / .png and source_data/Fig5.xlsx"""
import json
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
import schem  # noqa: E402
from analyze_audit import SEED, cluster_boot, features  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

A = F3 / os.environ.get("FIG3_AUDIT_SUBDIR", "results/audit_sv")  # 12-12 NOTE S-V2d: corrected audit primary; "results/audit" = frozen
FT = ps.P3 / "experiments/4_published_claims/full_text_analyses/results"                                       # 12-17: original analyses from the full texts (panel c)
SD = ps.Source("Fig5")
NAMES = {"ADNI": "ADNI", "SCAN": "SCAN", "HABS_HD": "HABS-HD", "MCSA": "MCSA", "A4LEARN": "A4/LEARN", "POINTER": "POINTER",
         "HABS": "HABS", "ADNI_DOD": "ADNI-DOD", "OASIS": "OASIS-3", "AIBL": "AIBL", "HABS_MK": "HABS (MK-6240)"}
EXTERNAL = {"OASIS", "AIBL", "HABS_MK"}


def cohort_grid():
    # Blocks are labelled cohort | amy:<tracer> | tau:<tracer> | fdg according to the modalities a reading needs. For the grid we use the
    # SINGLE-modality blocks only (people with different tracers are disjoint) and show, per cohort and tracer family, the largest
    # analysis sample of each tracer's block, summed over tracers. (Summing all blocks would count the same people several times.)
    T = pd.read_csv(A / "CONF_confirmed_tests.csv", usecols=["chunk", "cohort", "n_sample"])
    T = T[T.chunk.str.count(r"\|") == 1].copy()
    T["family"] = T.chunk.str.split("|").str[1].str.split(":").str[0]
    c = T.groupby(["cohort", "chunk", "family"]).n_sample.max().reset_index()
    g = c.groupby(["cohort", "family"]).n_sample.sum().unstack(fill_value=0).reindex(columns=["amy", "tau", "fdg"], fill_value=0)
    order = ["ADNI", "SCAN", "HABS_HD", "MCSA", "A4LEARN", "POINTER", "HABS", "ADNI_DOD", "OASIS", "AIBL", "HABS_MK"]
    g = g.reindex(order).fillna(0).reset_index()
    g["external"] = g.cohort.isin(EXTERNAL)
    g["cohort"] = g.cohort.map(NAMES)
    SD.add("a", g)
    return g


def panel_b(ax, C):
    """12-17: 95% intervals by the text's bootstrap over papers (analyze_audit.cluster_boot: claims resampled by PMID, 2,000
    resamples, percentile interval), one fresh generator with the audit's seed per bar. 'All' must reproduce the interval of
    the audit summary (56.9-70.7%, cited in the Results); it was a Clopper-Pearson interval over claims before."""
    sets = [("All", C), ("Random", C[C.set == "L_random"]), ("Enriched", C[C.set == "L_enriched"]), ("Fresh", C[C.set == "F"])]
    ref = re.search(r"E1 discovered \d+/\d+ .*cluster-bootstrap ([\d.]+), ([\d.]+)\]", (A / "CONF_confirmed_summary.txt").read_text())
    rows = []
    for i, (lab, d) in enumerate(sets):
        k, n = int(d.disc.sum()), len(d)
        lo, hi = cluster_boot(d.disc, d.pmid.astype(str), np.random.default_rng(SEED))
        if lab == "All":
            assert (round(lo, 3), round(hi, 3)) == (float(ref.group(1)), float(ref.group(2))), (lo, hi, ref.groups())
        ps.pt(ax, i, k / n, lo, hi, c=ps.TYPED, ms=4.2 if i == 0 else 3.6)
        ax.text(i, hi + 0.03, f"{k}/{n}", ha="center", va="bottom", fontsize=5.6)
        rows.append(dict(set=lab.replace("\n", " "), supported=k, n=n, papers=d.pmid.nunique(), share=k / n, lo=lo, hi=hi,
                         interval="95% percentile interval, bootstrap over papers (2,000 resamples, seed 20261117)"))
    ax.axvline(0.5, color=ps.G4, lw=0.5)
    ps.cats(ax, [s[0] for s in sets], pad=0.6)
    ps.unit(ax)
    ax.set_xlabel("Literature sample")
    ax.set_ylabel("Claims supported (e-BH, q = 0.10)")
    SD.add("b", pd.DataFrame(rows))


ROWS_C = [("match", "A reading matches the reconstructed specification", "a reading matches a reconstructed specification"),
          ("adjustment", "only in the adjustment set",
           "no exact match; a reading differs from a reconstructed specification only in the adjustment set"),
          ("other", "in other elements", "no exact match; every reading differs in other elements")]


def reconstructed():
    """12-17 (S1): the audited claims whose original analysis - coded from the full text by two raters, adjudicated, and
    translated by two models into at least one common executable specification - could be re-tested in eligible non-source
    blocks (experiments/4_published_claims/full_text_analyses/results/retest_original_claims.csv: audit verdict 'disc', re-test verdict 'disc_orig_ebh' from e-BH over
    all audited claims with the reconstructed e-values in place). Row of a claim: a reading equals a reconstructed
    specification (orig_in_readings, rechecked here on the spec keys); otherwise a reading equals one in every element but the
    adjustment set; otherwise other elements differ. Specifications: gold_claims.csv (orig_keys); readings:
    experiments/4_published_claims/imaging_audit/lit/t_claim_readings.jsonl (spec_key of every reading). Claim- and reading-level files only."""
    r = pd.read_csv(FT / "retest_original_claims.csv")
    t = r[r.orig_testable & r.disc.notna()].copy()
    t["same"] = t.disc.astype(bool) == t.disc_orig_ebh.astype(bool)
    orig = pd.read_csv(FT / "gold_claims.csv").set_index("claim_id").orig_keys.map(json.loads)
    reads = {}
    for line in open(F3 / "lit/t_claim_readings.jsonl"):
        d = json.loads(line)
        reads[d["claim_id"]] = {x["spec_key"] for x in d["readings"] if "spec_key" in x}

    def no_adjust(s):
        k = json.loads(s)
        k.pop("adjust")
        return json.dumps(k, sort_keys=True)

    def row(cid, exact):
        o, rd = set(orig[cid]), reads[cid]
        assert bool(o & rd) == bool(exact), cid
        if exact:
            return "match"
        return "adjustment" if {no_adjust(s) for s in o} & {no_adjust(s) for s in rd} else "other"

    t["row"] = [row(c, e) for c, e in zip(t.claim_id, t.orig_in_readings)]
    tab = pd.crosstab(t.row, t.same).reindex(index=[k for k, _, _ in ROWS_C], columns=[True, False], fill_value=0)
    # Results text and Supplementary Table 10: 18 (17 same verdict), 7 (5), 6 (4); 26 of 31 the same
    assert tab.values.tolist() == [[17, 1], [5, 2], [4, 2]], tab
    return t, tab


def panel_c(F, x0, y0, w, h):
    """12-17: the verdict under the original analysis reconstructed from the full text, against the audit verdict, by whether
    a reading of the claim matched that analysis. One bar per row, length = claims (u mm per claim); same verdict cobalt,
    different verdict red family (the disagreement tone of panels d and g)."""
    t, tab = reconstructed()
    a = F.canvas(x0, y0, w, h)

    def Y(y):                                   # top-down mm inside the canvas -> canvas coordinates
        return h - y
    u, bh = 3.0, 3.3
    same_c, diff_c = ps.TYPED, ps.tint(ps.BAD_C, 0.35)
    ks, kd = int(tab[True].sum()), int(tab[False].sum())
    # key, with the totals
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath
    fp = FontProperties(family="Nimbus Sans", size=5.6)
    cx = 0.0
    for col, lab in ((same_c, f"same verdict as the audit ({ks} claims)"), (diff_c, f"different verdict ({kd})")):
        a.add_patch(Rectangle((cx, Y(2.6 + 1.1)), 2.2, 2.2, fc=col, ec="none"))
        a.text(cx + 3.0, Y(2.6), lab, fontsize=5.6, ha="left", va="center")
        cx += 3.0 + TextPath((0, 0), lab, prop=fp).get_extents().width * 0.3528 + 3.2
    # rows: label above the bar
    top = {"match": 6.4, "adjustment": 18.9, "other": 26.6}
    a.text(0, Y(15.8), "No exact match: the closest reading differs", fontsize=5.6, fontweight="bold", ha="left", va="top")
    rows, right = [], {}
    for key, lab, src in ROWS_C:
        s_, d_ = int(tab.loc[key, True]), int(tab.loc[key, False])
        n_ = s_ + d_
        y = top[key]
        a.text(0, Y(y), f"{lab} ({n_} claims)", fontsize=5.6, ha="left", va="top")
        right[key] = max(n_ * u, TextPath((0, 0), f"{lab} ({n_} claims)", prop=fp).get_extents().width * 0.3528)
        yb = y + 2.6
        a.add_patch(Rectangle((0, Y(yb + bh)), s_ * u, bh, fc=same_c, ec="none"))
        a.add_patch(Rectangle((s_ * u, Y(yb + bh)), d_ * u, bh, fc=diff_c, ec=ps.WHITE, lw=0.6))
        a.text(s_ * u / 2, Y(yb + bh / 2), str(s_), fontsize=5.8, fontweight="bold", color=ps.WHITE, ha="center", va="center")
        a.text(s_ * u + d_ * u / 2, Y(yb + bh / 2), str(d_), fontsize=5.8, fontweight="bold", color=ps.INK, ha="center", va="center")
        rows.append(dict(readings_of_the_claim=src, same_verdict=s_, different_verdict=d_, claims=n_))
    # the key reading: same verdict without an exact match
    m = tab.loc[["adjustment", "other"]]
    k9, n13 = int(m[True].sum()), int(m.values.sum())
    y1, y2 = top["adjustment"] + 0.2, top["other"] + 2.6 + bh       # the two rows, labels and bars
    xb = max(right["adjustment"], right["other"]) + 2.0
    a.plot([xb, xb + 0.9, xb + 0.9, xb], [Y(y1), Y(y1), Y(y2), Y(y2)], color=ps.INK2, lw=0.6, solid_joinstyle="miter")
    yc = (y1 + y2) / 2
    a.text(xb + 2.4, Y(yc - 2.3), f"{k9} of {n13}", fontsize=6.4, fontweight="bold", color=ps.COB_DEEP, ha="left", va="center")
    a.text(xb + 2.4, Y(yc + 1.4), "same verdict,\ndifferent analysis", fontsize=5.6, ha="left", va="center", linespacing=1.05)
    rows.append(dict(readings_of_the_claim="all re-tested claims", same_verdict=ks, different_verdict=kd, claims=ks + kd))
    SD.add("c", pd.DataFrame(rows))
    per = t[["claim_id", "row", "disc", "disc_orig_ebh", "same"]].rename(columns=dict(
        row="readings_of_the_claim", disc="audit_supported", disc_orig_ebh="reconstructed_analysis_supported", same="same_verdict"))
    per["readings_of_the_claim"] = per.readings_of_the_claim.map({k: s for k, _, s in ROWS_C})
    SD.add("c_claims", per.reset_index(drop=True))
    return ks + kd


def panel_d(ax, C, W):
    """Verdicts from the curated records against verdicts from the model's drafts alone."""
    J = C[["claim_id", "disc"]].merge(W[["claim_id", "disc"]], on="claim_id", how="left", suffixes=("_conf", "_raw"))
    cols = [("supported", J.disc_raw.eq(True)), ("not\nsupported", J.disc_raw.eq(False)), ("not\ntestable", J.disc_raw.isna())]
    rws = [("supported", J.disc_conf.eq(True)), ("not\nsupported", J.disc_conf.eq(False))]
    M = np.array([[int((r & c).sum()) for _, c in cols] for _, r in rws])
    vmax = M.max()
    for i in range(2):
        for j in range(3):
            agree = (i == j)
            # v11 (R2): agreement cobalt, disagreement salmon (red family), no compilable draft = residual neutral
            shade = ps.tint(ps.TYPED, 1 - 0.85 * (M[i, j] / vmax) ** 0.5) if agree else (ps.tint(ps.BAD_C, 0.35) if j < 2 else ps.RESID)
            ax.add_patch(Rectangle((j, i), 1, 1, fc=shade, ec=ps.WHITE, lw=1.2))
            ax.text(j + 0.5, i + 0.5, str(M[i, j]), ha="center", va="center", fontsize=7.0,
                    color=ps.WHITE if (agree and M[i, j] / vmax > 0.35) else ps.INK, fontweight="bold" if not agree and j < 2 else "normal")
    ax.set_xlim(0, 3)
    ax.set_ylim(2, 0)
    ax.set_xticks([0.5, 1.5, 2.5])
    ax.set_xticklabels([c[0] for c in cols], linespacing=1.0)
    ax.set_yticks([0.5, 1.5])
    ax.set_yticklabels([r[0] for r in rws], linespacing=1.0)
    ax.tick_params(length=0, pad=2)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.xaxis.set_label_position("top")
    ax.xaxis.tick_top()
    ax.set_xlabel("Model draft, uncurated", labelpad=3)
    ax.set_ylabel("Curated record")
    SD.add("d", pd.DataFrame(M, index=[r[0].replace("\n", " ") for r in rws], columns=[c[0].replace("\n", " ") for c in cols]).reset_index())


FCA = F3 / "fidelity/results/FC_figure_aggregates.csv"     # written by experiments/4_published_claims/imaging_audit/scripts/audit/fc_figure_aggregates.py
FID_C = {"change the claim": ps.SALMON, "keep the claim": ps.TYPED, "cannot judge": ps.RESID}   # R2: differs salmon, agrees cobalt


def panel_e(F, x0, y0):
    """Fidelity of the tested readings, judged by two authors (consensus): share that keep or change the claim, the change
    each rater named most often, and claims supported by the fidelity of their tested readings."""
    A_ = pd.read_csv(FCA)
    rd = A_[A_.block == "readings"].set_index("item")
    n = int(rd.n.iloc[0])
    # ---- one stacked bar: the tested readings
    ax = F.ax(x0 + 3.0, y0 + 3.2, 43.0, 5.0)
    left = 0.0
    for item in ("change the claim", "keep the claim", "cannot judge"):
        k = int(rd.k[item])
        ax.barh(0, k / n, left=left, height=1.0, color=FID_C[item], lw=0)
        if item == "change the claim":
            ax.text(left + k / n / 2, 0, f"{item}  {k}", ha="center", va="center", fontsize=5.8, color=ps.INK, fontweight="bold")
        elif item == "keep the claim":
            ax.text(left + k / n / 2, 0, str(k), ha="center", va="center", fontsize=5.8, color=ps.WHITE, fontweight="bold")
            ax.text(1.02, 0.22, "keep the claim", ha="left", va="center", fontsize=5.4, color=ps.TYPED, fontweight="bold")
        else:
            ax.text(1.02, -0.26, f"{k} cannot be judged", ha="left", va="center", fontsize=5.0, color=ps.G1)
        left += k / n
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.5, 0.5)
    ax.set_axis_off()
    F.text(x0 + 3.0, y0, f"{n} tested readings", fontsize=5.8)
    F.text(x0 + 46.0, y0, "two raters, consensus", fontsize=5.4, ha="right", color=ps.INK2)
    # ---- what changed (each rater names one change per reading)
    ch = A_[A_.block == "change"]
    nC = int(ch.n.iloc[0])
    piv = ch.pivot(index="item", columns="rater", values="k").fillna(0)
    piv = piv.drop(index=[i for i in ("other", "none named") if i in piv.index])
    piv["mean"] = piv.mean(axis=1)
    top = piv.sort_values("mean", ascending=False).head(4)
    labs = {"measure": "Measure", "population": "Population", "threshold read as continuous": "Threshold",
            "specificity dropped": "Specificity", "comparison dropped": "Comparison"}
    ax2 = F.ax(x0 + 15.0, y0 + 13.5, 15.0, 17.0)
    for i, (item, r) in enumerate(top.iterrows()):
        ax2.barh(i, r["mean"] / nC, height=0.58, color=ps.SALMON, lw=0)
        ax2.plot([r["rater 1"] / nC, r["rater 2"] / nC], [i, i], color=ps.RED_DK, lw=0.6, zorder=3)
        ax2.plot([r["rater 1"] / nC, r["rater 2"] / nC], [i, i], "o", ms=2.2, mfc=ps.WHITE, mec=ps.RED_DK, mew=0.6, zorder=4)
    ps.cats(ax2, [labs.get(i, i.capitalize()) for i in top.index], axis="y", pad=0.65, fontsize=5.6, linespacing=0.95)
    ax2.set_xlim(0, 0.4)
    ax2.set_xticks([0, 0.2, 0.4])
    ax2.set_xticklabels(["0", "0.2", "0.4"])
    ax2.set_xlabel("Changed readings", labelpad=1.5)
    F.text(x0 + 22.5, y0 + 10.2, "What changed", fontsize=5.8, ha="center", fontweight="bold")
    # ---- claims supported, by the fidelity of their tested readings
    cl = A_[A_.block == "claims"].set_index("item")
    grp = [("all tested readings keep the claim", "All keep", ps.TYPED), ("some keep it, some change it", "Mixed", ps.tint(ps.SALMON, 0.5)),
           ("all tested readings change the claim", "All change", ps.SALMON)]
    ax3 = F.ax(x0 + 44.5, y0 + 13.5, 13.5, 17.0)
    for i, (item, lab, col) in enumerate(grp):
        k, m = int(cl.k[item]), int(cl.n[item])
        lo, hi = ps.cp(k, m)
        ps.pt(ax3, k / m, i, lo, hi, c=ps.TYPED, horiz=True, bar=col)
        ax3.text(1.06, i, f"{k}/{m}", va="center", ha="left", fontsize=5.4, transform=ax3.get_yaxis_transform())
    ps.cats(ax3, [g[1] for g in grp], axis="y", pad=0.65, fontsize=5.6)
    ps.unit(ax3, "x", lim=(0, 1.0))
    ax3.set_xlabel("Claims supported", labelpad=1.5)
    F.text(x0 + 51.0, y0 + 10.2, "Readings of a claim", fontsize=5.8, ha="center", fontweight="bold")
    SD.add("e", A_.assign(share=A_.k / A_.n))


def panel_f(ax):
    summ = (A / "CONF_confirmed_summary.txt").read_text()
    m = re.search(r"E2 discordant (\d+)/(\d+) = ([\d.]+)", summ)
    exp = re.findall(r"rho ([\d.]+)\): ([\d.]+) \[([\d.]+), ([\d.]+)\]; excess ([+\-\d.]+); P\(sim >= obs\) ([\d.]+)", summ)
    exp = sorted(exp, key=lambda e: float(e[0]))
    kd, nd = int(m.group(1)), int(m.group(2))
    lo, hi = ps.cp(kd, nd)
    ps.pt(ax, kd / nd, 0, lo, hi, c=ps.TYPED, horiz=True, ms=4.2)
    ax.text(hi + 0.012, 0, f"{kd}/{nd}", va="center", ha="left", fontsize=5.6)
    rows = [dict(row="observed", share=kd / nd, lo=lo, hi=hi, P=np.nan)]
    labs = ["Observed"]
    for j, (rho, mu, l2, h2, ex, p) in enumerate(exp, 1):
        ps.pt(ax, float(mu), j, float(l2), float(h2), c=ps.G1, filled=False, horiz=True)
        ptxt = "P < 0.002" if float(p) == 0 else f"P = {float(p):.3f}"
        ax.text(float(h2) + 0.012, j, ptxt, va="center", ha="left", fontsize=5.6)
        labs.append(f"Expected, ρ = {rho}")
        rows.append(dict(row=f"expected, rho {rho}", share=float(mu), lo=float(l2), hi=float(h2), P=ptxt))
    ps.cats(ax, labs, axis="y", pad=0.6)
    ax.set_xlim(0, 0.34)
    ps.zero(ax, "x")
    ps.grid(ax, "x")
    ax.set_xticks([0, 0.1, 0.2, 0.3])
    ax.set_xlabel("Claims with discordant readings")
    SD.add("f", pd.DataFrame(rows))


def panel_g(ax):
    """12-15: two readings of 'cognitive decline' tested on the same people (CDR-SB slope against MMSE slope), the 60 pairs of
    readings that differ only in this choice; counts from experiments/4_published_claims/imaging_audit/results/audit_sv/CB_measure_pairs_same_people.csv
    (the earlier version showed supported shares among discordant claims, which the text did not use)."""
    K = pd.read_csv(A / "CB_measure_pairs_same_people.csv").set_index("item").k
    M = np.array([[int(K["same people: both supported"]), int(K["same people: CDR-SB only"])],
                  [int(K["same people: MMSE only"]), int(K["same people: neither"])]])
    vmax = M.max()
    for i in range(2):
        for j in range(2):
            agree = (i == j)
            shade = ps.tint(ps.TYPED, 1 - 0.85 * (M[i, j] / vmax) ** 0.5) if agree else ps.tint(ps.BAD_C, 0.35)
            ax.add_patch(Rectangle((j, i), 1, 1, fc=shade, ec=ps.WHITE, lw=1.2))
            ax.text(j + 0.5, i + 0.5, str(M[i, j]), ha="center", va="center", fontsize=7.0,
                    color=ps.WHITE if (agree and M[i, j] / vmax > 0.35) else ps.INK, fontweight="normal" if agree else "bold")
    ax.set_xlim(0, 2)
    ax.set_ylim(2, 0)
    ax.set_xticks([0.5, 1.5])
    ax.set_xticklabels(["supported", "not\nsupported"], linespacing=1.0)
    ax.set_yticks([0.5, 1.5])
    ax.set_yticklabels(["supported", "not\nsupported"], linespacing=1.0)
    ax.tick_params(length=0, pad=2)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.xaxis.set_label_position("top")
    ax.xaxis.tick_top()
    ax.set_xlabel("MMSE slope", labelpad=3)
    ax.set_ylabel("CDR-SB slope")
    SD.add("g", pd.DataFrame(M, index=["CDR-SB supported", "CDR-SB not supported"],
                             columns=["MMSE supported", "MMSE not supported"]).reset_index())


def main():
    C = pd.read_csv(A / "CONF_confirmed_claims.csv").merge(features(), on="claim_id")
    Wr = pd.read_csv(A / "CONF_raw_claims.csv")
    F = ps.Fig(155.0)
    F.label("a", 0, 0.5, "The audit: every reading of a claim, outside its source cohorts",
            sub="Evidence is multiplied across independent blocks of people; the weakest reading of a claim decides its verdict.")
    F.dy = 6.5
    schem.fig4a(F.canvas(3.0, 2.0, 176.5, 50.0), cohort_grid(), 176.5, 50.0)
    # 2026-12-17 night: panels re-lettered in the order in which the Results cite them (the full-text panel is cited last):
    # b support, c curation (was d), d fidelity (was e); e discordant readings (was f), f two scales (was g), g full texts (was c).
    # The panel functions keep their old names (panel_c = full texts, panel_d = curation, ...); Source Data sheets are renamed below.
    y0, h = 59.5, 36.0
    F.label("b", 0, y0 - 5.0, "Support across the tested readings")
    panel_b(F.ax(11.0, y0, 39.0, h), C)
    F.label("c", 56.0, y0 - 5.0, "What curation of the record changes")
    panel_d(F.ax(70.5, y0 + 10.0, 34.5, 19.0), C, Wr)
    F.label("d", 112.5, y0 - 5.0, "Most tested readings change the claim")
    panel_e(F, 112.5, y0)
    y0 = 112.0
    F.label("e", 0, y0 - 5.0, "The verdict depends on the reading")
    panel_f(F.ax(26.0, y0 + 2.0, 24.0, 21.0))
    F.text(26.0, y0 + 30.5, "ρ, assumed correlation between\nreadings; expected from power alone", fontsize=5.4, linespacing=1.1)
    F.label("f", 68.0, y0 - 5.0, "'Cognitive decline', read two ways")
    panel_g(F.ax(88.0, y0 + 8.0, 24.0, 15.0))
    F.text(68.0, y0 + 29.0, "60 pairs of readings, same people", fontsize=5.4)
    n_c = panel_c(F, 122.4, y0 + 2.0, 57.0, 36.0)
    F.label("g", 118.0, y0 - 5.0, "The same verdict, not always the same analysis",
            sub=f"{n_c} claims re-tested under the analysis coded from the full text")
    ren = {"a": "a", "b": "b", "d": "c", "e": "d", "f": "e", "g": "f", "c": "g", "c_claims": "g_claims"}
    assert set(SD.sheets) == set(ren), sorted(SD.sheets)
    SD.sheets = {ren[k]: SD.sheets[k] for k in ("a", "b", "d", "e", "f", "g", "c", "c_claims")}
    SD.save()
    ps.save(F, "Fig5")


if __name__ == "__main__":
    main()
