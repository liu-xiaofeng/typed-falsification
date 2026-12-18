#!/usr/bin/env python3
"""Supplementary Fig. 5 | Cohort eligibility and harmonization in the imaging audit.

experiments/4_published_claims/imaging_audit/lit/t_claims_sources.csv              source cohorts named by each claim's paper (public text)
  experiments/4_published_claims/imaging_audit/results/eligibility_D_readings.csv    reading x block eligibility on the discovery-role tables (counts only)
  experiments/4_published_claims/imaging_audit/results/eligibility_D_summary.txt     reasons why a reading x block is not eligible
  experiments/4_published_claims/imaging_audit/results/availability_D_matrix.csv     people with each measure, by cohort
  experiments/4_published_claims/imaging_audit/results/amyloid_cutoffs_D.txt         mixture-model and frozen amyloid-positivity cut-offs by tracer
  experiments/4_published_claims/imaging_audit/results/validate_adni_rebuild.txt     rebuilt ADNI table vs the original table (per-variable r / agreement)
Logic of panels a-d follows experiments/4_published_claims/imaging_audit/scripts/make_fig3a.py.
Output: SuppFig5.pdf / .svg / .tiff / .png and source_data/SuppFig5.xlsx."""
import ast
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import paperstyle as ps  # noqa: E402

ps.apply()

F3 = ps.P3 / "experiments/4_published_claims/imaging_audit"
CB, CP = ps.tones(ps.TYPED)["body"], ps.tint(ps.TYPED, 0.62)   # v9: eligible for a typed test / partly eligible
# v9.1 (2026-12-02, rules R1-R3): no grey data bars or tiles. Tracers keep their hue (amyloid amber, tau violet, FDG sky); the
# other measures, which make the typed tests possible, take the cobalt ramp instead of slate. Source cohorts (excluded) = amber.
TR = dict(ps.TRACER)                                           # v11 (R6): amyloid sky, tau slate, FDG mint, other grey
SD = ps.Source("SuppFig5")
COH = ["ADNI", "SCAN", "HABS_HD", "MCSA", "A4LEARN", "POINTER", "HABS", "ADNI_DOD"]
NAME = {"ADNI": "ADNI", "SCAN": "SCAN", "HABS_HD": "HABS-HD", "MCSA": "MCSA", "A4LEARN": "A4/LEARN", "POINTER": "POINTER",
        "HABS": "HABS", "ADNI_DOD": "ADNI-DOD"}
MEAS = [("Amyloid\nPET", "amyloid_cortical_composite_suvr"), ("Tau\nPET", "tau_temporal_metaroi_suvr"), ("FDG\nPET", "fdg_metaroi_suvr"),
        ("Hippo-\ncampus", "hippocampus_volume_mm3"), ("Diag-\nnosis", "diagnosis"), ("MMSE", "mmse"), ("CDR-SB", "cdr_sb"),
        ("ADAS-\nCog 13", "adas_cog13"), ("CDR-SB\nslope", "cdr_sb_slope_per_year"), ("MMSE\nslope", "mmse_slope_per_year"),
        ("Progres-\nsion", "progressed_to_worse_diagnosis"), ("APOE\nε4", "apoe4_carrier")]


def panel_a(ax, S):
    cat = np.select([S.rule.str.startswith("no full text, unnamed"), S.source_cohorts.str.contains("ADNI"), S.source_cohorts != ""],
                    ["ADNI assumed (no full text, cohort unnamed)", "ADNI named in the paper", "another of our cohorts"],
                    "none of our cohorts")
    order = [("ADNI named in the paper", ps.NAVY), ("ADNI assumed (no full text, cohort unnamed)", ps.tint(ps.NAVY, 0.5)),   # v12:
             ("another of our cohorts", ps.MINT), ("none of our cohorts", ps.RESID)]                                         # sources
    left, rows = 0, []
    for lab, col in order:
        k = int((cat == lab).sum())
        ax.barh(0, k, left=left, height=0.7, color=col, edgecolor=ps.WHITE, lw=0.6)
        ax.text(left + k / 2, 0, str(k), ha="center", va="center", fontsize=5.8, color=ps.WHITE if col == ps.NAVY else ps.INK)
        rows.append(dict(source=lab, claims=k))
        left += k
    ax.set_xlim(0, len(S))
    ax.set_ylim(-0.5, 0.5)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xticks([0, 50, 100, 150, 200, 250])
    ax.set_xlabel(f"Curated claims (n = {len(S)}, {S.pmid.nunique()} papers)")
    SD.add("a", pd.DataFrame(rows))
    return [("box", c, l) for l, c in order]


def panel_b(ax, E, S):
    ok = E[E.eligible & ~E.source]
    per_claim = ok.groupby("claim_id").chunk.nunique().reindex(S.claim_id, fill_value=0)
    reads = E.groupby("claim_id").reading.nunique()
    tr = ok.groupby("claim_id").reading.nunique().reindex(reads.index, fill_value=0)
    allr = (tr == reads).reindex(S.claim_id, fill_value=False)
    labs = ["0", "1", "2", "3-4", "5-7", "≥ 8"]
    b = pd.cut(per_claim, bins=[-0.5, 0.5, 1.5, 2.5, 4.5, 7.5, 1000], labels=labs)
    full = [int(((b == l) & allr.values).sum()) for l in labs]
    part = [int(((b == l) & ~allr.values).sum()) for l in labs]
    x = np.arange(len(labs))
    ax.bar(x, full, width=0.7, color=CB, lw=0)                      # v9: the audit's typed tests are cobalt, as in Fig. 4
    ax.bar(x, part, bottom=full, width=0.7, color=CP, lw=0)
    for xi, f, p in zip(x, full, part):
        ax.text(xi, f + p + 1.5, str(f + p), ha="center", va="bottom", fontsize=5.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labs)
    ax.tick_params(axis="x", length=0, pad=2.5)
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 50, 100])
    ax.set_xlabel("Eligible blocks outside the source cohorts")
    ax.set_ylabel("Claims")
    SD.add("b", pd.DataFrame(dict(blocks=labs, every_reading_testable=full, some_readings_not_testable=part)))


def panel_c(ax, E, S):
    ok = E[E.eligible & ~E.source]
    pc = ok.groupby("cohort").claim_id.nunique().reindex(COH, fill_value=0)
    src = E[E.source].groupby("cohort").claim_id.nunique().reindex(COH, fill_value=0)
    for i, c in enumerate(COH):
        ax.barh(i, pc[c], height=0.62, color=CB, lw=0)
        ax.barh(i, src[c], left=pc[c], height=0.62, color=ps.tint(ps.NAVY, 0.55), lw=0)   # v12: source cohort (navy family)
        ax.text(pc[c] + src[c] + 4, i, f"{pc[c]}" + (f" + {src[c]}" if src[c] else ""), va="center", ha="left", fontsize=5.6)
    ps.cats(ax, [NAME[c] for c in COH], axis="y", pad=0.6)
    ax.set_xlim(0, 266)
    ax.set_xticks([0, 100, 200])
    ax.set_xlabel("Claims with an eligible reading")
    SD.add("c", pd.DataFrame(dict(cohort=[NAME[c] for c in COH], testable=pc.values, excluded_as_source=src.values)))


def panel_d(ax, A):
    A = A[A.family == "any"].set_index("cohort").reindex(COH)
    M = np.array([[A.loc[c, m] / A.loc[c, "people"] for _, m in MEAS] for c in COH], dtype=float)
    # v9: one ramp per measure family, in the tracer colours of Fig. 4a (amyloid amber, tau violet, FDG sky; others slate)
    fam = ["amyloid", "tau", "fdg"] + ["other"] * (len(MEAS) - 3)
    cm = {k: ps.ramp(c) for k, c in TR.items()}
    RGB = np.array([[cm[fam[j]](float(np.nan_to_num(M[i, j]))) for j in range(len(MEAS))] for i in range(len(COH))])
    ax.imshow(RGB, aspect="auto")
    for j in range(1, len(MEAS)):
        ax.axvline(j - 0.5, color=ps.WHITE, lw=0.8)
    for i in range(1, len(COH)):
        ax.axhline(i - 0.5, color=ps.WHITE, lw=0.8)
    for i in range(len(COH)):
        for j in range(len(MEAS)):
            v = M[i, j]
            s = "–" if not v > 0 else "<1" if v < 0.005 else f"{100 * v:.0f}"
            ax.text(j, i, s, ha="center", va="center", fontsize=5.6,
                    color=(ps.WHITE if ps.lum(RGB[i, j]) < 0.60 else ps.INK) if v > 0 else ps.G3)
    ax.set_xticks(range(len(MEAS)))
    ax.set_xticklabels([m for m, _ in MEAS], fontsize=5.4, linespacing=1.0)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(COH)))
    ax.set_yticklabels([f"{NAME[c]} ({int(A.loc[c, 'people']):,})" for c in COH])
    ax.tick_params(length=0, pad=2)
    for s in ax.spines.values():
        s.set_visible(False)
    out = pd.DataFrame(100 * M, columns=[m.replace("\n", " ").replace("- ", "") for m, _ in MEAS])
    out.insert(0, "people", [int(A.loc[c, "people"]) for c in COH])
    out.insert(0, "cohort", [NAME[c] for c in COH])
    SD.add("d", out)


def panel_e(ax):
    t = (F3 / "results/amyloid_cutoffs_D.txt").read_text()
    used = ast.literal_eval(re.search(r"cut-offs used: (\{.*\})", t)[1])
    names = {"AV45": "Florbetapir", "FBB": "Florbetaben", "PIB": "PiB", "NAV4694": "NAV4694", "HABS:PIB": "PiB (HABS)"}
    rows = []
    for line in t.splitlines():
        m = re.match(r"(\S+)\s+n\s+(\d+) cohorts .*GMM cut ([\d.]+);.*share >= cut-off: ([\d.]+)", line)
        if m and m[1] in used:
            rows.append(dict(tracer=names[m[1]], n=int(m[2]), mixture_cut=float(m[3]), used_cut=float(used[m[1]]), share_positive=float(m[4])))
    rows = sorted(rows, key=lambda r: -r["n"])
    for i, r in enumerate(rows):
        ax.plot([r["mixture_cut"], r["used_cut"]], [i, i], color=ps.G3, lw=0.6, zorder=1)
        ps.pt(ax, r["mixture_cut"], i, c=ps.TRACER["amyloid"], filled=False, horiz=True)
        ps.pt(ax, r["used_cut"], i, c=ps.TRACER["amyloid"], horiz=True)
        ax.text(1.08, i, f"{r['n']:,}", va="center", ha="left", fontsize=5.6, transform=ax.get_yaxis_transform())
    ps.cats(ax, [r["tracer"] for r in rows], axis="y", pad=0.6)
    ax.set_xlim(1.05, 1.27)
    ax.set_xticks([1.1, 1.2])
    ax.set_xlabel("Cut-off (SUVR)")
    ax.text(1.08, -0.75, "people", fontsize=5.6, ha="left", va="center", transform=ax.get_yaxis_transform())
    SD.add("e", pd.DataFrame(rows))


FAM = [("Amyloid PET, 9 measures", lambda v: v.startswith("amyloid_") and "tracer" not in v and "years" not in v),
       ("Tau PET, 9 measures", lambda v: v.startswith("tau_") and "years" not in v),
       ("FDG PET, 7 measures", lambda v: v.startswith("fdg_") and "years" not in v),
       ("MRI volumes, 3 measures", lambda v: v.startswith(("hippocampus", "brain_mask"))),
       ("Cognition, 4 scores", lambda v: v in ("mmse", "cdr_sb", "cdr_global", "adas_cog13")),
       ("Cognitive slopes, 3", lambda v: v.endswith("slope_per_year")),
       ("Age, education, APOE", lambda v: v in ("age", "education_years", "apoe4_count"))]


def panel_f(ax):
    rows = []
    for line in (F3 / "results/validate_adni_rebuild.txt").read_text().splitlines():
        m = re.match(r"(\S+)\s+non-missing new\s+(\d+) old\s+(\d+) both\s+(\d+) \| r ([\d.]+)", line)
        if m:
            rows.append(dict(variable=m[1], n_both=int(m[4]), r=float(m[5])))
    V = pd.DataFrame(rows)
    out = []
    for i, (lab, f) in enumerate(FAM):
        g = V[V.variable.map(f)]
        x = np.sort(g.r.to_numpy())
        off = (np.arange(len(x)) - (len(x) - 1) / 2) * 0.09
        col = TR[("amyloid", "tau", "fdg")[i]] if i < 3 else ps.shade(TR["other"], 0.35)
        ax.plot(x, i + off, "o", ms=3.0, mfc=col, mec=ps.WHITE, mew=0.25, zorder=3)
        ax.text(1.0035, i, f"{g.n_both.min():,}–{g.n_both.max():,}" if g.n_both.min() != g.n_both.max() else f"{g.n_both.min():,}",
                va="center", ha="left", fontsize=5.6)
        out.append(g.assign(family=lab))
    ps.cats(ax, [f[0] for f in FAM], axis="y", pad=0.7)
    ax.set_xlim(0.925, 1.002)
    ax.set_xticks([0.94, 0.96, 0.98, 1.0])
    ax.set_xticklabels(["0.94", "0.96", "0.98", "1"])
    ax.set_xlabel("Correlation, rebuilt vs original ADNI table")
    ax.text(1.0035, -0.8, "people in both", fontsize=5.6, ha="left", va="center")
    SD.add("f", pd.concat(out)[["family", "variable", "n_both", "r"]])


def panel_g(ax):
    t = (F3 / "results/eligibility_D_summary.txt").read_text()
    why = ast.literal_eval(re.search(r"why not eligible \(reading x chunk, non-source\): (\[.*\])", t)[1])
    nice = {"n<30": "Fewer than 30 people", "y constant": "Outcome constant", "outcome class <10": "Outcome class < 10 people",
            "m constant": "Modifier constant", "x0 constant": "Exposure constant", "modifier group <10": "Modifier group < 10 people"}
    tot = sum(v for _, v in why)
    for i, (k, v) in enumerate(why):
        ax.barh(i, v / tot, height=0.62, color=ps.MINT, lw=0)            # v12: data absent in the block (mint, as in Fig. 4a)
        ax.text(v / tot + 0.02, i, f"{v:,}", va="center", ha="left", fontsize=5.6)
    ps.cats(ax, [nice.get(k, k) for k, _ in why], axis="y", pad=0.6)
    ax.set_xlim(0, 1.0)
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_xticklabels(["0", "50", "100"])
    ax.set_xlabel("Ineligible reading × block pairs (%)")
    SD.add("g", pd.DataFrame([dict(reason=nice.get(k, k), pairs=v, share=v / tot) for k, v in why]))


def main():
    S = pd.read_csv(F3 / "lit/t_claims_sources.csv", dtype=str).fillna("")
    E = pd.read_csv(F3 / "results/eligibility_D_readings.csv", usecols=["claim_id", "reading", "chunk", "cohort", "source", "eligible"])
    # 2026-12-13 (number audit): the ten paper-cohort pairs confirmed by adjudication (NOTE S-V2d) are source cohorts, as in
    # every reported analysis (same file as experiments/4_published_claims/imaging_audit/scripts/audit/make_sv_arms.py)
    import json
    conf = {(str(p), c) for p, c in json.load(open(ps.P3 / "experiments/3_record_checks/consistency_checks/results/VAL_S_confirmed_missed.json"))}
    for pm, coh in sorted(conf):
        for i in S.index[S.pmid == pm]:
            cur = [c for c in S.at[i, "source_cohorts"].split(";") if c]
            if coh not in cur:
                S.at[i, "source_cohorts"] = ";".join(cur + [coh])
    pm_of = S.set_index("claim_id").pmid
    hit = [(pm_of.get(c), k) in conf for c, k in zip(E.claim_id, E.cohort)]
    E["source"] = E.source.astype(bool) | pd.Series(hit, index=E.index)
    A = pd.read_csv(F3 / "results/availability_D_matrix.csv")
    F = ps.Fig(155.5)
    # row 1
    F.label("a", 0, 0.5, "Source cohorts of each claim's paper, identified or assumed")   # 12-17 NMI round
    key = panel_a(F.ax(3.0, 8.0, 68.0, 6.5), S)
    F.key(3.0, 25.5, key[:2], size=5.6, gap=2.4)
    F.key(3.0, 29.5, key[2:], size=5.6, gap=2.4)
    F.label("b", 80.0, 0.5, "Independent blocks per claim")
    panel_b(F.ax(91.0, 8.0, 34.0, 20.0), E, S)
    F.key(91.0, 6.2, [("box", CB, "every reading testable"), ("box", CP, "some not")], size=5.4, gap=2.0)
    F.label("c", 133.0, 0.5, "Claims each cohort can test")
    panel_c(F.ax(150.0, 8.0, 19.0, 20.0), E, S)
    # row 2
    y0 = 53.5                                     # 12-17 (NMI round): +2.5 mm for the population line under the title of d
    F.label("d", 0, y0 - 13.5, "People with each measure, by cohort (%)",
            sub="discovery-role participants of the eight internal cohorts (7,787 people), as in b, c, e and g; "
                "the audit used 4,052 other people (Table 1d)")
    panel_d(F.ax(27.0, y0, 108.0, 34.0), A)   # 2026-12-02 layout: wider, closes the gap to e
    F.label("e", 140.0, y0 - 13.5, "Amyloid cut-offs")
    F.key(144.0, y0 - 4.0, [("o_", ps.TRACER["amyloid"], "mixture model"), ("dot", ps.TRACER["amyloid"], "used")], size=5.4, gap=2.0)
    panel_e(F.ax(156.0, y0, 15.0, 30.0))
    # row 3
    y0 = 101.5                                    # 2026-12-02 layout: row f-g moved up; 12-17 +2.5 mm
    F.label("f", 0, y0 - 6.0, "Rebuilding the ADNI table from source files")
    panel_f(F.ax(34.0, y0, 64.0, 42.0))   # 2026-12-02 layout: wider
    F.label("g", 114.0, y0 - 6.0, "Why a reading cannot be tested in a block")
    panel_g(F.ax(146.0, y0, 29.0, 36.0))
    SD.save()
    ps.save(F, "SuppFig5")


if __name__ == "__main__":
    main()
