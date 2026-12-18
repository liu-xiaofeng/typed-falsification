#!/usr/bin/env python3
"""Main-text Table 1 (2026-12-17, v2 after two reviews): data, tasks and the main comparison.
Writes latex/sections/table1.tex and latex/sections/supp_table12.tex (per-cohort inventory, moved from the main table).
a  test beds with known answers: people as in Methods; tasks per model, realistic false and true claims per field
   (typed units from ST2_typed_cells.csv).
b  the main comparison with Qwen3.8-27B on the 600 realistic false and 232 true claims (experiments/2_other_agents_and_models/agent_frameworks/results/S2_summary.txt,
   POOLED BLOCK, which reproduces the paper's typed, one-shot, sequential and reference numbers exactly).
c  published claims: per sample from ST5_claims.csv (abstract and claim counts as in Methods); nested full-text rows
   (experiments/4_published_claims/full_text_analyses); NHANES as in Results. Testability differs by row and is defined in the caption.
d  imaging cohorts used to re-test the claims: table1_cohorts.json (table1_cohort_counts.py, run on a compute node;
   cells below 10 suppressed). Aggregates only."""
import json
from pathlib import Path

import pandas as pd

T = Path(__file__).resolve().parent
P = T.parent
c = json.load(open(T / "table1_cohorts.json"))
st2 = pd.read_csv(P / "supplementary/ST2_typed_cells.csv")
st5 = pd.read_csv(P / "supplementary/ST5_claims.csv")
q = st2[st2.model == "Qwen3.8-27B"].set_index("field")
models = st2.model.nunique()
f = lambda n: f"{n:,}"
pc = lambda k, n: f"{k:,} ({100 * k / n:.1f}\\%)"

# ---- a
FIELDS = [("Alzheimer's imaging", "ADNI, discovery participants with a baseline PET scan", 1407, "Alzheimer's imaging"),
          ("Social science", "NLSY79 extract (DiscoveryBench)", 8773, "social science"),
          ("Genetics", "1000 Genomes Phase~3", 2504, "genetics"),
          ("Health survey", "NHANES 2007--2008 to 2017--2018", 33412, "health survey")]
A = [(lab, src, ppl, int(q.loc[k, "units"]), int(q.loc[k, "realistic_false_n"]), int(q.loc[k, "true_simulated_n"]))
     for lab, src, ppl, k in FIELDS]
assert sum(r[3] for r in A) == 2202 and sum(r[4] for r in A) == 600 and sum(r[5] for r in A) == 232
assert sum(r[2] for r in A) == 46096
# ---- b (Qwen3.8-27B, pooled over the four fields; numbers checked against experiments/2_other_agents_and_models/agent_frameworks/results/S2_summary.txt POOLED BLOCK)
B = [("Reference tests", 48, None, 232), ("Sequential agent (POPPER)", 231, 235, 107), ("Data Interpreter", 208, 220, 93),
     ("BioDSA agent", 51, 53, 223), ("One-shot agent", 51, 49, 224), ("Typed falsification", 55, 27, 220)]
summ = (P.parent / "experiments/2_other_agents_and_models/agent_frameworks/results/S2_summary.txt").read_text()
assert "POOLED BLOCK" in summ
# ---- c
ab = {"random": (240, 637), "enriched": (769, 1075), "fresh": (972, 1236)}
C = []
for s in ("random", "enriched", "fresh"):
    x = st5[st5["sample"] == s]
    C.append((s, *ab[s], len(x), int((x.testable.astype(str).str.lower() == "yes").sum())))
assert sum(r[3] for r in C) == 266 and sum(r[4] for r in C) == 241 and st5.pmid.nunique() == 164
# ---- d
coh = c["cohorts"]
assert c["totals"]["all"] == 4052


def pet_sum(rows, fam):
    return sum(r["pet_people"].get(fam) for r in rows if isinstance(r["pet_people"].get(fam), int))


def tracers(rows, key):
    out = set()
    for r in rows:
        out |= {k for k, v in (r["tracers"].get(key) or {}).items() if v != "<10"}
    return len(out)


D = []
for lab, role in (("Internal (8)", "internal"), ("External (3)", "external"), ("Total (11)", None)):
    rows = [r for r in coh if role is None or r["role"] == role]
    fdg_coh = sum(1 for r in rows if isinstance(r["pet_people"].get("FDG"), int) and r["pet_people"]["FDG"] >= 10)
    D.append((lab, sum(r["people"] for r in rows), pet_sum(rows, "amyloid"), tracers(rows, "amyloid_tracer"),
              pet_sum(rows, "tau"), tracers(rows, "tau_tracer"), pet_sum(rows, "FDG"), fdg_coh))
assert D[2][1] == 4052 and D[0][1] == 2562 and D[1][1] == 1490

cap = (r"\caption[Data, tasks and the main comparison]{~$|$~\textbf{Data, tasks and the main comparison.} "
       r"\textbf{a}, Test beds with known answers, by construction. Tasks per model, claim--dataset pairs given to each of the "
       + f"{models} models with typed falsification ({f(sum(r[3] for r in A) * models)} in all); realistic false claims are false "
       r"although a simpler version is true, and true claims come from the same three families. The other tasks are claims on "
       r"shuffled data, planted signals, localization claims, claims about a remote variable and 40 comparisons posed in the "
       r"reverse direction. ADNI data are used under its data-use agreement; the other "
       r"data sets are public. "
       r"\textbf{b}, The same claims with Qwen3.8-27B. A decision differs when only one of the approach and the reference test "
       r"supports the claim; the reference test itself supported 48 of the false claims, so agreement with it shows how often "
       r"the decisions coincided with those of the specified analysis; typed falsification shares the compiler of the reference "
       r"test, so its decisions differ only where its record does. Runs without a usable decision count as unsupported (Supplementary Table~\snum{9} gives a "
       r"second model and the runs without a decision). "
       r"\textbf{c}, Published claims. Testable: after mapping terms to the harmonized columns (Alzheimer's samples; for 5 of the 20 "
       r"in the random sample every reading kept the meaning or approximated it by a written convention), with a common executable specification reconstructed from the "
       r"adjudicated coding of the full text (coded subset, nested within the testable claims), or as written in an extended "
       r"grammar (NHANES). Re-tested: testable in at least one eligible cohort outside the paper's identified source cohorts "
       r"(Alzheimer's) or on the authors' survey cycles (NHANES). "
       r"\textbf{d}, Imaging cohorts used to re-test the Alzheimer's claims: confirmation participants of eight internal "
       r"cohorts (A4/LEARN, ADNI, ADNI-DoD, HABS, HABS-HD, MCSA, SCAN and U.S. POINTER) and three external cohorts held out as "
       r"whole cohorts (AIBL, the MK-6240 sub-study of HABS and OASIS-3). PET, people with the regional measure, number of "
       r"tracers used by at least 10 people (amyloid: florbetapir, florbetaben, Pittsburgh compound~B, NAV4694, flutemetamol; "
       r"tau: flortaucipir, MK-6240, PI-2620) and, for FDG, the number of cohorts; Supplementary Table~\snum{12} gives each cohort.}")
L = [r"\begin{table}[tp]", cap, r"\label{tab:1}", r"\centering\footnotesize\setlength{\tabcolsep}{3pt}",
     r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l>{\raggedright\arraybackslash}p{5.2cm}rrrr@{}}",
     r"\multicolumn{6}{@{}l}{\textbf{a}~~Test beds with known answers}\\", r"\toprule",
     r"Field & Data set & People & Tasks per model & Realistic false & True \\", r"\midrule"]
for r in A:
    L.append(f"{r[0]} & {r[1]} & {f(r[2])} & {f(r[3])} & {r[4]} & {r[5]} \\\\")
L += [r"\midrule", f"Total & & {f(sum(r[2] for r in A))} & {f(sum(r[3] for r in A))} & {sum(r[4] for r in A)} & {sum(r[5] for r in A)} \\\\",
      r"\bottomrule", r"\end{tabular*}", r"\par\vspace{2.0ex}",
      r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrr@{}}",
      r"\multicolumn{4}{@{}l}{\textbf{b}~~Support and agreement with the reference test, Qwen3.8-27B, four fields}\\", r"\toprule",
      r" & \multicolumn{2}{c}{600 realistic false claims} & 232 true claims \\", r"\cmidrule(lr){2-3}\cmidrule(l){4-4}",
      r"Approach & Supported & Decision differs from reference & Detected \\", r"\midrule"]
for lab, fs, dd, tr in B:
    cells = [pc(fs, 600), "--" if dd is None else pc(dd, 600), pc(tr, 232)]
    if lab == "Typed falsification":
        lab, cells = r"\textbf{" + lab + "}", [r"\textbf{" + x + "}" for x in cells]
    L.append(f"{lab} & {cells[0]} & {cells[1]} & {cells[2]} \\\\")
L += [r"\bottomrule", r"\end{tabular*}", r"\par\vspace{2.0ex}",
      r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrrr@{}}",
      r"\multicolumn{6}{@{}l}{\textbf{c}~~Published claims}\\", r"\toprule",
      r"Literature & Sample & Abstracts or papers & Claims & Testable & Re-tested \\", r"\midrule"]
for i, r in enumerate(C):
    L.append(f"{'Alzheimer' + chr(39) + 's disease PET' if i == 0 else ''} & {r[0]} & {f(r[1])} & {f(r[2])} & {f(r[3])} & {f(r[4])} \\\\")
L += [f" & total & {f(sum(r[1] for r in C))} & {f(sum(r[2] for r in C))} & 266 (164 papers) & 241 (744 readings) \\\\",
      r" & \quad full text available & 114 papers & 194 & -- & -- \\",
      r" & \quad original analysis coded & 59 papers & 80 & 32 & 31 \\",
      r"\midrule", r"NHANES & single-factor papers & 335 & 335 & 50 & 32 \\", r"\bottomrule", r"\end{tabular*}",
      r"\par\vspace{2.0ex}",
      r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrr@{}}",
      r"\multicolumn{5}{@{}l}{\textbf{d}~~Imaging cohorts used to re-test the Alzheimer's claims}\\", r"\toprule",
      r"Cohorts & People & Amyloid PET (tracers) & Tau PET (tracers) & FDG PET (cohorts) \\", r"\midrule"]
for i, r in enumerate(D):
    if i == 2:
        L.append(r"\midrule")
    L.append(f"{r[0]} & {f(r[1])} & {f(r[2])} ({r[3]}) & {f(r[4])} ({r[5]}) & {f(r[6])} ({r[7]}) \\\\")
L += [r"\bottomrule", r"\end{tabular*}", r"\end{table}"]
(P / "latex/sections/table1.tex").write_text("\n".join(L) + "\n")

# ---- Supplementary Table 12: per-cohort inventory (the former Table 1c)
AMY = {"AV45": "FBP", "FBB": "FBB", "PIB": "PiB", "NAV4694": "NAV", "FMM": "FMM"}
TAU = {"AV1451": "FTP", "MK6240": "MK", "PI2620": "PI"}
order = ["A4/LEARN", "ADNI", "ADNI-DoD", "HABS", "HABS-HD", "MCSA", "SCAN", "U.S. POINTER", "AIBL", "HABS MK-6240 sub-study", "OASIS-3"]
rows = {r["cohort"]: r for r in coh}


def pet(r, fam, key, ab):
    n = r["pet_people"].get(fam)
    if n in (None, "<10") or n == 0:
        return "--"
    tr = r["tracers"].get(key, {}) if key else {}
    tl = ", ".join(ab.get(k, k) for k, v in sorted(tr.items(), key=lambda kv: -kv[1]) if v != "<10")
    return f"{f(n)} ({tl})" if tl else f(n)


S = [r"\begin{center}\footnotesize\begin{minipage}{\linewidth}\centering\setlength{\tabcolsep}{2.5pt}",
     r"\textbf{Supplementary Table 12 $|$ Imaging cohorts used to re-test the published Alzheimer's claims.}\\[3pt]",
     r"\begin{tabular}{@{}llrrrlll@{}}", r"\toprule",
     r"Cohort & Role & People & Age & Women, \% & Amyloid PET & Tau PET & FDG PET \\", r"\midrule"]
for i, name in enumerate(order):
    r = rows[name]
    if i == 8:
        S.append(r"\addlinespace")
    w = "$\\dagger$" if r["women_pct"] is None else f"{r['women_pct']:.1f}"
    nm = "HABS (MK-6240)" if name == "HABS MK-6240 sub-study" else name
    S.append(" & ".join([nm, r["role"], f(r["people"]), f"{r['age_mean']:.1f} ({r['age_sd']:.1f})", w,
                         pet(r, "amyloid", "amyloid_tracer", AMY), pet(r, "tau", "tau_tracer", TAU), pet(r, "FDG", None, {})]) + r" \\")
S += [r"\midrule", f"Total & & {f(c['totals']['all'])} & & & {f(D[2][2])} & {f(D[2][4])} & {f(D[2][6])} \\\\", r"\bottomrule",
      r"\end{tabular}\\[3pt]",
      r"\parbox{\linewidth}{\footnotesize Confirmation participants of the internal cohorts not used for development, and the "
      r"external cohorts held out as whole cohorts; HABS (MK-6240), the MK-6240 sub-study of HABS. Each paper's identified "
      r"source cohorts were excluded from its tests. Age, mean (s.d.) in years. PET, people with the regional measure and the "
      r"tracers used by at least 10 people (FBP, florbetapir; FBB, florbetaben; PiB, Pittsburgh compound~B; NAV, NAV4694; "
      r"FMM, flutemetamol; FTP, flortaucipir; MK, MK-6240; PI, PI-2620). --, fewer than 10 people; $\dagger$, a percentage "
      r"based on fewer than 10 people. Totals sum the entries shown.}",
      r"\end{minipage}\end{center}"]
(P / "latex/sections/supp_table12.tex").write_text("\n".join(S) + "\n")
print("written table1.tex and supp_table12.tex | d:", D)
