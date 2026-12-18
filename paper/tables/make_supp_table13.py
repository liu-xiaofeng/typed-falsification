#!/usr/bin/env python3
"""Supplementary Table 13 (2026-12-17): the sequential agent with open models, completed runs and support (the former
Extended Data Fig. 3a, restored as a table). Input: tables/st13_sequential_open_models.csv, recovered by the 12-17 review
(latex/Review_20261217_Full/old_coverage.py) from the pre-12-16 Extended Data workbook; its summary matches Supplementary
Note 2 (five models 39-82% runs in error, five 33-53% realistic false claims, three 31-40% shuffled). Writes
latex/sections/supp_table13.tex."""
from pathlib import Path
import pandas as pd

T = Path(__file__).resolve().parent
d = pd.read_csv(T / "st13_sequential_open_models.csv")
L = [r"\begin{center}\footnotesize\begin{minipage}{\linewidth}\centering\setlength{\tabcolsep}{2.5pt}",
     r"\textbf{Supplementary Table 13 $|$ The sequential agent with open models: completed runs and support.}\\[3pt]",
     r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
     r"Field & Model & Runs ending in an error & Shuffled & Realistic & False & Planted \\",
     r" & & or without a verdict & data & false claims & localizations & signals, $f\ge0.5$ \\", r"\midrule"]
prev = None
for r in d.itertuples(index=False):
    fld = r.field if r.field != prev else ""
    if prev is not None and r.field != prev:
        L.append(r"\addlinespace")
    prev = r.field
    star = "$^{*}$" if str(r.above_25_percent) == "True" else ""
    L.append(f"{fld} & {r.model}{star} & {r.runs_with_agent_error:,} of {r.runs:,} & {r[7]} & {r[6]} & {r[4]} & {r[5]} \\\\")
L += [r"\bottomrule", r"\end{tabular}\\[3pt]",
      r"\parbox{\linewidth}{\footnotesize Supported runs of all runs of each kind; runs that ended in an error or without a verdict count as unsupported. $^{*}$More than 25\% of runs ended in an error or without a verdict, the limit above which a model's performance was not compared (Supplementary Note~\snum{3}). Qwen3.8-27B, Gemma-4-31B and Muse-Glimmer-30B also ran the other three fields.}",
      r"\end{minipage}\end{center}"]
(T.parent / "latex/sections/supp_table13.tex").write_text("\n".join(L) + "\n")
print("written supp_table13.tex", len(d), "rows")
