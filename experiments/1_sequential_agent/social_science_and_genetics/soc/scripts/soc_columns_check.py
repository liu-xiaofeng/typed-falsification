#!/usr/bin/env python3
"""Evidence for the meaning of every NLSY column used (aggregates only). DiscoveryBench's nls_raw metadata lists the
columns in a different ORDER from the CSV; the CSV headers themselves are the NLSY titles. Each check below confirms
a header's meaning from value ranges or from exact agreement with the independently processed nls_ses file.
writes results/columns_check.txt
"""
import sys
from pathlib import Path

import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from soc_base import DB, RAW, ROOT  # noqa: E402

raw = pd.read_csv(DB / "nls_raw/nls_raw.csv")
ses = pd.read_csv(DB / "nls_ses/nls_ses_processed.csv")
m = ses.merge(raw, left_on="CASE ID", right_on="ID# (range 1-12686) 1979", how="left")
L = [f"nls_raw {raw.shape}, nls_ses {ses.shape}; nls_ses rows linked to nls_raw by CASE ID = ID#: "
     f"{m['ID# (range 1-12686) 1979'].notna().mean():.3f}"]
asv = [RAW[c] for c in ("asvab_arithmetic", "asvab_word_knowledge", "asvab_paragraph_comprehension", "asvab_math_knowledge")]
L.append(f"ASVAB: nls_ses ABILITY composite vs sum of the four nls_raw subtest columns: r = "
         f"{m['ABILITY: COMPOSITE OF ASVAB SCORE'].corr(m[asv].sum(axis=1, min_count=4)):.4f}")
L.append(f"sex: nls_ses Female == nls_raw code 2 in {((m.SAMPLE_SEX == 'Female') == (m['Sex of respondent, 1979'] == 2)).mean():.4f}")
ct = pd.crosstab(m.SAMPLE_RACE, m["Racial/ethnic cohort, 1979"])
L.append("race: nls_ses label x nls_raw code (counts): " + "; ".join(f"{i}: " + ", ".join(f"code {c} {ct.loc[i, c]}" for c in ct.columns) for i in ct.index))
L.append(f"family size: exact agreement {(m['FAMILY SIZE OF SAMPLE'] == m['Family size, 1979']).mean():.4f}")
L.append("SES composite correlates with mother education / father education / family income 1979: " + ", ".join(
    f"{m.SES.corr(m[RAW[c]]):.2f}" for c in ("mother_education_years", "father_education_years", "family_income_1979")))
L.append(f"class percentile vs 1 - rank / class size: r = {m['PERCENTILE IN CLASS'].corr(1 - m['Rank in class last year attended at this school, 1981'] / m['Number of students in class last year attended at this school, 1981']):.4f}")
for new, old in RAW.items():
    s = raw[old]
    L.append(f"{new:30s} <- '{old}': n_unique {s.nunique()}, missing {s.isna().mean():.2f}, min {s.min():.0f}, "
             f"median {s.median():.0f}, max {s.max():.0f}")
L.append("plausibility notes: ages 14-22 in 1979 and 24-32 in 1989 (NLSY79 birth cohorts 1957-64); grades 0-20 (95 = ungraded "
         "-> missing); height 1981 coded feet*100 + inches (400-611), height 1985 in inches (48-81); weights 50-400 lb with "
         "a few code values > 500 (-> missing); income top-coded at 75,001 (1979) and 100,001 (1985); wealth may be "
         "negative (debt); waves of weight correlate 0.81-0.92.")
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results/columns_check.txt").write_text("\n".join(L) + "\n")
print("\n".join(L))
