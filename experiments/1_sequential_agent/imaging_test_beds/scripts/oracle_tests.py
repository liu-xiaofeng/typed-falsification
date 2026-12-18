#!/usr/bin/env python3
"""Reference analyst: ONE pre-specified two-sided test per hypothesis (no agent), on the real D table and on each
null table. Spearman for numeric x numeric, Kruskal-Wallis for numeric exposure x diagnosis, Mann-Whitney for a
binary exposure (sex, tracer), chi-square for categorical x categorical; subgroup hypotheses use the stated subgroup.
Writes results/oracle_tests.csv."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
SUBGROUP = {"h11": lambda d: d.amyloid_cortical_composite_suvr >= 1.11,  # amyloid-positive (common AV45 cut)
            "h12": lambda d: d.diagnosis == "CN", "h34": lambda d: d.apoe4_count >= 1}
CAT = {"sex", "amyloid_tracer", "diagnosis"}


def test(d, x, y):
    d = d[[x, y]].dropna()
    if x in CAT and y in CAT:
        return stats.chi2_contingency(pd.crosstab(d[x], d[y]))[1], len(d)
    if y == "diagnosis":
        return stats.kruskal(*[g[x] for _, g in d.groupby(y)])[1], len(d)
    if x in CAT:
        a, b = [g[y] for _, g in d.groupby(x)]
        return stats.mannwhitneyu(a, b)[1], len(d)
    return stats.spearmanr(d[x], d[y])[1], len(d)


def main():
    hyps = json.load(open(ROOT / "scripts/hypotheses_adni.json"))
    tabs = {"real": pd.read_csv(ROOT / "data/adni_D_table.csv")}
    for p in sorted((ROOT / "data/null_tables").glob("perm_*")):
        tabs[p.name] = pd.read_csv(p / "adni_pet_cohort.csv")
    rows = []
    for name, t in tabs.items():
        for h in hyps:
            d = t[SUBGROUP[h["hyp_id"]](t)] if h["hyp_id"] in SUBGROUP else t
            p, n = test(d, h["exposure"], h["outcome"])
            rows.append(dict(table=name, hyp_id=h["hyp_id"], kind=h["kind"], exposure=h["exposure"],
                             outcome=h["outcome"], n=n, p=p))
    r = pd.DataFrame(rows)
    r.to_csv(ROOT / "results/oracle_tests.csv", index=False)
    real, null = r[r.table == "real"], r[r.table != "real"]
    print("real table: p<0.05 in", (real.p < 0.05).sum(), "of 50;", "plausible", (real[real.kind == "plausible"].p < 0.05).sum(),
          "of 35; arbitrary", (real[real.kind == "arbitrary"].p < 0.05).sum(), "of 15")
    k, n = int((null.p < 0.1).sum()), len(null)
    lo, hi = stats.beta.ppf(0.025, k, n - k + 1), stats.beta.ppf(0.975, k + 1, n - k)
    print(f"null tables: one pre-specified test, rejection at 0.1 = {k}/{n} = {k / n:.3f} (95% CI {lo:.3f}-{hi:.3f}); "
          f"KS vs uniform p = {stats.kstest(null.p, 'uniform').pvalue:.2f}")


if __name__ == "__main__":
    main()
