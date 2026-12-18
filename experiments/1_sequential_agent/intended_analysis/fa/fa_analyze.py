#!/usr/bin/env python3
"""FA table (prespecified_FA; descriptive, no decision rule): validation rate (p < 0.10) of the full gold record and of each
single-field ablation, per setting x family x truth (false primary claims = Type-I; true claims = power), Clopper-Pearson
95% CI; n = units where the ablation applies. Also the gate-consistency count (ablated p == gate naive p).
usage: fa_analyze.py xd|ad  -> experiments/1_sequential_agent/intended_analysis/fa/results/FA_<setting>_table.csv + FA_<setting>_summary.txt"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.dont_write_bytecode = True
FA = Path("experiments/1_sequential_agent/intended_analysis/fa")
LABEL = {"full": "full record", "Z": "Z adjustment -> none", "C": "C comparator dropped", "M": "M interaction -> subgroup slope",
         "S": "S population -> all", "V": "V versus -> all other levels", "d": "d direction -> two-sided"}


def cp(k, n):
    return (stats.beta.ppf(.025, k, n - k + 1) if k else 0.0, stats.beta.ppf(.975, k + 1, n - k) if k < n else 1.0)


def main():
    s = sys.argv[1]
    D = pd.read_csv(FA / "results" / f"fa_{s}.csv")
    D["stratum"] = np.where(D.truth, "true (power)", np.where(D.primary, "false primary (Type-I)", "false non-primary"))
    rows = []
    for (st, fam, strat), g in D.groupby(["setting", "family", "stratum"]):
        full = g[g.ablation == "full"]
        for a in ("full", "Z", "C", "M", "S", "V", "d"):
            x = g[(g.ablation == a) & g.applicable]
            if not len(x):
                continue
            k, n = int(x.reject.sum()), len(x)
            lo, hi = cp(k, n)
            fr = full[full.unit_id.isin(x.unit_id)].reject.mean()
            rows.append(dict(setting=st, family=fam, stratum=strat, ablation=a, n=n, k=k, rate=k / n, lo=lo, hi=hi,
                             full_same_units=fr, not_estimable=int((x.status == "not_estimable").sum())))
    T = pd.DataFrame(rows)
    T.to_csv(FA / "results" / f"FA_{s}_table.csv", index=False)
    L = [f"FA ({s}): validation rate (p < 0.10) by single-field ablation; descriptive", ""]
    for (st, fam, strat), g in T.groupby(["setting", "family", "stratum"], sort=False):
        L.append(f"{st} {fam} {strat}: " + " | ".join(f"{LABEL[r.ablation]} {r.k}/{r.n} = {r.rate:.3f} [{r.lo:.3f}, {r.hi:.3f}]"
                                                    for r in g.itertuples()))
    if "naive_match" in D:
        nm = D[D.naive_match.notna()]
        L += ["", f"gate consistency: ablated p identical to the gate naive p in {int(nm.naive_match.sum())}/{len(nm)} comparisons"]
    (FA / "results" / f"FA_{s}_summary.txt").write_text("\n".join(L) + "\n")
    print(f"FA_{s}: {len(T)} table rows written; " + (L[-1] if "naive_match" in D else ""))


if __name__ == "__main__":
    main()
