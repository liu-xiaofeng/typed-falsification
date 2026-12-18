#!/usr/bin/env python3
"""Opposite claims on the same table (exploratory tabulation of existing runs; aggregates only).
For each field, the 16 tables (original outcome coding, explicit wording) that carry both the claim 'A is more strongly
related to the outcome than its neighbor B' and its reverse; exactly one of the two is true. For each approach, count
the tables on which it supported only the true claim, only the false claim, both, or neither.
Inputs: structnull/manifest.csv, structnull/baselines/{sequential,oneshot,typed}_q38.csv (verdicts of the runs in the paper).
The two claims of a table were answered in separate runs.
Output: experiments/3_record_checks/consistency_checks/results/opposite_claims.csv"""
from pathlib import Path

import pandas as pd

P3 = Path(__file__).resolve().parents[4]
FIELDS = ["alzheimers_imaging", "social_science", "genetics", "health_survey"]


def main():
    m = pd.read_csv(P3 / "structnull/manifest.csv")
    t = m[(m.family == "T") & (m.condition == "original") & (m.wording == "explicit") & ~m.outcome_recoded & m.field.isin(FIELDS)]
    arms = {"sequential agent": pd.read_csv(P3 / "structnull/baselines/sequential_q38.csv").set_index("unit_id").supported,
            "one-shot agent": pd.read_csv(P3 / "structnull/baselines/oneshot_q38.csv").set_index("unit_id").supported,
            "typed falsification": pd.read_csv(P3 / "structnull/baselines/typed_q38.csv").set_index("unit_id").supported,
            "correct test": m.set_index("unit_id").correct_test_supported}
    rows = []
    for arm, s in arms.items():
        v = t.assign(sup=t.unit_id.map(s))
        assert v.sup.notna().all(), arm
        for f in FIELDS:
            g = v[v.field == f]
            w = g.pivot(index="dataset", columns="truth", values="sup").astype(bool)
            assert len(w) == 16 and set(w.columns) == {True, False}
            tr, fa = w[True], w[False]
            rows.append(dict(approach=arm, field=f, tables=len(w), true_only=int((tr & ~fa).sum()), false_only=int((~tr & fa).sum()),
                             both=int((tr & fa).sum()), neither=int((~tr & ~fa).sum())))
    R = pd.DataFrame(rows)
    tot = R.groupby("approach", sort=False)[["tables", "true_only", "false_only", "both", "neither"]].sum().reset_index()
    tot.insert(1, "field", "all")
    R = pd.concat([R, tot], ignore_index=True)
    out = P3 / "experiments/3_record_checks/consistency_checks/results/opposite_claims.csv"
    R.to_csv(out, index=False)
    print(R.to_string(index=False))
    print("->", out)


if __name__ == "__main__":
    main()
