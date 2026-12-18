#!/usr/bin/env python3
"""Aggregates of the readings' fidelity for Fig. 5e (literature-level data only; no participant data are read).
Inputs: experiments/4_published_claims/imaging_audit/fidelity/results/FC_readings.csv (two raters' categories and named changes, consensus group per
reading: A keeps the meaning or applies a stated convention, C changes the claim, U cannot judge) and the corrected
audit (experiments/4_published_claims/imaging_audit/results/audit_sv/CONF_confirmed_{readings,claims}.csv).
Output: experiments/4_published_claims/imaging_audit/fidelity/results/FC_figure_aggregates.csv with three blocks
  readings  consensus group of the readings that the audit could test
  change    change named by each rater, among the tested readings with consensus C (a rater names one change per reading)
  claims    claims supported, by the fidelity of their tested readings (all keep / mixed / all change)"""
from pathlib import Path

import pandas as pd

P3 = Path(__file__).resolve().parents[5]
FC = P3 / "experiments/4_published_claims/imaging_audit/fidelity/results"
A = P3 / "experiments/4_published_claims/imaging_audit/results/audit_sv"
SHORT = {"endpoint changed": "measure", "population changed": "population",
         "threshold or positivity read as continuous": "threshold read as continuous",
         "drops a comparison": "comparison dropped",
         "drops exclusivity or specificity (only, specifically)": "specificity dropped",
         "causal claim read as association": "causal read as association",
         "temporal or predictive claim read as association": "prediction read as association",
         "drops an interaction or subgroup difference": "interaction dropped",
         "other (describe in the note)": "other"}


def main():
    R = pd.read_csv(FC / "FC_readings.csv")
    T = pd.read_csv(A / "CONF_confirmed_readings.csv")[["claim_id", "reading", "n_chunks", "disc_read"]]
    C = pd.read_csv(A / "CONF_confirmed_claims.csv")[["claim_id", "disc", "n_testable"]]
    m = R.merge(T, on=["claim_id", "reading"], how="left", validate="one_to_one")
    t = m[m.n_chunks.fillna(0) > 0]
    assert len(R) == 851 and len(t) == int(C.n_testable.sum()), (len(R), len(t), int(C.n_testable.sum()))
    rows = [dict(block="readings", item={"A": "keep the claim", "C": "change the claim", "U": "cannot judge"}[g],
                 rater="consensus", k=int((t.group == g).sum()), n=len(t)) for g in ("C", "A", "U")]
    c = t[t.group == "C"]
    for r, col in (("rater 1", "Change (if category 3)_1"), ("rater 2", "Change (if category 3)_2")):
        v = c[col].fillna("").map(lambda s: SHORT.get(s.strip(), "none named" if not s.strip() else s.strip()))
        for item, k in v.value_counts().items():
            rows.append(dict(block="change", item=item, rater=r, k=int(k), n=len(c)))
    per = t.groupby("claim_id").group.agg(allA=lambda g: bool((g == "A").all()), allC=lambda g: bool((g == "C").all()),
                                          anyC=lambda g: bool((g == "C").any()), anyA=lambda g: bool((g == "A").any()))
    per = per.join(C.set_index("claim_id").disc.astype(bool))
    assert len(per) == int((C.n_testable > 0).sum())
    grp = [("all tested readings keep the claim", per.allA), ("some keep it, some change it", per.anyC & per.anyA),
           ("all tested readings change the claim", per.allC),
           ("other (a reading that cannot be judged)", ~per.allA & ~(per.anyC & per.anyA) & ~per.allC)]
    for lab, mask in grp:
        rows.append(dict(block="claims", item=lab, rater="consensus", k=int(per.disc[mask].sum()), n=int(mask.sum())))
    rows.append(dict(block="claims", item="supported claims without a tested reading that keeps the claim", rater="consensus",
                     k=int((per.disc & ~per.anyA).sum()), n=int(per.disc.sum())))
    out = pd.DataFrame(rows)
    out.to_csv(FC / "FC_figure_aggregates.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
