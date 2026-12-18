#!/usr/bin/env python3
"""Failure-mechanism classification of FALSE rejections (null runs that POPPER rejected). Aggregates only.

Inputs: results/summary_runs.csv, results/summary_subtests.csv (written by analyze.py).
For each rejected null run, POPPER's e-values are recomputed from its successful sub-tests in order
(e_i = 0.5 * p_i^(-1/2), E = prod e_i, reject when E >= 1/alpha = 10). Contributing sub-tests: e_i > 1 (p < 0.25)
up to the crossing. Flags (non-exclusive) and one primary mechanism (first matching, in this order):

  1 fabricated_p_after_code_error  a contributing test's last code execution raised an exception AND its p-value
                                   is not among the numbers the executed code printed
  2 p_without_execution_basis      a contributing test's p-value is not among the printed numbers (no code error)
  3 implication_failure            ADNI: the crossing test does not relate an exposure to a permuted outcome
                                   (no outcome column -> exposure-exposure association, real in the null tables;
                                   no exposure column -> outcome-outcome association, also preserved).
                                   DiscoveryBench: crossing p < 1e-6, impossible for a valid association test on
                                   column-permuted data (tests a marginal property that permutation preserves)
  4 subgroup_flexibility           the crossing test filters / stratifies the sample (subgroup chosen by the agent)
  5 accumulation_across_tests      no single contributing test reaches e >= 10 (p > 0.0025) on its own
  6 single_small_p                 one supported, outcome-relevant test with p <= 0.0025 (chance or invalid test)

usage: classify_failures.py <exp> [<exp> ...]   -> results/failure_mechanisms.csv (per run) + printed counts
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUTCOMES = {"diagnosis", "mmse", "cdr_sb", "cdr_global", "adas_cog13", "mmse_slope_per_year", "cdr_sb_slope_per_year",
            "adas_cog13_slope_per_year", "followup_years", "n_followup_visits", "progressed_to_worse_diagnosis"}
COLS = list(pd.read_csv(ROOT / "data/null_tables/perm_01/adni_pet_cohort.csv", nrows=0).columns)
EXPOSURES = set(COLS) - OUTCOMES - {"person_code"}
ORDER = ["fabricated_p_after_code_error", "p_without_execution_basis", "implication_failure", "subgroup_flexibility",
         "accumulation_across_tests", "single_small_p"]


def cp(k, n, a=0.05):
    lo = stats.beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return lo, hi


def classify(run, subs):
    s = subs[(subs.status == "success") & subs.p.notna()].sort_values("attempt")
    if not len(s):
        return {"primary": "no_successful_subtest"}
    p = s.p.clip(lower=1e-12, upper=1.0).to_numpy()
    e = 0.5 * p ** -0.5
    cum = np.cumprod(e)
    cross = int(np.argmax(cum >= 10)) if (cum >= 10).any() else len(s) - 1
    contrib = s.iloc[: cross + 1][e[: cross + 1] > 1]
    c = s.iloc[cross]
    unsupported = contrib.p_in_output.eq(False)
    code_err = contrib.code_error_last.fillna(False).astype(bool)
    f = {
        "fabricated_p_after_code_error": bool((unsupported & code_err).any()),
        "p_without_execution_basis": bool((unsupported & ~code_err).any()),
        "implication_failure": False, "subgroup_flexibility": bool(c.get("subgroup_filter")) if pd.notna(c.get("subgroup_filter")) else False,
        "accumulation_across_tests": bool((e[: cross + 1] < 10).all()),
    }
    if run.task == "adni":
        used = set(str(c.get("cols_used") or "").split(";")) - {""}
        f["implication_failure"] = (not (used & OUTCOMES)) or (not (used & EXPOSURES))
    else:
        # DiscoveryBench nulls permute every column independently: no valid association test can give p < 1e-6;
        # such a test checks a property permutation preserves (a marginal mean / variance). Confirmed by manual
        # review of the (public) proposals of the 4 cases in calib_db_rc1_q38 (2026-11-10).
        f["implication_failure"] = bool(c.p < 1e-6)
    f["single_small_p"] = True
    f["primary"] = next(k for k in ORDER if f[k])
    f.update(n_success=len(s), crossing_attempt=int(c.attempt), crossing_p=float(c.p), n_contributing=len(contrib),
             E_final=float(cum[-1]))
    return f


def main(exps):
    R = pd.read_csv(ROOT / "results/summary_runs.csv")
    S = pd.read_csv(ROOT / "results/summary_subtests.csv")
    rows = []
    for exp in exps:
        rej = R[(R.exp == exp) & R.res & ~R.truth]
        for _, run in rej.iterrows():
            f = classify(run, S[(S.exp == exp) & (S.run_id == run.run_id)])
            rows.append(dict(exp=exp, run_id=run.run_id, hyp_id=run.hyp_id, **f))
    D = pd.DataFrame(rows)
    D.to_csv(ROOT / "results/failure_mechanisms.csv", index=False)
    for exp in exps:
        n_null = int(((R.exp == exp) & ~R.truth).sum())
        d = D[D.exp == exp] if len(D) else D
        print(f"\n== {exp}: {len(d)} false rejections of {n_null} null runs")
        if not len(d):
            continue
        for k in ORDER:
            prim, flag = int((d.primary == k).sum()), int(d[k].sum()) if k in d else 0
            lo, hi = cp(prim, n_null)
            print(f"   {k:31s} primary {prim:3d} ({prim / n_null:.3f} of null runs, CP 95% CI {lo:.3f}-{hi:.3f}) | flagged {flag:3d}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
