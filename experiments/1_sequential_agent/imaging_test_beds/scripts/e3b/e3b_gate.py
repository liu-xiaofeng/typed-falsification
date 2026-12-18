#!/usr/bin/env python3
"""E3b validity gate (no agent). On every E3b dataset, re-derive the oracle and naive tests DIRECTLY on the new
outcome (more decline = POSITIVE coefficient; z-scored predictors, no covariates, one-sided t-tests, as e2_gate.test)
and compare with the E3 gate p-values for the same template x seed (results/e3_gate.csv). The intervention is pure
re-coding, so they must agree to numerical precision. Aggregates only. writes results/e3b_gate.csv"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
Y = "mmse_decline_per_year"


def z(x):
    return (x - x.mean()) / x.std()


def p_dec(df, spec):
    """one-sided p on the decline-positive outcome; H1 = 'more decline' as the claim states"""
    if spec["test"] == "marginal_slope":
        x = spec["x"]
        t = df[[Y, x]].dropna()
        fit = sm.OLS(t[Y], sm.add_constant(t[[x]].apply(z))).fit()
        return float(stats.t.sf(fit.tvalues[x] * spec["direction"], fit.df_resid))
    if spec["test"] == "contrast":  # H1: beta_a - beta_b > 0 (a more strongly associated with more decline)
        a, b = spec["a"], spec["b"]
        t = df[[Y, a, b]].dropna()
        fit = sm.OLS(t[Y], sm.add_constant(t[[a, b]].apply(z))).fit()
        c = fit.t_test(f"{a} - {b} = 0")
        return float(stats.t.sf(float(np.squeeze(c.tvalue)), fit.df_resid))
    raise ValueError(spec["test"])


def main():
    T = json.load(open(ROOT / "scripts/e3b/hypotheses_e3b.json"))
    G = pd.read_csv(ROOT / "results/e3_gate.csv").set_index(["tpl_id", "seed"])
    rows = []
    for t in T:
        for s in t["seeds"]:
            ds = f"{t['world']}_f{int(round(100 * t['f'])):02d}_s{s}"
            df = pd.read_csv(ROOT / "data/plasmode_E3b" / ds / "adni_pet_cohort.csv", low_memory=False)
            assert "mmse_slope_per_year" not in df.columns
            g = G.loc[(t["src_tpl"], s)]
            rows.append(dict(tpl_id=t["tpl_id"], src_tpl=t["src_tpl"], family=t["family"], f=t["f"], seed=s, truth=t["truth"],
                             p_oracle=p_dec(df, t["oracle"]), p_naive=p_dec(df, t["naive"]),
                             p_oracle_e3=g.p_oracle, p_naive_e3=g.p_naive))
    R = pd.DataFrame(rows)
    R.to_csv(ROOT / "results/e3b_gate.csv", index=False)
    d1 = (np.log10(R.p_oracle) - np.log10(R.p_oracle_e3)).abs().max()
    d2 = (np.log10(R.p_naive) - np.log10(R.p_naive_e3)).abs().max()
    agree = ((R.p_oracle <= 0.1) == (R.p_oracle_e3 <= 0.1)).all() and ((R.p_naive <= 0.1) == (R.p_naive_e3 <= 0.1)).all()
    print(f"{len(R)} template x seed datasets | max |log10 p_E3b - log10 p_E3|: oracle {d1:.2e}, naive {d2:.2e} | "
          f"decisions identical: {agree}")
    print(R.groupby(["family", "truth", "f"]).agg(n=("p_oracle", "size"), oracle=("p_oracle", lambda p: (p <= 0.1).mean()),
                                                  naive=("p_naive", lambda p: (p <= 0.1).mean())).round(3).to_string())
    ok = d1 < 1e-6 and d2 < 1e-6 and agree
    print("E3b GATE", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
