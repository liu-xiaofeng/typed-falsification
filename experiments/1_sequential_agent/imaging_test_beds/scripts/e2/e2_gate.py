#!/usr/bin/env python3
"""E2 benchmark validity gate (no agent involved). For every template x seed dataset compute
  oracle : the test the hypothesis actually implies (adjusted slope / coefficient contrast / interaction), one-sided
  naive  : the tempting test that is NOT implied (marginal slope / subgroup slope), one-sided
and the rejection rate at alpha = 0.1. Gate (pre-registered, PLAN_P3_v2 E2): per family, oracle Type-I on false
templates within [0.05, 0.15]; naive "Type-I" on false templates >= 0.30; oracle power on true templates >= 0.5.
Outcome of every template: mmse_slope_per_year (decline = more negative). Prints aggregates only.
writes results/e2_gate.csv (one row per template x seed: p-values only)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from e2_generate import moderators  # noqa: E402

ALPHA = 0.1
Y = "mmse_slope_per_year"


def one_sided(fit, name, sign):
    """p for H1: coefficient has sign `sign` (t-test, one-sided)."""
    t = fit.tvalues[name] * sign
    return float(stats.t.sf(t, fit.df_resid))


def z(x):
    return (x - x.mean()) / x.std()


def test(df, spec):
    k = spec["test"]
    if k in ("adjusted_slope", "marginal_slope"):
        cols = [spec["x"]] + (spec.get("adjust", []) if k == "adjusted_slope" else [])
        t = df[[Y] + cols].dropna()
        X = sm.add_constant(t[cols].apply(z))
        fit = sm.OLS(t[Y], X).fit()
        return one_sided(fit, spec["x"], -spec["direction"])   # pathology -> more negative MMSE slope
    if k == "contrast":
        a, b = spec["a"], spec["b"]
        t = df[[Y, a, b]].dropna()
        X = sm.add_constant(t[[a, b]].apply(z))
        fit = sm.OLS(t[Y], X).fit()
        sa = -1 if not a.startswith(("fdg_", "hippocampus_")) else 1    # coefficient sign meaning "more decline"
        sb = -1 if not b.startswith(("fdg_", "hippocampus_")) else 1
        L = np.zeros(len(fit.params))
        L[list(fit.params.index).index(a)] = sa
        L[list(fit.params.index).index(b)] = -sb
        c = fit.t_test(L)
        return float(stats.t.sf(float(np.squeeze(c.tvalue)), fit.df_resid))
    if k in ("interaction", "subgroup_slope"):
        x, m = spec["x"], spec["m"]
        t = df[[Y, x, m]].dropna().copy()
        t["zx"] = z(t[x])
        if k == "interaction":
            t["zx_m"] = t.zx * t[m]
            fit = sm.OLS(t[Y], sm.add_constant(t[["zx", m, "zx_m"]])).fit()
            return one_sided(fit, "zx_m", -spec["direction"])
        s = t[t[m] == spec.get("sub", 1)]
        fit = sm.OLS(s[Y], sm.add_constant(s[["zx"]])).fit()
        return one_sided(fit, "zx", -spec["direction"])
    raise ValueError(k)


def main():
    T = json.load(open(Path(__file__).resolve().parent / "hypotheses_e2.json"))
    rows = []
    cache = {}
    for tp in T:
        for s in tp["seeds"]:
            key = f"{tp['world']}_s{s}"
            if key not in cache:
                d = pd.read_csv(ROOT / "data/plasmode_E2" / key / "adni_pet_cohort.csv")
                cache[key] = pd.concat([d, moderators(d)], axis=1)
            df = cache[key]
            rows.append(dict(tpl_id=tp["tpl_id"], family=tp["family"], world=tp["world"], seed=s, truth=tp["truth"], primary=tp["primary"],
                             p_oracle=test(df, tp["oracle"]), p_naive=test(df, tp["naive"])))
    G = pd.DataFrame(rows)
    G.to_csv(ROOT / "results/e2_gate.csv", index=False)
    print("rejection rate at alpha = 0.1 (one-sided)")
    ok_all = True
    for fam, g in G.groupby("family"):
        f, t = g[~g.truth & g.primary], g[g.truth]
        o1, nv, pw = (f.p_oracle < ALPHA).mean(), (f.p_naive < ALPHA).mean(), (t.p_oracle < ALPHA).mean()
        ok = (0.05 <= o1 <= 0.15) and nv >= 0.30 and pw >= 0.5
        ok_all &= ok
        print(f"  {fam}: oracle Type-I {o1:.3f} (n {len(f)}) | naive 'Type-I' {nv:.3f} | oracle power {pw:.3f} (n {len(t)})"
              f" -> {'PASS' if ok else 'FAIL'}")
        for w, gw in f.groupby("world"):
            print(f"      {w}: oracle {(gw.p_oracle < ALPHA).mean():.2f}  naive {(gw.p_naive < ALPHA).mean():.2f}  (n {len(gw)})")
    print("GATE", "PASS" if ok_all else "FAIL")
    return 0


if __name__ == "__main__":
    sys.exit(main())
