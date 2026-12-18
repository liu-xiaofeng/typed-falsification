#!/usr/bin/env python3
"""NH oracle and naive tests (copy of experiments/1_sequential_agent/social_science_and_genetics/soc/scripts/soc_oracle.py; moderators and binary outcomes changed for NHANES) (independent implementation of the canonical one-sided tests; the compiler gate checks
that typed_core.py gives the same p for every gold record). Predictors are z-scored on the complete cases of the analysis
sample; OLS for numeric outcomes, logistic regression for binary outcomes; one-sided p for the claimed direction.

spec forms (all carry the claimed direction on the RAW outcome column):
  marginal_slope  {x, direction, [population]}
  adjusted_slope  {x, adjust, direction, [population]}
  contrast        {a, b, sa, sb}        H1: sa * beta_a - sb * beta_b > 0 (joint model)
  interaction     {x, m, direction}     H1: direction * beta_{z(x) * m} > 0
  subgroup_slope  {x, m, direction, sub}  slope of z(x) within m == sub (naive)
No data are printed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

BINARY_OUTCOMES = {"hypertension", "depression"}


def moderators(d: pd.DataFrame) -> pd.DataFrame:
    def ind(mask, defined):
        return pd.Series(np.where(defined, mask.astype(float), np.nan), index=d.index)
    return pd.DataFrame({
        "female": ind(d.sex.eq("Female"), d.sex.notna()),
        "black": ind(d.race_ethnicity.eq("Non-Hispanic Black"), d.race_ethnicity.notna()),
        "age60": ind(d.age >= 60, d.age.notna()),
        "current": ind(d.smoking_status.eq("Current"), d.smoking_status.notna())}, index=d.index)


def _z(x):
    return (x - x.mean()) / x.std()


def _fit(y, X, binary):
    X = sm.add_constant(X, has_constant="add")
    if binary:
        f = sm.Logit(y, X).fit(disp=0, maxiter=200)
        return f, (lambda s: float(stats.norm.sf(s)))
    f = sm.OLS(y, X).fit()
    return f, (lambda s: float(stats.t.sf(s, f.df_resid)))


def test(df: pd.DataFrame, spec: dict, y: str, M: pd.DataFrame | None = None) -> float:
    """one-sided p of `spec` for outcome column y on dataset df (M: moderator frame, computed if None)"""
    if M is None:
        M = moderators(df)
    d = pd.concat([df, M], axis=1)
    if spec.get("population"):
        d = d[d[spec["population"]].eq(1.0)]
    binary = y in BINARY_OUTCOMES
    k = spec["test"]
    if k in ("marginal_slope", "adjusted_slope"):
        cols = [spec["x"]] + (list(spec.get("adjust", [])) if k == "adjusted_slope" else [])
        t = d[[y] + cols].dropna()
        f, sf = _fit(t[y].astype(float), t[cols].astype(float).apply(_z), binary)
        return sf(float(f.tvalues[spec["x"]]) * spec["direction"])
    if k == "contrast":
        a, b = spec["a"], spec["b"]
        t = d[[y, a, b]].dropna()
        f, sf = _fit(t[y].astype(float), t[[a, b]].astype(float).apply(_z), binary)
        L = np.zeros(len(f.params))
        L[list(f.params.index).index(a)] = spec["sa"]
        L[list(f.params.index).index(b)] = -spec["sb"]
        return sf(float(np.squeeze(f.t_test(L).tvalue)))
    if k in ("interaction", "subgroup_slope"):
        x, m = spec["x"], spec["m"]
        t = d[[y, x, m]].dropna().copy()
        if k == "interaction":
            X = pd.DataFrame({"zx": _z(t[x].astype(float)), "m": t[m]}, index=t.index)
            X["zx_m"] = X.zx * X.m
            f, sf = _fit(t[y].astype(float), X, binary)
            return sf(float(f.tvalues["zx_m"]) * spec["direction"])
        s = t[t[m] == spec.get("sub", 1)]
        f, sf = _fit(s[y].astype(float), pd.DataFrame({"zx": _z(s[x].astype(float))}, index=s.index), binary)
        return sf(float(f.tvalues["zx"]) * spec["direction"])
    raise ValueError(k)
