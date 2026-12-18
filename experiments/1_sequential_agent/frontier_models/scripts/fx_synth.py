#!/usr/bin/env python3
"""FX step 2: a fully synthetic analogue of the ADNI D table, built ONLY from experiments/1_sequential_agent/frontier_models/synth/aggregates_D.json (no
individual-level input). Gaussian copula: Z ~ N(0, R) with R = nearest positive-definite version of the normal-score
correlation; each column = its marginal quantile function at Phi(Z) (continuous: linear interpolation of the 100
quantiles, linear extrapolation by half a step beyond p 0.005 / 0.995; discrete / categorical: cumulative proportions);
missingness = a block pattern drawn per person from the (small-cell-suppressed) pattern distribution; derived columns
recomputed. Same column set and order as the D table, so every FX dataset can reuse the frozen E2 / E3 generators.
Checks the synthetic table against the aggregates (not against the real table).
-> experiments/1_sequential_agent/frontier_models/data/synth_D/adni_pet_cohort.csv (+ metadata.json, the agent-facing dictionary of the original benchmark)"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.dont_write_bytecode = True
P3 = Path(__file__).resolve().parents[4]
AGG = P3 / "experiments/1_sequential_agent/frontier_models/synth/aggregates_D.json"
OUT = P3 / "experiments/1_sequential_agent/frontier_models/data/synth_D"
SEED = 20261117


def nearest_pd(R, eps=1e-4):
    w, V = np.linalg.eigh((R + R.T) / 2)
    R2 = V @ np.diag(np.maximum(w, eps)) @ V.T
    s = np.sqrt(np.diag(R2))
    return R2 / np.outer(s, s), int((w < eps).sum())


def quantile_fn(m):
    p, q = np.array(m["p"]), np.array(m["q"])

    def f(u):
        x = np.interp(u, p, q)
        lo, hi = u < p[0], u > p[-1]
        x[lo] = q[0] - (p[0] - u[lo]) / (p[1] - p[0]) * (q[1] - q[0])
        x[hi] = q[-1] + (u[hi] - p[-1]) / (p[-1] - p[-2]) * (q[-1] - q[-2])
        return x
    return f


def discrete_fn(values, counts):
    cum = np.cumsum(counts) / np.sum(counts)
    v = np.array(values, dtype=object)
    return lambda u: v[np.searchsorted(cum, u, side="right").clip(0, len(v) - 1)]


def nscore(x):
    r = stats.rankdata(x)
    return stats.norm.ppf((r - 0.5) / len(x))


def main():
    A = json.load(open(AGG))
    n, rng = A["n"], np.random.default_rng(SEED)
    cc = A["corr_columns"]
    R, nclip = nearest_pd(np.array(A["corr"]))
    Z = rng.multivariate_normal(np.zeros(len(cc)), R, size=n, method="cholesky")
    U = pd.DataFrame(stats.norm.cdf(Z), columns=cc)
    S = pd.DataFrame(index=range(n))
    for c in A["columns"]:
        if c == "person_code":
            S[c] = [f"SYN{i + 1:04d}" for i in range(n)]
            continue
        if c in A["derived"]:
            continue
        m = A["marginals"][c]
        u = U[c].to_numpy() if c in U else rng.uniform(size=n)
        if m["kind"] == "continuous":
            S[c] = quantile_fn(m)(u)
        elif m["kind"] == "discrete":
            S[c] = discrete_fn(m["values"], m["counts"])(u).astype(float)
        else:
            S[c] = discrete_fn(m["levels"], m["counts"])(u)
    # missingness: one block pattern per person
    pats = A["patterns"]
    keys = list(pats["counts"])
    pr = np.array([pats["counts"][k] for k in keys], float)
    draw = rng.choice(len(keys), size=n, p=pr / pr.sum())
    for j, b in enumerate(pats["order"]):
        miss = np.array([keys[i][j] == "0" for i in draw])
        for c in A["blocks"][b]:
            if c in S:
                S.loc[miss, c] = np.nan
    S["hippocampus_icv_ratio"] = 1000 * S.hippocampus_volume_mm3 / S.brain_mask_volume_mm3
    S = S[A["columns"]]
    OUT.mkdir(parents=True, exist_ok=True)
    S.to_csv(OUT / "adni_pet_cohort.csv", index=False)
    shutil.copy(P3 / "experiments/1_sequential_agent/imaging_test_beds/data/null_tables/perm_01/metadata.json", OUT / "metadata.json")
    # checks against the aggregates
    codes = S.copy()
    for c, m in A["marginals"].items():
        if m["kind"] == "categorical":
            codes[c] = S[c].map({x: i for i, x in enumerate(m["levels"])})
    Zs = pd.DataFrame({c: pd.Series(nscore(codes[c].dropna().to_numpy(float)), index=codes[c].dropna().index)
                       for c in cc}, index=S.index)
    dR = np.abs(Zs.corr(min_periods=30).fillna(0).to_numpy() - np.array(A["corr"]))
    worst = []                       # max |F_syn(q_p) - p| over the quantile grid (KS-type, probability scale)
    for c, m in A["marginals"].items():
        if m["kind"] == "continuous" and np.ptp(m["q"]) > 0:
            x = np.sort(S[c].dropna().to_numpy())
            worst.append((np.max(np.abs(np.searchsorted(x, m["q"], side="right") / len(x) - np.array(m["p"]))), c))
    tau = S.tau_temporal_metaroi_suvr.notna().mean()
    print(f"synthetic D: n {n}, columns {S.shape[1]}; eigenvalues clipped {nclip}; |corr diff| median "
          f"{np.median(dR[np.triu_indices_from(dR, 1)]):.3f}, max {dR.max():.3f}; continuous marginals max |CDF diff| "
          f"{max(worst)[0]:.3f} ({max(worst)[1]}); tau available {tau:.2f}; amyloid available "
          f"{S.amyloid_cortical_composite_suvr.notna().mean():.2f} -> {OUT.relative_to(P3)}")


if __name__ == "__main__":
    main()
