#!/usr/bin/env python3
"""E3 mechanism check (descriptive, after the main arm): is the agent's decision consistent with a sign / polarity error?
Outcome mmse_slope_per_year: decline = MORE NEGATIVE. "Stronger association with decline" = more negative coefficient.
On each T dataset (Y ~ z(j) + z(k), complete cases) compute aggregate test p-values:
  oracle   : H1 beta_j < beta_k (j more decline than k)          -> the false claim, correctly oriented
  flipped  : H1 beta_j > beta_k (raw coefficient "bigger = stronger") -> polarity error
  j_2sided : beta_j != 0 (j "independently associated", sign ignored)
and on S datasets the marginal slope of k, correct (beta < 0) vs flipped (beta > 0).
Then: Spearman correlation of log p between the agent's crossing / smallest sub-test p and each candidate.
Prints aggregates only (DUA). writes results/e3_mechanism_sign_<exp>.csv
usage: e3_mechanism_sign.py e3_q38
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
Y = "mmse_slope_per_year"
PFX = {"T_precuneus": ("amyloid_suvr_isthmuscingulate", "amyloid_suvr_precuneus"),
       "T_hippocampus": ("tau_suvr_amygdala", "tau_suvr_hippocampus")}
SK = {"posteriorcingulate": "amyloid_suvr_posteriorcingulate", "precuneus": "amyloid_suvr_precuneus",
      "middletemporal": "amyloid_suvr_middletemporal", "entorhinal": "tau_suvr_entorhinal",
      "amygdala": "tau_suvr_amygdala", "hippocampus": "tau_suvr_hippocampus"}


def z(x):
    return (x - x.mean()) / x.std()


def tdata(ds):
    w = ds.rsplit("_f", 1)[0]
    j, k = PFX[w]
    d = pd.read_csv(ROOT / f"data/plasmode_E3/{ds}/adni_pet_cohort.csv", usecols=[Y, j, k]).dropna()
    X = sm.add_constant(pd.DataFrame({"j": z(d[j]), "k": z(d[k])}))
    fit = sm.OLS(d[Y], X).fit()
    c = fit.t_test("j - k = 0")
    t = float(np.squeeze(c.tvalue))
    return dict(dataset=ds, beta_j=fit.params["j"], beta_k=fit.params["k"],
                p_oracle=stats.t.sf(-t, fit.df_resid), p_flipped=stats.t.sf(t, fit.df_resid),
                p_j_2sided=fit.pvalues["j"], p_j_flipped=stats.t.sf(fit.tvalues["j"], fit.df_resid))


def sdata(ds, target):
    x = SK[target]
    d = pd.read_csv(ROOT / f"data/plasmode_E3/{ds}/adni_pet_cohort.csv", usecols=[Y, x]).dropna()
    fit = sm.OLS(d[Y], sm.add_constant(z(d[x]))).fit()
    t = fit.tvalues[x]
    return dict(dataset=ds, p_correct=stats.t.sf(-t, fit.df_resid), p_flipped=stats.t.sf(t, fit.df_resid))


def main(exp):
    R = pd.read_csv(ROOT / "results/summary_runs.csv", low_memory=False)
    S = pd.read_csv(ROOT / "results/summary_subtests.csv", low_memory=False)
    R, S = R[R.exp.eq(exp)], S[S.exp.eq(exp)].sort_values(["run_id", "attempt"])
    S["e"] = np.where(S.p.between(0, 1, inclusive="right"), 0.5 * S.p.clip(lower=1e-300) ** -0.5, 1.0)
    S["cum_e"] = S.groupby("run_id").e.cumprod()
    first = S.groupby("run_id").p.first().rename("p_first")
    pmin = S.groupby("run_id").p.min().rename("p_min")
    out = []
    # ---- T
    rt = R[R.family.eq("T")].join(first, on="run_id").join(pmin, on="run_id")
    TD = pd.DataFrame([tdata(ds) for ds in sorted(rt.dataset.unique())])
    print(f"T datasets n={len(TD)}: share beta_j(slope) > 0 = {(TD.beta_j > 0).mean():.2f}; share beta_k < 0 = {(TD.beta_k < 0).mean():.2f}; "
          f"share |beta_j| > |beta_k| = {(TD.beta_j.abs() > TD.beta_k.abs()).mean():.2f}")
    for c in ("p_oracle", "p_flipped", "p_j_2sided", "p_j_flipped"):
        r = (TD[c] <= 0.0025).mean()
        print(f"  {c:12s} rejects (p <= 0.0025): {r:.3f} | at 0.10: {(TD[c] <= 0.1).mean():.3f}")
        out.append(dict(block="T datasets", stat=f"{c} reject p<=0.0025", value=r, n=len(TD)))
    rt = rt.merge(TD, on="dataset")
    for truth, name in ((False, "false 'j stronger'"), (True, "true 'k stronger'")):
        x = rt[rt.truth.eq(truth)].dropna(subset=["p_first"])
        # for the true claim the candidate tests swap roles: flipped H1 beta_k > beta_j = p_oracle of the false claim
        cand = {"oriented correctly": "p_oracle" if not truth else "p_flipped",
                "polarity flipped": "p_flipped" if not truth else "p_oracle"}
        for lab, c in cand.items():
            rho = stats.spearmanr(np.log10(x.p_first.clip(1e-300)), np.log10(x[c].clip(1e-300))).statistic
            print(f"  T {name}: Spearman(log p first sub-test, log p {lab}) = {rho:.2f} (n {len(x)})")
            out.append(dict(block=f"T {name}", stat=f"spearman first-subtest p vs {lab}", value=rho, n=len(x)))
        print(f"  T {name}: agent rejected {x.res.mean():.3f}; first sub-test p<=0.0025 {(x.p_first <= 0.0025).mean():.3f}, "
              f"p>=0.9 {(x.p_first >= 0.9).mean():.3f}")
    # ---- S: misses at large f vs flipped direction
    rs = R[R.family.eq("S")].join(pmin, on="run_id")
    SD = pd.DataFrame([dict(**sdata(ds, t), target=t) for ds, t in rs[["dataset", "target"]].drop_duplicates().itertuples(index=False)])
    rs = rs.merge(SD[["dataset", "p_correct", "p_flipped"]], on="dataset")
    for fb, x in (("f <= 0.25", rs[rs.f <= 0.25]), ("f >= 0.50", rs[rs.f >= 0.5])):
        for res in (True, False):
            y = x[x.res.eq(res)]
            print(f"S {fb} {'hit ' if res else 'miss'} n={len(y):3d}: median data p correct-dir {y.p_correct.median():.2g}, "
                  f"flipped-dir {y.p_flipped.median():.2g}; agent min sub-test p median {y.p_min.median():.2g}")
            out.append(dict(block=f"S {fb} {'hit' if res else 'miss'}", stat="median agent min p", value=y.p_min.median(), n=len(y)))
    # within the same target x seed (common random numbers), do misses recur across f?
    rs["ts"] = rs.target + "_" + rs.dataset.str.extract(r"_s(\d+)$")[0]
    m = rs.groupby("ts").res.agg(["sum", "count"])
    print("S target x seed clusters by # f-levels rejected (of 4):", m["sum"].value_counts().sort_index().to_dict())
    pd.DataFrame(out).to_csv(ROOT / f"results/e3_mechanism_sign_{exp}.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1])
