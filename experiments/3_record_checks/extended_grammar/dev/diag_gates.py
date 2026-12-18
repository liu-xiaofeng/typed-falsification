import sys, math
import numpy as np, pandas as pd, statsmodels.api as sm
from scipy import stats
sys.dont_write_bytecode = True
sys.path.insert(0, 'experiments/3_record_checks/extended_grammar/scripts')
import typed_core_xg as tc
from xg_gates import table
rng = np.random.default_rng(7)
S = 2000
# 1) ranking exposures boundary, current implementation
names = tc.configure(table({"x1": "numeric", "x2": "numeric", "x3": "numeric", "y": "numeric"}))
rec = {"type": "ranking", "over": "exposures", "focal": {"column": "x1", "direction": "higher"},
       "competitors": [{"column": "x2"}, {"column": "x3"}], "outcome": {"column": "y", "direction": "higher"}}
spec = tc.compile_record(rec, "A1", names)
rej = 0; rej_pair = 0
for _ in range(S):
    X = rng.normal(size=(400, 3)); y = 0.3 * X[:, 0] + 0.3 * X[:, 1] + rng.normal(size=400)
    df = pd.DataFrame({"x1": X[:, 0], "x2": X[:, 1], "x3": X[:, 2], "y": y})
    rej += tc.execute(spec, df)["p"] < 0.10
    # unstandardized direct pair test
    fit = sm.OLS(y, sm.add_constant(X)).fit()
    L = np.array([0, 1, -1, 0]); rej_pair += float(stats.t.sf(float(np.squeeze(fit.t_test(L).tvalue)), fit.df_resid)) < 0.10
print(f"rank_exposures boundary: implemented {rej/S:.3f} | raw-scale pair test {rej_pair/S:.3f}  (MC SE {math.sqrt(.09/S):.3f})")
# 2) quadratic trend iid null: HAC normal vs HAC corrected t vs OLS
res = {"hac_norm": 0, "hac_corr_t": 0, "ols_t": 0}
res_lin = dict(res)
for _ in range(S):
    t = np.arange(200.); tz = (t - t.mean()) / t.std(); y = rng.normal(size=200)
    X = sm.add_constant(pd.DataFrame({"t1": tz, "t2": tz**2 - (tz**2).mean()}))
    L = max(1, int(math.floor(4 * (200 / 100.0) ** (2.0 / 9.0))))
    f1 = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": L})
    f2 = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": L, "use_correction": True}, use_t=True)
    f3 = sm.OLS(y, X).fit()
    for nm, f in (("hac_norm", f1), ("hac_corr_t", f2), ("ols_t", f3)):
        res[nm] += (stats.norm.sf(-f.tvalues["t2"]) if nm == "hac_norm" else stats.t.sf(-f.tvalues["t2"], f.df_resid)) < 0.10
        res_lin[nm] += (stats.norm.sf(f.tvalues["t1"]) if nm == "hac_norm" else stats.t.sf(f.tvalues["t1"], f.df_resid)) < 0.10
print("quadratic (inverted_U) iid null:", {k: round(v / S, 3) for k, v in res.items()})
print("linear (increasing) iid null:   ", {k: round(v / S, 3) for k, v in res_lin.items()})
# 3) AR(1) rho .5 n 300 linear with corrected HAC
def ar1(n, rho):
    e = np.empty(n); e[0] = rng.normal()
    for i in range(1, n): e[i] = rho * e[i-1] + math.sqrt(1-rho**2) * rng.normal()
    return e
r1 = r2 = q1 = q2 = 0
for _ in range(S):
    t = np.arange(300.); tz = (t - t.mean()) / t.std(); y = ar1(300, 0.5)
    X = sm.add_constant(pd.DataFrame({"t1": tz, "t2": tz**2 - (tz**2).mean()}))
    L = max(1, int(math.floor(4 * (300 / 100.0) ** (2.0 / 9.0))))
    f1 = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": L})
    f2 = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": L, "use_correction": True}, use_t=True)
    r1 += stats.norm.sf(f1.tvalues["t1"]) < .1; r2 += stats.t.sf(f2.tvalues["t1"], f2.df_resid) < .1
    q1 += stats.norm.sf(-f1.tvalues["t2"]) < .1; q2 += stats.t.sf(-f2.tvalues["t2"], f2.df_resid) < .1
print(f"AR(1) .5 n300 linear: hac_norm {r1/S:.3f} hac_corr_t {r2/S:.3f} | quadratic: hac_norm {q1/S:.3f} hac_corr_t {q2/S:.3f}")
