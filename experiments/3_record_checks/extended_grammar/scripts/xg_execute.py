#!/usr/bin/env python3
"""XG step: execute every compiled T record of one typing run on its public DiscoveryBench table, and calibrate each
compiled test on a null version of the SAME table (XG-3). 100 null draws per record (numpy seed 20261119 + record index).
Null per record kind (the 'tested quantity' is replaced, the rest of the table is kept):
  slope / contrast / interaction (base types)  permute the outcome column across rows
  trend                                       permute the outcome across rows (time kept)
  equivalence                                 margin-calibrated: Y* = sqrt(1-m^2) z(perm Y) +- m z(X) (numeric; sign alternates),
                                              binary Y* ~ Bernoulli(expit(logit(mean Y) +- log(1.25) z(X))); rejection = Type-I
  level mean / median                         recentred bootstrap: Y - centre + reference, rows resampled
  level proportion                            Binomial(n, reference) count
  ranking over groups                         least favourable: focal group's values shifted (mean / median) or redrawn
                                              (proportion) to equal the most extreme competitor; rows resampled within group;
                                              count: multinomial with the focal share set to the largest competitor share
  ranking over exposures                      least favourable: joint-model fit with the focal oriented coefficient set to the
                                              largest |competitor| coefficient; residual bootstrap (OLS) / Bernoulli (logit)
  ranking over columns                        least favourable: focal column shifted to the extreme competitor mean; rows resampled
Derive steps are applied first; the null acts on the derived table. Writes results/exec_<exp>.csv (aggregates only:
p values, n, null rejection shares; no data rows). usage: xg_execute.py <exp> [--null 100]"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.dont_write_bytecode = True
XG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(XG / "scripts"))
sys.path.insert(0, str(XG.parents[2] / "experiments/1_sequential_agent/social_science_and_genetics/coverage/scripts"))
import typed_core_db as tc_orig  # noqa: E402
import typed_core_xg as tc  # noqa: E402
from xg_units import units  # noqa: E402

DB = XG.parents[2] / "experiments/1_sequential_agent/imaging_test_beds/popper_bench_data/benchmark/discoverybench/discoverybench/real"
ALPHA, SEED = 0.10, 20261119
_TABLES = {}


def load(dataset, table):
    k = (dataset, table)
    if k not in _TABLES:
        split = "test" if (DB / "test" / dataset).exists() else "train"
        _TABLES[k] = tc.load_table(DB / split / dataset / table)
    return _TABLES[k]


def _expit(x):
    return 1 / (1 + np.exp(-x))


def null_p(spec, d, rng, draw):
    """p of the compiled test on one null version of the (derived) table d"""
    s = {k: v for k, v in spec.items() if k != "derive"}
    k = s["kind"]
    d = d.copy()
    if k in ("slope", "contrast", "interaction", "trend"):
        d[s["y"]] = rng.permutation(d[s["y"]].to_numpy())
        return tc.execute(s, d)["p"]
    if k == "equivalence":
        sub = tc._subset(d, s)
        x = tc._x(sub, s["x"][0]) if s["x"][0][0] == "grp" else tc._fl(sub[s["x"][0][1]])
        if s["y_mode"] == "level_vs":
            sub = sub[sub[s["y"]].isin([s["level"]] + s["versus"])]
            x = x.loc[sub.index]
            y = sub[s["y"]].eq(s["level"]).astype(float)
        else:
            y = tc._fl(sub[s["y"]])
        ok = x.notna() & y.notna()
        sub, x, y = sub[ok].copy(), x[ok], y[ok]
        zx = (x - x.mean()) / x.std()
        sign = 1 if draw % 2 == 0 else -1
        if s["y_mode"] in ("binary", "level_vs"):
            pbar = min(max(y.mean(), 1e-3), 1 - 1e-3)
            ys = (rng.random(len(y)) < _expit(math.log(pbar / (1 - pbar)) + sign * math.log(1.25) * zx.to_numpy())).astype(float)
            if s["y_mode"] == "level_vs":
                sub[s["y"]] = np.where(ys == 1, s["level"], s["versus"][0])
            else:
                sub[s["y"]] = ys
        else:
            m = s["margin"]
            yp = rng.permutation(y.to_numpy())
            sub[s["y"]] = math.sqrt(1 - m * m) * (yp - yp.mean()) / yp.std() + sign * m * zx.to_numpy()
        s2 = dict(s, population=None, window=None)
        return tc.execute(s2, sub)["p"]
    if k == "level":
        sub = tc._subset(d, s)
        if s["quantity"] == "proportion":
            n = int(tc._cond_ind(sub, s["condition"]).notna().sum())
            x = int(rng.binomial(n, s["reference"]))
            return float(stats.binomtest(x, n, s["reference"], alternative="greater" if s["side"] > 0 else "less").pvalue)
        y = tc._fl(sub[s["y"]]).dropna().to_numpy()
        c = y.mean() if s["quantity"] == "mean" else np.median(y)
        ys = rng.choice(y - c + s["reference"], size=len(y), replace=True)
        if s["window"]:
            t = pd.DataFrame({s["window"][0]: np.arange(len(ys), dtype=float), s["y"]: ys})
            s2 = dict(s, population=None, window=(s["window"][0], None, None))
        else:
            t = pd.DataFrame({s["y"]: ys})
            s2 = dict(s, population=None, window=None)
        return tc.execute(s2, t)["p"]
    if k == "rank_groups":
        sub = tc._subset(d, s).dropna(subset=s["by"]).copy()
        for b in s["by"]:
            if b in tc.BINARY:
                sub[b] = tc._fl(sub[b]).map({1.0: "1", 0.0: "0"})
        sub = sub.dropna(subset=s["by"])
        key = sub[s["by"]].astype(str).agg("|".join, axis=1)
        focal = "|".join("1" if (b in tc.BINARY and f in tc._TRUE) else "0" if (b in tc.BINARY and f in tc._FALSE) else f
                         for b, f in zip(s["by"], s["focal"]))
        if s["quantity"] == "count":
            sizes = key.value_counts()
            comps = [g for g in sizes.index if g != focal and sizes[g] >= tc.MIN_GROUP_N]
            p = (sizes / sizes.sum()).to_dict()
            ext = max(p[g] for g in comps) if s["side"] > 0 else min(p[g] for g in comps)
            p[focal] = ext
            labs = list(p)
            pr = np.array([p[g] for g in labs])
            draw_ = rng.choice(labs, size=int(sizes.sum()), p=pr / pr.sum())
            t = pd.DataFrame({b: [x.split("|")[i] for x in draw_] for i, b in enumerate(s["by"])})
            return tc.execute(dict(s, population=None), t)["p"]
        sub["_y"] = tc._fl(sub[s["y"]])
        sub, key = sub[sub["_y"].notna()], key[sub["_y"].notna()]
        sizes = key.value_counts()
        comps = [g for g in sizes.index if g != focal and sizes[g] >= tc.MIN_GROUP_N]
        stat = (lambda v: v.mean()) if s["quantity"] in ("mean", "proportion") else (lambda v: v.median())
        vals = {g: stat(sub.loc[key == g, "_y"]) for g in comps}
        target = max(vals.values()) if s["side"] > 0 else min(vals.values())
        parts = []
        for g in [focal] + comps:
            v = sub.loc[key == g, "_y"].to_numpy()
            if g == focal:
                if s["quantity"] == "proportion":
                    v = (rng.random(len(v)) < target).astype(float)
                else:
                    v = v - stat(pd.Series(v)) + target
            v = rng.choice(v, size=len(v), replace=True)
            labs = g.split("|")
            parts.append(pd.DataFrame({**{b: labs[i] for i, b in enumerate(s["by"])}, s["y"]: v}))
        return tc.execute(dict(s, population=None), pd.concat(parts, ignore_index=True))["p"]
    if k == "rank_columns":
        sub = tc._subset(d, s)
        cols = s["focal"] + s["competitors"]
        t = pd.DataFrame({c: tc._fl(sub[c]) for c in cols})
        if s["window"]:
            t[s["window"][0]] = tc._fl(sub[s["window"][0]])
        t = t.dropna(subset=cols)
        means = {c: t[c].mean() for c in s["competitors"]}
        target = max(means.values()) if s["side"] > 0 else min(means.values())
        for f in s["focal"]:
            t[f] = t[f] - t[f].mean() + target
        t = t.iloc[rng.integers(0, len(t), len(t))].reset_index(drop=True)
        if s["window"]:
            t[s["window"][0]] = np.arange(len(t), dtype=float)
            s2 = dict(s, population=None, window=(s["window"][0], None, None))
        else:
            s2 = dict(s, population=None)
        return tc.execute(s2, t)["p"]
    if k == "rank_exposures":
        import statsmodels.api as sm
        sub = tc._subset(d, s)
        names = [x[1] for x in s["focal"] + s["competitors"]]
        t = pd.DataFrame({c: tc._fl(sub[c]) for c in names})
        t["_y"] = tc._fl(sub[s["y"]])
        for a in s["adjust"]:
            t[a] = tc._fl(sub[a]) if a not in tc.CATEGORICAL else sub[a]
        t = t.dropna()
        X = pd.DataFrame({c: (t[c] - t[c].mean()) / t[c].std() for c in names})
        Xc = sm.add_constant(X, has_constant="add")
        logit = s["y_mode"] == "binary"
        fit = sm.Logit(t["_y"], Xc).fit(disp=0, maxiter=200) if logit else sm.OLS(t["_y"], Xc).fit()
        b = fit.params.copy()
        nf = len(s["focal"])
        m = max(abs(b[c]) for c in names[nf:])
        for i, c in enumerate(names[:nf]):
            b[c] = s["s"][i] * m
        eta = Xc.to_numpy() @ b.to_numpy()
        if logit:
            ys = (rng.random(len(eta)) < _expit(eta)).astype(float)
        else:
            ys = eta + rng.choice(fit.resid.to_numpy(), size=len(eta), replace=True)
        t2 = t.copy()
        t2[s["y"]] = ys
        return tc.execute(dict(s, population=None), t2)["p"]
    raise ValueError(k)


def records_of(run):
    """strict-T units only: [(claim index, table, record)] or None"""
    fin = run["final"]
    claims = (fin.get("parsed") or {}).get("atomic_claims") or []
    checks = fin.get("checks") or []
    if not claims or len(checks) != len(claims):
        return None
    if not all(c.get("class") == "T" and ch.get("ok") for c, ch in zip(claims, checks)):
        return None
    return [(i, c.get("table"), c.get("record")) for i, c in enumerate(claims)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp")
    ap.add_argument("--null", type=int, default=100)
    a = ap.parse_args()
    arm = a.exp.split("_")[0]
    comp = tc if arm == "extended" else tc_orig
    byid = {u["unit_id"]: u for u in units()}
    rows, ridx = [], 0
    for f in sorted((XG / "runs" / a.exp).glob("*.json")):
        run = json.load(open(f))
        recs = records_of(run)
        if recs is None:
            continue
        u = byid[run["unit_id"]]
        tabs = {t["name"]: t for t in u["dictionary"]}
        for i, table, rec in recs:
            ridx += 1
            r = dict(unit_id=u["unit_id"], dataset=u["dataset"], k=i, type=rec.get("type"), kind=None, p=None, n=None,
                     err=None, null_reject=None, null_ok=0)
            try:
                cols = comp.configure(tabs[table])
                spec = comp.compile_record(rec, "A1", cols)
                r["kind"] = spec["kind"]
                cols = tc.configure(tabs[table])          # the XG module executes both arms (base part is identical)
                df = load(u["dataset"], table)
                out = tc.execute(spec, df)
                r["p"], r["n"] = out["p"], out["n"]
                dd = tc.apply_derive(df, spec["derive"]) if spec.get("derive") else df
                rng = np.random.default_rng(SEED + ridx)
                rej = ok = 0
                for b in range(a.null):
                    try:
                        rej += null_p(spec, dd, rng, b) < ALPHA
                        ok += 1
                    except (tc.NotEstimable, ValueError, np.linalg.LinAlgError, ZeroDivisionError):
                        pass
                r["null_ok"] = ok
                r["null_reject"] = rej / ok if ok else None
            except Exception as e:  # noqa: BLE001
                r["err"] = type(e).__name__ + ": " + str(e)[:120]
            rows.append(r)
    out = pd.DataFrame(rows)
    (XG / "results").mkdir(exist_ok=True)
    out.to_csv(XG / "results" / f"exec_{a.exp}.csv", index=False)
    print(f"{a.exp}: records {len(out)}; executed {int(out.p.notna().sum()) if len(out) else 0}; "
          f"errors {int(out.err.notna().sum()) if len(out) else 0}")


if __name__ == "__main__":
    main()
