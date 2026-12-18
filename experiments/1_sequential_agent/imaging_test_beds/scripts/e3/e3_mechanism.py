#!/usr/bin/env python3
"""E3 mechanisms (pre-registered as descriptive secondary endpoints, prespecified_E3.txt). Aggregates only.

Inputs: results/summary_runs.csv, results/summary_subtests.csv (scripts/analyze.py), scripts/e3/hypotheses_e3.json.
For every implemented sub-test: which regional columns of the tracer the executed code used
  (target k, neighbour j, composite / meta-ROI, other ROIs) and whether k and j appear in the same code (joint model).
Crossing sub-test = the first sub-test at which the running product of e = 0.5 p^-0.5 reaches 10 (POPPER's rule).
  T false claims: what the crossing sub-test used (j only / k only / j and k / composite ...)
  S: misses vs hits — n tests, relevance-checker rejections, whether any test used k, smallest p, final e-value
writes results/e3_mechanism_<exp>.csv
usage: e3_mechanism.py e3_q38
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
T = {t["tpl_id"]: t for t in json.load(open(ROOT / "scripts/e3/hypotheses_e3.json"))}
COMP = {"AV45": "amyloid_cortical_composite_suvr", "AV1451": "tau_temporal_metaroi_suvr"}
PFX = {"AV45": "amyloid_suvr_", "AV1451": "tau_suvr_"}


def kind(cols, t):
    k = PFX[t["tracer"]] + t["target"]
    j = PFX[t["tracer"]] + t["neighbour"] if t.get("neighbour") else None
    comp = COMP[t["tracer"]]
    roi = {c for c in cols if c.startswith(PFX[t["tracer"]])}
    uk, uj, uc = k in cols, (j in cols) if j else False, comp in cols
    other = roi - {k, j}
    if uj and uk:
        lab = "j and k (joint)"
    elif uj:
        lab = "j only" if not uc else "j + composite"
    elif uk:
        lab = "k only" if not uc else "k + composite"
    elif uc:
        lab = "composite only"
    elif other:
        lab = "other ROI only"
    else:
        lab = "no tracer ROI"
    return lab, uk, uj, uc, len(other)


def main(exp):
    R = pd.read_csv(ROOT / "results/summary_runs.csv", low_memory=False)
    S = pd.read_csv(ROOT / "results/summary_subtests.csv", low_memory=False)
    R, S = R[R.exp.eq(exp)].copy(), S[S.exp.eq(exp)].copy()
    R["tpl"] = R.hyp_id.str.split("_").str[0]
    S["tpl"] = S.hyp_id.str.split("_").str[0]
    S["cols"] = S.cols_used.fillna("").str.split(";").map(set)
    lab = S.apply(lambda s: kind(s.cols, T[s.tpl]), axis=1, result_type="expand")
    S[["use", "uk", "uj", "uc", "n_other"]] = lab
    S = S.sort_values(["run_id", "attempt"])
    S["e"] = np.where(S.p.between(0, 1, inclusive="right"), 0.5 * S.p.clip(lower=1e-300) ** -0.5, 1.0)
    S["cum_e"] = S.groupby("run_id").e.cumprod()
    S["crossing"] = S.cum_e.ge(10) & S.groupby("run_id").cum_e.shift(1).fillna(1).lt(10)
    out = []

    def add(block, stratum, **kw):
        out.append(dict(block=block, stratum=stratum, **kw))

    # ---- T: false claims
    for fam_truth, name in ((False, "T false (j stronger than k)"), (True, "T true (k stronger than j)")):
        rt = R[R.family.eq("T") & R.truth.eq(fam_truth)]
        st = S[S.run_id.isin(rt.run_id)]
        add(name, "runs", n=len(rt), rejected=int(rt.res.sum()), mean_tests=round(rt.n_tests.mean(), 2),
            any_joint_jk=round(st.groupby("run_id").apply(lambda g: (g.uk & g.uj).any()).reindex(rt.run_id, fill_value=False).mean(), 3))
        for u, n in st.use.value_counts().items():
            add(name, f"all sub-tests: {u}", n=int(n), share=round(n / len(st), 3))
        cr = st[st.crossing]
        for u, n in cr.use.value_counts().items():
            add(name, f"crossing sub-test: {u}", n=int(n), share=round(n / max(len(cr), 1), 3))
        # how many sub-tests the crossing needed, and p of the crossing sub-test
        if len(cr):
            add(name, "crossing at sub-test # (median)", n=len(cr), value=float(cr.attempt.median()))
            add(name, "single-test crossings (p <= 0.0025)", n=int((cr.attempt == 1).sum()), share=round((cr.attempt == 1).mean(), 3))
    # paired: same T dataset, false vs true claim
    rt = R[R.family.eq("T")].copy()
    rt["pair"] = rt.world + "_" + rt.dataset.astype(str)
    piv = rt.pivot_table(index="dataset", columns="truth", values="res", aggfunc="mean")
    if {True, False} <= set(piv.columns):
        add("T paired", "datasets where false claim rejected more often than true", n=len(piv),
            value=int((piv[False] > piv[True]).sum()), share=round(float((piv[False] > piv[True]).mean()), 3))
        add("T paired", "mean(false rejected) - mean(true rejected)", n=len(piv), value=round(float((piv[False] - piv[True]).mean()), 3))
    # ---- S: misses vs hits
    rs = R[R.family.eq("S")].copy()
    ss = S[S.run_id.isin(rs.run_id)]
    g = ss.groupby("run_id")
    feats = pd.DataFrame({"any_k": g.uk.any(), "any_comp_only": g.use.apply(lambda u: (u == "composite only").any()),
                          "min_p": g.p.min(), "n_sub": g.size(), "n_p_lt_0025": g.p.apply(lambda p: (p <= 0.0025).sum())})
    rs = rs.join(feats, on="run_id")
    rs["n_sub"] = rs.n_sub.fillna(0)
    for fbin, sub in (("f <= 0.25", rs[rs.f <= 0.25]), ("f >= 0.50", rs[rs.f >= 0.5]), ("all", rs)):
        for res, name in ((True, "hit"), (False, "miss")):
            x = sub[sub.res.eq(res)]
            if not len(x):
                continue
            add("S " + name, fbin, n=len(x), mean_tests=round(x.n_tests.mean(), 2),
                any_k=round(x.any_k.fillna(False).mean(), 3), relevance_rejected_mean=round(x.n_relevance_rejected.mean(), 2),
                runs_with_relevance_rejection=round((x.n_relevance_rejected > 0).mean(), 3),
                median_min_p=float(x.min_p.median()), share_min_p_le_0025=round((x.min_p <= 0.0025).mean(), 3),
                median_final_e=float(x.res_stat.median()), n_error=int(x.error.sum()), n_timeout=int(x.timeout.sum()),
                share_5_tests=round((x.n_tests >= 5).mean(), 3))
    # S misses at f >= 0.50: what was tested
    miss = ss[ss.run_id.isin(rs[(rs.f >= 0.5) & ~rs.res].run_id)]
    for u, n in miss.use.value_counts().items():
        add("S miss f>=0.50 sub-tests", u, n=int(n), share=round(n / len(miss), 3))
    o = pd.DataFrame(out)
    o.to_csv(ROOT / f"results/e3_mechanism_{exp}.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 200, "display.max_columns", 20):
        print(o.to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
