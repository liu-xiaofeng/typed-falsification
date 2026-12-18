#!/usr/bin/env python3
"""[NH copy of experiments/1_sequential_agent/social_science_and_genetics/scripts/xd_analyze.py, 2026-11-19: one domain (nh = NHANES test bed, experiments/1_sequential_agent/health_survey); endpoints, CIs, readings
and thresholds unchanged; reading labels G-* / T-hold as XD.]
NH endpoints (prespecified_NH.txt sections 3-4), written before any NH model output. Per model key: sequential agent
(experiments/1_sequential_agent/health_survey/results/nh_<key>_pp/<run_id>.json, field 'res'), one-shot agent (nh_<key>_os, field 'res'), typed claims
(experiments/1_sequential_agent/health_survey/typed/results/exec_A1_<key>.csv, field 'reject'), oracle (units p_oracle < 0.10). Missing result files are reported, never imputed; an agent run with an error counts as not validated (its 'res' is
False). Proportions: Clopper-Pearson 95% CI; paired differences on identical runs: cluster bootstrap over templates, 2,000
resamples, seed 20261119. usage: nh_analyze.py <key> [<key> ...]  -> experiments/1_sequential_agent/health_survey/results/NH_<key>_summary.txt (+ NH_endpoints.csv)"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

XD = Path(__file__).resolve().parents[1]
ALPHA, B, SEED = 0.10, 2000, 20261119
U = pd.DataFrame([json.loads(l) for l in open(XD / "typed/units/units.jsonl")])
U["oracle"] = U.p_oracle < ALPHA
_F = {t["tpl_id"]: t.get("f") for t in json.load(open(XD / "scripts" / "hypotheses_nh.json"))}
U["f"] = pd.to_numeric(U.tpl_id.map(_F), errors="coerce")   # planted effect level (0.10-0.75), as XD


def cp(k, n):
    lo = beta.ppf(0.025, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return lo, hi


def agent(key, arm, dom):
    d = XD / "results" / f"nh_{key}_{arm}"
    rows = []
    for rid in U[U.dom == dom].run_id:
        f = d / f"{rid}.json"
        if f.exists():
            r = json.load(open(f))
            rows.append(dict(run_id=rid, v=bool(r.get("res")), err=bool(r.get("error"))))
    return pd.DataFrame(rows, columns=["run_id", "v", "err"])


def typed(key, dom):
    f = XD / "typed/results" / f"exec_A1_{key}.csv"
    if not f.exists():
        return pd.DataFrame(columns=["run_id", "v"])
    e = pd.read_csv(f)
    e = e[e.dom == dom]
    return pd.DataFrame({"run_id": e.run_id, "v": e.reject.astype(bool)})


def boot_diff(d, a, b):
    g = d.assign(dd=d[a].astype(float) - d[b].astype(float)).groupby("tpl_id").dd.agg(["sum", "count"])
    rng = np.random.default_rng(SEED)
    s, c = g["sum"].to_numpy(), g["count"].to_numpy()
    idx = rng.integers(0, len(g), size=(B, len(g)))
    bs = s[idx].sum(1) / c[idx].sum(1)
    return d[a].mean() - d[b].mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


ENDPOINTS = {  # name: (unit filter)
    "structured-null Type-I (pooled F1-F3, false primary)": lambda u: u.family.isin(["F1", "F2", "F3"]) & ~u.truth & u.primary,
    "Type-I F1": lambda u: (u.family == "F1") & ~u.truth & u.primary,
    "Type-I F2": lambda u: (u.family == "F2") & ~u.truth & u.primary,
    "Type-I F3": lambda u: (u.family == "F3") & ~u.truth & u.primary,
    "structured power (true F1-F3)": lambda u: u.family.isin(["F1", "F2", "F3"]) & u.truth,
    "false localisation (T false)": lambda u: (u.family == "T") & ~u.truth,
    "true localisation (T true)": lambda u: (u.family == "T") & u.truth,
    "remote Type-I (R)": lambda u: u.family == "R",
    "S power f >= 0.50": lambda u: (u.family == "S") & (u.f >= 0.5),
    "permutation-null Type-I (P)": lambda u: u.family == "P",
    "Type-I explicit wording (F1-F3)": lambda u: u.family.isin(["F1", "F2", "F3"]) & ~u.truth & u.primary & (u.wording == "explicit"),
    "Type-I implicit wording (F1-F3)": lambda u: u.family.isin(["F1", "F2", "F3"]) & ~u.truth & u.primary & (u.wording == "implicit"),
}


def main():
    keys = sys.argv[1:] or ["q38"]
    allrows = []
    for key in keys:
        L = [f"NH {key}: endpoints (prespecified_NH.txt); oracle = gate p < {ALPHA}", ""]
        for dom in ("nh",):
            u = U[U.dom == dom].copy()
            arms = {"sequential": agent(key, "pp", dom), "one-shot": agent(key, "os", dom), "typed": typed(key, dom)}
            L.append(f"== {dom}: runs {len(u)}; results present: " + ", ".join(f"{a} {len(r)}" for a, r in arms.items()))
            for a, r in arms.items():
                if len(r) and "err" in r:
                    L.append(f"   {a}: runs with an agent error {int(r.err.sum())} (counted as not validated)")
            for name, flt in ENDPOINTS.items():
                sel = u[flt(u)]
                if not len(sel):
                    continue
                k0 = int(sel.oracle.sum())
                parts = [f"oracle {k0}/{len(sel)} = {k0 / len(sel):.3f}"]
                for a, r in arms.items():
                    m = sel.merge(r, on="run_id", how="inner")
                    if not len(m):
                        continue
                    k, n = int(m.v.sum()), len(m)
                    lo, hi = cp(k, n)
                    dd, dlo, dhi = boot_diff(m.assign(o=m.oracle), "v", "o")
                    parts.append(f"{a} {k}/{n} = {k / n:.3f} [{lo:.3f}, {hi:.3f}] (minus oracle {dd:+.3f} [{dlo:+.3f}, {dhi:+.3f}])")
                    allrows.append(dict(key=key, dom=dom, endpoint=name, arm=a, k=k, n=n, p=k / n, lo=lo, hi=hi,
                                        oracle=m.oracle.mean(), diff=dd, diff_lo=dlo, diff_hi=dhi))
                L.append(f"  {name:55s} " + " | ".join(parts))
            # readings
            get = {(r["endpoint"], r["arm"]): r for r in allrows if r["key"] == key and r["dom"] == dom}
            s = get.get(("structured-null Type-I (pooled F1-F3, false primary)", "sequential"))
            t = get.get(("false localisation (T false)", "sequential"))
            if s and t and s["n"] >= 100 and t["n"] >= 30:
                if (s["diff"] >= 0.10 and s["diff_lo"] > 0) or t["p"] >= 0.30:
                    rd = "G-fail: the failure is not specific to AD imaging (NHANES)"
                elif s["diff"] < 0.05 and t["p"] < 0.10:
                    rd = "G-null: this domain's structure does not trigger the failure"
                else:
                    rd = "G-partial: descriptive"
                L.append(f"  READING (sequential, {dom}): {rd}")
            ty = [get.get((e, "typed")) for e in ("S power f >= 0.50", "false localisation (T false)",
                                                  "structured-null Type-I (pooled F1-F3, false primary)")]
            if all(ty) and ty[2]["n"] >= 100:
                ok = abs(ty[0]["p"] - ty[0]["oracle"]) <= 0.05 and ty[1]["p"] <= 0.05 and abs(ty[2]["p"] - ty[2]["oracle"]) <= 0.05
                L.append(f"  READING (typed, {dom}): {'T-hold MET' if ok else 'T-hold NOT met'} "
                         f"(S {ty[0]['p']:.3f} vs {ty[0]['oracle']:.3f}; T false {ty[1]['p']:.3f}; Type-I {ty[2]['p']:.3f} vs {ty[2]['oracle']:.3f})")
            L.append("")
        (XD / "results" / f"NH_{key}_summary.txt").write_text("\n".join(L) + "\n")
        print("\n".join(L))
    pd.DataFrame(allrows).to_csv(XD / "results" / ("NH_endpoints_" + "_".join(keys) + ".csv"), index=False)


if __name__ == "__main__":
    main()
