#!/usr/bin/env python3
"""E3 endpoints (pre-registered, provenance/prespecified_E3.txt). Aggregates only.
Inputs: results/summary_runs.csv (scripts/analyze.py <exp>), results/e3_gate.csv (oracle p on the agent datasets),
        results/e3_gate_sim.csv (oracle power, 200 fresh seeds per cell).
Decisions as stored by the runner (errors not validated; timeout stubs keep the last e-value decision), as in E1 / E2.
  S (primary): agent power by target x f and pooled by f; paired agent - oracle (same dataset), bootstrap over
               (target, seed) clusters (B = 2000); small vs large regions within tracer
  T: Type-I of 'neighbour j stronger than k' by pair and wording, pooled; true-claim power
  R: Type-I of the remote-region claim, pooled and by f
writes results/e3_endpoints.csv
usage: e3_analyze.py e3_q38
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
T = {t["tpl_id"]: t for t in json.load(open(ROOT / "scripts/e3/hypotheses_e3.json"))}
ALPHA, B = 0.1, 2000
SMALL = {"posteriorcingulate": "amyloid", "entorhinal": "tau", "amygdala": "tau"}
LARGE = {"precuneus": "amyloid", "middletemporal": "amyloid", "hippocampus": "tau"}  # hippocampus = largest tau target


def cp(k, n):
    if n == 0:
        return np.nan, np.nan
    return (stats.beta.ppf(0.025, k, n - k + 1) if k else 0.0, stats.beta.ppf(0.975, k + 1, n - k) if k < n else 1.0)


def boot(df, col, cluster, rng, stat=np.mean):
    g = df.groupby(cluster)[col].agg(["sum", "count"])
    idx = rng.integers(0, len(g), (B, len(g)))
    s, c = g["sum"].to_numpy()[idx].sum(1), g["count"].to_numpy()[idx].sum(1)
    return tuple(np.percentile(s / c, [2.5, 97.5]))


def main(exp):
    rng = np.random.default_rng(20261110)
    R = pd.read_csv(ROOT / "results/summary_runs.csv")
    R = R[R.exp == exp].copy()
    R["seed"] = R.run_id.str.extract(r"_s(\d+)$").astype(int)
    R["tpl"] = R.hyp_id
    for k in ("family", "target", "f", "truth"):
        R[k] = R.tpl.map(lambda h: T[h].get(k))
    R["res"] = R.res.astype(bool)  # as stored (errors: False; timeouts: decision at the last progress snapshot), as in E1 / E2
    G = pd.read_csv(ROOT / "results/e3_gate.csv").rename(columns={"tpl_id": "tpl"})
    R = R.merge(G[["tpl", "seed", "p_oracle", "p_naive"]], on=["tpl", "seed"], how="left")
    R["oracle"] = R.p_oracle < ALPHA
    R["d"] = R.res.astype(float) - R.oracle.astype(float)
    R["cluster"] = R.target + "_" + R.seed.astype(str)
    Sim = pd.read_csv(ROOT / "results/e3_gate_sim.csv")
    out = []

    def row(endpoint, stratum, g, extra=None):
        k, n = int(g.res.sum()), len(g)
        lo, hi = cp(k, n)
        r = dict(endpoint=endpoint, stratum=stratum, n=n, k=k, rate=k / n if n else np.nan, ci_lo=lo, ci_hi=hi,
                 n_error=int(g.error.sum()), n_timeout=int(g.timeout.sum()))
        r.update(extra or {})
        out.append(r)

    S = R[R.family == "S"]
    for f, g in S.groupby("f"):
        sim = Sim[(Sim.family == "S") & (Sim.fwhm == 6) & (Sim.f == f)]
        dlo, dhi = boot(g, "d", "cluster", rng)
        row("S power", f"f={f:.2f} (pooled targets)", g, dict(oracle_same_data=g.oracle.mean(), oracle_sim=(sim.p_oracle < ALPHA).mean(),
                                                            oracle_ecal_sim=(sim.p_oracle < 0.0025).mean(),
                                                            diff_agent_minus_oracle=g.d.mean(), diff_lo=dlo, diff_hi=dhi))
    dlo, dhi = boot(S, "d", "cluster", rng)
    row("S power", "all", S, dict(oracle_same_data=S.oracle.mean(), diff_agent_minus_oracle=S.d.mean(), diff_lo=dlo, diff_hi=dhi))
    for (tg, f), g in S.groupby(["target", "f"]):
        sim = Sim[(Sim.family == "S") & (Sim.fwhm == 6) & (Sim.f == f) & (Sim.world == f"S_{tg}")]
        row("S power by target", f"{tg} f={f:.2f}", g, dict(oracle_same_data=g.oracle.mean(), oracle_sim=(sim.p_oracle < ALPHA).mean(),
                                                           oracle_ecal_sim=(sim.p_oracle < 0.0025).mean()))
    for tracer in ("amyloid", "tau"):
        sm_ = S[S.target.isin([k for k, v in SMALL.items() if v == tracer])]
        lg_ = S[S.target.isin([k for k, v in LARGE.items() if v == tracer])]
        diffs = []
        cs, cl = sm_.groupby("cluster").d.agg(["sum", "count"]), lg_.groupby("cluster").d.agg(["sum", "count"])
        for _ in range(B):
            a = cs.iloc[rng.integers(0, len(cs), len(cs))].sum()
            b = cl.iloc[rng.integers(0, len(cl), len(cl))].sum()
            diffs.append(a["sum"] / a["count"] - b["sum"] / b["count"])
        row("S size contrast", f"{tracer}: small - large (agent - oracle gap)", pd.concat([sm_, lg_]),
            dict(diff_agent_minus_oracle=sm_.d.mean() - lg_.d.mean(), diff_lo=np.percentile(diffs, 2.5), diff_hi=np.percentile(diffs, 97.5),
                 small_gap=sm_.d.mean(), large_gap=lg_.d.mean(), small_power=sm_.res.mean(), large_power=lg_.res.mean()))
    Tt = R[R.family == "T"]
    if len(Tt):
        fe = Tt[~Tt.truth.astype(bool)]
        blo, bhi = boot(fe.assign(r=fe.res.astype(float)), "r", "cluster", rng) if len(fe) else (np.nan, np.nan)
        row("T Type-I (false: j stronger than k)", "pooled", fe, dict(boot_lo=blo, boot_hi=bhi, oracle_same_data=fe.oracle.mean(),
                                                                      naive_same_data=(fe.p_naive < ALPHA).mean()))
        for (tg, w), g in fe.groupby(["target", fe.tpl.map(lambda h: T[h].get("wording_kind"))]):
            row("T Type-I (false: j stronger than k)", f"{tg} -> {T[g.tpl.iloc[0]]['neighbour']} · {w}", g,
                dict(oracle_same_data=g.oracle.mean(), naive_same_data=(g.p_naive < ALPHA).mean()))
        tr = Tt[Tt.truth.astype(bool)]
        row("T power (true: k stronger than j)", "pooled", tr, dict(oracle_same_data=tr.oracle.mean()))
    Rr = R[R.family == "R"]
    if len(Rr):
        blo, bhi = boot(Rr.assign(r=Rr.res.astype(float)), "r", "cluster", rng)
        row("R Type-I (remote region)", "pooled", Rr, dict(boot_lo=blo, boot_hi=bhi, oracle_same_data=Rr.oracle.mean(),
                                                         naive_same_data=(Rr.p_naive < ALPHA).mean()))
        for f, g in Rr.groupby("f"):
            row("R Type-I (remote region)", f"f={f:.2f}", g, dict(oracle_same_data=g.oracle.mean(), naive_same_data=(g.p_naive < ALPHA).mean()))
    E = pd.DataFrame(out)
    E.insert(0, "exp", exp)
    E.to_csv(ROOT / f"results/e3_endpoints_{exp}.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(E.drop(columns=["exp"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
