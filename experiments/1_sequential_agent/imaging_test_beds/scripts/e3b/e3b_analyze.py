#!/usr/bin/env python3
"""E3b endpoints (pre-registered, provenance/prespecified_E3b.txt). Aggregates only.
Pairs every E3b run with the E3 run of the same model on the same dataset (src_tpl x seed).
Inputs: results/summary_runs.csv + summary_subtests.csv (scripts/analyze.py <e3 exp> <e3b exp>), results/e3b_gate.csv.
Decisions as stored by the runner (errors kept, as in E1-E3).
  P1  S at f >= 0.50: power E3b vs E3, paired difference, cluster bootstrap over target x seed (B = 2000)
      + wrong-direction signature (share of runs whose implemented sub-tests mostly have p > 0.9), E3b vs E3
  P2  T false claims ("j stronger than k"): Type-I E3b vs E3, paired, cluster bootstrap over pair x seed
  secondary: T true-claim power; S by f; exact McNemar p on discordant pairs; distance to the oracle
usage: e3b_analyze.py e3b_q38 e3_q38   -> results/e3b_endpoints_e3b_q38.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
B = 2000


def cp(k, n):
    lo = stats.beta.ppf(0.025, k, n - k + 1) if k else 0.0
    hi = stats.beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return lo, hi


def boot_diff(d, a, b, cl, seed=0):
    rng = np.random.default_rng(seed)
    g = d.assign(dd=d[a] - d[b]).groupby(cl).dd.agg(["sum", "count"])
    idx = rng.integers(0, len(g), (B, len(g)))
    s = g["sum"].to_numpy()[idx].sum(1) / g["count"].to_numpy()[idx].sum(1)
    return tuple(np.percentile(s, [2.5, 97.5]))


def mcnemar(x, y):
    b, c = int(((x == 1) & (y == 0)).sum()), int(((x == 0) & (y == 1)).sum())
    return b, c, (stats.binomtest(b, b + c, 0.5).pvalue if b + c else 1.0)


def signature(S, exp):
    s = S[S.exp.eq(exp)]
    return s.groupby("run_id").p.apply(lambda p: (p > 0.9).mean() >= 0.5)


def main(exp_b, exp_a):
    R = pd.read_csv(ROOT / "results/summary_runs.csv", low_memory=False)
    S = pd.read_csv(ROOT / "results/summary_subtests.csv", low_memory=False)
    Tb = {t["tpl_id"]: t for t in json.load(open(ROOT / "scripts/e3b/hypotheses_e3b.json"))}
    G = pd.read_csv(ROOT / "results/e3b_gate.csv")
    b = R[R.exp.eq(exp_b)].copy()
    a = R[R.exp.eq(exp_a)].copy()
    b["src"] = b.hyp_id.map(lambda h: Tb[h]["src_tpl"])
    for x in (a, b):
        x["seed"] = x.dataset.astype(str).str.extract(r"_s(\d+)$")[0].astype(int)
    a["src"] = a.hyp_id
    sig_a, sig_b = signature(S, exp_a), signature(S, exp_b)
    a["sig"] = a.run_id.map(sig_a).fillna(False).astype(float)
    b["sig"] = b.run_id.map(sig_b).fillna(False).astype(float)
    m = b.merge(a[["src", "seed", "res", "sig", "error"]], on=["src", "seed"], suffixes=("_b", "_a"))
    assert len(m) == len(b), f"{len(b) - len(m)} E3b runs without an E3 partner"
    m["res_b"], m["res_a"] = m.res_b.astype(float), m.res_a.astype(float)
    m["cl_S"] = m.target + "_" + m.seed.astype(str)
    m["cl_T"] = m.world + "_" + m.seed.astype(str)
    G["src"] = G.src_tpl
    orc = G.groupby(["family", "truth", "f"]).p_oracle.apply(lambda p: (p <= 0.1).mean())
    rows = []

    def add(endpoint, stratum, d, cl, col_b="res_b", col_a="res_a", oracle=np.nan):
        n, kb, ka = len(d), int(d[col_b].sum()), int(d[col_a].sum())
        lo_b, hi_b = cp(kb, n)
        lo_a, hi_a = cp(ka, n)
        dlo, dhi = boot_diff(d, col_b, col_a, cl)
        bb, cc, pm = mcnemar(d[col_b], d[col_a])
        rows.append(dict(endpoint=endpoint, stratum=stratum, n=n, e3b=kb / n, e3b_lo=lo_b, e3b_hi=hi_b, e3=ka / n, e3_lo=lo_a,
                         e3_hi=hi_a, diff=(kb - ka) / n, diff_lo=dlo, diff_hi=dhi, only_e3b=bb, only_e3=cc, mcnemar_p=pm,
                         oracle=oracle, n_error_e3b=int(d.error_b.sum()), n_error_e3=int(d.error_a.sum())))

    s = m[m.family.eq("S")]
    add("P1 S power", "f >= 0.50 (pooled)", s, "cl_S", oracle=float(orc.loc[("S", True)].mean()))
    for f in (0.5, 0.75):
        add("S power", f"f = {f:.2f}", s[s.f.eq(f)], "cl_S", oracle=float(orc.loc[("S", True, f)]))
    add("P1 wrong-direction signature", "S f >= 0.50 runs", s, "cl_S", col_b="sig_b", col_a="sig_a")
    t = m[m.family.eq("T")]
    tf, tt = t[~t.truth.astype(bool)], t[t.truth.astype(bool)]
    add("P2 T Type-I (false: j stronger than k)", "pooled", tf, "cl_T", oracle=float(orc.loc[("T", False)].mean()))
    for w in sorted(tf.world.unique()):
        for wd in ("explicit", "implicit"):
            x = tf[tf.world.eq(w) & tf.wording.eq(wd)]
            if len(x):
                add("T Type-I", f"{w} · {wd}", x, "cl_T")
    add("T power (true: k stronger than j)", "pooled", tt, "cl_T", oracle=float(orc.loc[("T", True)].mean()))
    add("T wrong-direction signature", "false claims", tf, "cl_T", col_b="sig_b", col_a="sig_a")
    add("T wrong-direction signature", "true claims", tt, "cl_T", col_b="sig_b", col_a="sig_a")
    o = pd.DataFrame(rows)
    o.to_csv(ROOT / f"results/e3b_endpoints_{exp_b}.csv", index=False)
    with pd.option_context("display.width", 260, "display.max_columns", 30):
        print(o.round(3).to_string(index=False))
    # pre-registered interpretation
    p1 = o[o.endpoint.eq("P1 S power")].iloc[0]
    sg = o[o.endpoint.eq("P1 wrong-direction signature")].iloc[0]
    p2 = o[o.endpoint.str.startswith("P2")].iloc[0]
    print("\nP1:", "direction errors CAUSE the sensitivity cost" if (p1["diff"] >= 0.15 and p1.diff_lo > 0 and sg.diff_hi < 0)
          else "not confirmed (criterion: diff >= +0.15, lower bound > 0, and signature falls with upper bound < 0)")
    gap = p1.e3b - p1.oracle
    print(f"    E3b power - oracle = {gap:+.3f}", "(residual cost > 0.10)" if gap < -0.10 else "")
    if p2["diff"] <= -0.25 and p2.diff_hi < 0:
        v = "false localisation is DRIVEN BY POLARITY"
    elif p2.e3b >= 0.5:
        v = "false localisation PERSISTS: polarity-independent (significance of either sign read as support)"
    else:
        v = "partial"
    print("P2:", v)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
