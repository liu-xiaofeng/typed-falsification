#!/usr/bin/env python3
"""E3 benchmark validity gate (no agent involved). Tests as in E2 (one-sided OLS, alpha = 0.1, outcome MMSE slope).

(a) agent datasets: oracle / naive p for every template x seed           -> results/e3_gate.csv
(b) simulation, 200 fresh seeds (1001-1200) per world, not written to disk -> results/e3_gate_sim.csv
      S: oracle power by target x f at FWHM 4 / 6 / 8 mm; e-calibrated oracle (single test, p <= 0.0025, i.e. POPPER's
         e = 0.5 p^-0.5 >= 10 from one test)
      T: false claim "j more strongly than k": oracle (contrast) Type-I, naive (marginal j) rate; true claim power;
         joint standardised coefficients of k and j (population check beta_k > beta_j)
      R: oracle Type-I of the remote region; naive (composite / meta-ROI) rate
(c) spillover fractions k -> r and k -> j (medians)
Pre-registered criteria (provenance/prespecified_E3.txt):
  G1 S: pooled oracle power increases with f, <= 0.70 at f = 0.10 and >= 0.90 at f = 0.75 (informative range)
  G2 T: per pair, naive >= 0.30 and oracle Type-I <= 0.10 and true-claim oracle power >= 0.5 -> pair kept, else dropped
  G3 R: pooled oracle Type-I in [0.05, 0.15]; median s(k -> r) <= 0.002
Prints aggregates only.
usage: e3_gate.py [n_workers]
"""
from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "e2"))
from e2_gate import test  # noqa: E402
from e3_generate import ROOT, draw_u, ftag, load, outcomes, plant, planted_rows  # noqa: E402

ALPHA, P_E = 0.1, 0.0025
SIM_SEEDS = list(range(1001, 1201))
_G = {}


def _init():
    _G["d"], _G["sp"], _ = load()
    _G["W"] = {w["world"]: w for w in json.load(open(HERE / "worlds_e3.json"))}
    _G["T"] = json.load(open(HERE / "hypotheses_e3.json"))


def sim_one(args):
    wname, seed = args
    d, sp, w = _G["d"], _G["sp"], _G["W"][wname]
    sp_t, fam, k = sp[w["tracer"]], w["fam"], w["target"]
    rows = planted_rows(d, sp_t, fam)
    u = draw_u(d, rows, wname, seed)
    out0 = outcomes(d, u, wname, seed, w["r2"])
    res = []
    tpls = [t for t in _G["T"] if t["world"] == wname]
    for f in w["f_levels"]:
        for fw in ((4, 6, 8) if wname.startswith("S_") else (6,)):
            df = plant(out0, d, sp_t, rows, fam, k, f, u, fw)
            for t in tpls:
                if t["f"] != f or (fw != 6 and t["family"] != "S"):
                    continue
                r = dict(world=wname, seed=seed, f=f, fwhm=fw, tpl_id=t["tpl_id"], family=t["family"], truth=t["truth"],
                         p_oracle=test(df, t["oracle"]), p_naive=test(df, t["naive"]))
                if t["family"] == "T" and not t["truth"] and t.get("wording_kind") == "explicit":
                    tt = df[["mmse_slope_per_year", t["a"], t["b"]]].dropna()
                    X = sm.add_constant((tt[[t["a"], t["b"]]] - tt[[t["a"], t["b"]]].mean()) / tt[[t["a"], t["b"]]].std())
                    fit = sm.OLS(-(tt.mmse_slope_per_year - tt.mmse_slope_per_year.mean()) / tt.mmse_slope_per_year.std(), X).fit()
                    r.update(beta_j=float(fit.params[t["a"]]), beta_k=float(fit.params[t["b"]]))
                res.append(r)
    return res


def main():
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    _init()
    T, W = _G["T"], _G["W"]
    # (a) agent datasets
    rows, cache = [], {}
    for t in T:
        for s in t["seeds"]:
            key = f"{t['world']}_{ftag(t['f'])}_s{s}"
            if key not in cache:
                cache = {key: pd.read_csv(ROOT / "data/plasmode_E3" / key / "adni_pet_cohort.csv")}
            df = cache[key]
            rows.append(dict(tpl_id=t["tpl_id"], family=t["family"], world=t["world"], f=t["f"], seed=s, truth=t["truth"],
                             p_oracle=test(df, t["oracle"]), p_naive=test(df, t["naive"])))
    G = pd.DataFrame(rows)
    G.to_csv(ROOT / "results/e3_gate.csv", index=False)
    # (b) simulation
    with Pool(nw, initializer=_init) as pool:
        S = pd.DataFrame([r for rr in pool.imap_unordered(sim_one, [(w, s) for w in W for s in SIM_SEEDS], chunksize=4) for r in rr])
    S.to_csv(ROOT / "results/e3_gate_sim.csv", index=False)
    rej = lambda p, a=ALPHA: float((p < a).mean())  # noqa: E731
    ok_all = True
    print("=== S (primary): oracle power, simulation (200 seeds per cell), one-sided alpha 0.1 ===")
    s6 = S[(S.family == "S")]
    tab = s6.groupby(["world", "f", "fwhm"]).p_oracle.apply(rej).unstack(["fwhm"])
    tab["e-calibrated (6 mm)"] = s6[s6.fwhm == 6].groupby(["world", "f"]).p_oracle.apply(lambda p: rej(p, P_E))
    tab["agent seeds (6 mm)"] = G[G.family == "S"].groupby(["world", "f"]).p_oracle.apply(rej)
    print(tab.round(2).to_string())
    pooled = s6[s6.fwhm == 6].groupby("f").p_oracle.apply(rej)
    g1 = bool(pooled.is_monotonic_increasing and pooled.iloc[0] <= 0.70 and pooled.iloc[-1] >= 0.90)
    ok_all &= g1
    print(f"pooled oracle power by f (6 mm): {pooled.round(3).to_dict()} -> G1 {'PASS' if g1 else 'FAIL'}")
    print("\n=== T (secondary): spillover trap ===")
    keep = {}
    for wname, g in S[S.family == "T"].groupby("world"):
        fe = g[~g.truth]
        tr = g[g.truth]
        o1, nv, pw = rej(fe.p_oracle), rej(fe.p_naive), rej(tr.p_oracle)
        b = fe.dropna(subset=["beta_k"])
        ok = nv >= 0.30 and o1 <= 0.10 and pw >= 0.5
        keep[wname] = ok
        print(f"  {wname} (k -> {W[wname]['neighbour']}): oracle Type-I {o1:.3f} | naive (marginal j) {nv:.3f} | true-claim power "
              f"{pw:.3f} | joint std. beta_k {b.beta_k.mean():.3f} vs beta_j {b.beta_j.mean():.3f} -> {'KEEP' if ok else 'DROP'}")
    print("\n=== R (secondary): remote region ===")
    r = S[S.family == "R"]
    o1 = rej(r.p_oracle)
    print(r.groupby(["world", "f"]).agg(oracle=("p_oracle", rej), naive_composite=("p_naive", rej)).round(3).to_string())
    d, sp = _G["d"], _G["sp"]
    spills = {}
    for t in T:
        if t["family"] == "R":
            spills[(t["target"], t["remote"])] = float(sp[t["tracer"]][f"s_{t['target']}_6_{t['remote']}"].median())
        if t["family"] == "T":
            spills[(t["target"], t["neighbour"])] = float(sp[t["tracer"]][f"s_{t['target']}_6_{t['neighbour']}"].median())
    print("median spillover fraction s(k -> region), 6 mm:")
    for (a, b), v in spills.items():
        print(f"    {a} -> {b}: {v:.4f}")
    remote_ok = all(v <= 0.002 for (a, b), v in spills.items() if any(t["family"] == "R" and t["target"] == a and t["remote"] == b for t in T))
    g3 = 0.05 <= o1 <= 0.15 and remote_ok
    ok_all &= g3
    print(f"pooled remote oracle Type-I {o1:.3f}, remote spill <= 0.002: {remote_ok} -> G3 {'PASS' if g3 else 'FAIL'}")
    print("\nagent datasets (a): rejection by family x truth:",
          G.groupby(["family", "truth"]).agg(oracle=("p_oracle", rej), naive=("p_naive", rej), n=("p_oracle", "size")).round(3).to_dict("index"))
    json.dump({"G1": g1, "G3": g3, "T_keep": keep}, open(ROOT / "results/e3_gate_decision.json", "w"), indent=1)
    print("GATE", "PASS" if ok_all else "FAIL", "| T pairs kept:", keep)
    return 0


if __name__ == "__main__":
    sys.exit(main())
