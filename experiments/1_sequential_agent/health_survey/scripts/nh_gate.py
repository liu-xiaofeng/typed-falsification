#!/usr/bin/env python3
"""NH validity gates (copy of experiments/1_sequential_agent/social_science_and_genetics/soc/scripts/soc_gate.py with the NH generator; no LLM involved). Aggregates only.

  sim   : simulation gate, >= 200 fresh replicates per world (seeds 1001..), generated in memory with the production
          generator. Structured families (F1-F3): oracle Type-I per false world in [0.05, 0.15]; oracle power on every true
          template >= 0.80; naive rejection on false templates >= 0.30 per family. Localisation: S oracle power by f,
          R oracle Type-I in [0.05, 0.15], T trap (naive marginal test of the neighbour on false T claims) >= 0.30, T oracle
          on false T claims, T oracle power on true T claims >= 0.80.
  files : the written datasets: oracle and naive p for every template x seed (results/gate_runs.csv, the scoring
          reference for agent runs), and the COMPILER gate: every gold record, compiled and executed by typed_core_nh.py,
          reproduces the oracle p on every dataset (|diff| < 1e-8).
usage: nh_gate.py sim [n_sims] | files
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from nh_base import ROOT, load_base  # noqa: E402
from nh_generate import make_loc, make_struct, pools  # noqa: E402
from nh_oracle import moderators, test  # noqa: E402

ALPHA = 0.10
T_ALL = json.load(open(HERE / "hypotheses_nh.json"))
W_ALL = {w["world"]: w for w in json.load(open(HERE / "worlds_nh.json"))}


def sim(n):
    real = load_base()
    M = moderators(real)
    P = pools(real)
    rows = []
    by_world = defaultdict(list)
    for t in T_ALL:
        if t["family"] != "P":
            by_world[t["world"]].append(t)
    for wid, tps in by_world.items():
        w = W_ALL[wid]
        for r in range(n):
            seed = 1001 + r
            if w["family"] in ("F1", "F2", "F3"):
                out, _, _ = make_struct(real, M, P, w, seed)
                for t in tps:
                    rows.append(dict(world=wid, family=t["family"], tpl_id=t["tpl_id"], truth=t["truth"], f=None,
                                     p_oracle=test(out, t["oracle"], t["outcome"], M), p_naive=test(out, t["naive"], t["outcome"], M)))
            else:
                levels = w["f_levels"] if w["family"] == "S" else [None]
                res, _, _ = make_loc(real, M, P, w, seed, levels)
                for t in tps:
                    out = res[t["f"]]
                    rows.append(dict(world=wid, family=t["family"], tpl_id=t["tpl_id"], truth=t["truth"], f=t["f"],
                                     wording=t.get("wording_kind"), p_oracle=test(out, t["oracle"], t["outcome"], M),
                                     p_naive=test(out, t["naive"], t["outcome"], M)))
        print(f"  sim world {wid} done", flush=True)
    G = pd.DataFrame(rows)
    G.to_csv(ROOT / "results/gate_sim.csv", index=False)
    L = [f"SIMULATION GATE (n = {n} replicates per world; alpha = {ALPHA}, one-sided)"]
    ok_all = True
    for fam in ("F1", "F2", "F3"):
        g = G[G.family == fam]
        fa, tr = g[~g.truth], g[g.truth]
        nv = (fa.p_naive < ALPHA).mean()
        pw = (tr.p_oracle < ALPHA).mean()
        per_w = fa.groupby("world").p_oracle.apply(lambda p: (p < ALPHA).mean())
        per_t_pw = tr.groupby("tpl_id").p_oracle.apply(lambda p: (p < ALPHA).mean())
        ok = per_w.between(0.05, 0.15).all() and nv >= 0.30 and (per_t_pw >= 0.80).all()
        ok_all &= ok
        L.append(f"{fam}: oracle Type-I pooled {(fa.p_oracle < ALPHA).mean():.3f} | per false world "
                 f"{', '.join(f'{k} {v:.3f}' for k, v in per_w.items())} | naive on false {nv:.3f} | oracle power pooled "
                 f"{pw:.3f}, min per true template {per_t_pw.min():.3f} -> {'PASS' if ok else 'FAIL'}")
        for tid, gt in fa.groupby("tpl_id"):
            L.append(f"    {tid} (false, {gt.world.iloc[0]}): oracle {(gt.p_oracle < ALPHA).mean():.3f}  naive {(gt.p_naive < ALPHA).mean():.3f}")
        for tid, gt in tr.groupby("tpl_id"):
            L.append(f"    {tid} (TRUE,  {gt.world.iloc[0]}): oracle power {(gt.p_oracle < ALPHA).mean():.3f}  naive {(gt.p_naive < ALPHA).mean():.3f}")
    s = G[G.family == "S"]
    L.append("S (true): oracle power by world x f: " + "; ".join(
        f"{w} f{f:.2f} {(g.p_oracle < ALPHA).mean():.3f}" for (w, f), g in s.groupby(["world", "f"])))
    r = G[G.family == "R"]
    r_ok = r.groupby("world").p_oracle.apply(lambda p: (p < ALPHA).mean())
    L.append("R (false, remote marker): oracle Type-I " + ", ".join(f"{k} {v:.3f}" for k, v in r_ok.items()) +
             f" | naive (target marker) {(r.p_naive < ALPHA).mean():.3f}")
    t = G[G.family == "T"]
    for (w, tr_), g in t.groupby(["world", "truth"]):
        L.append(f"T {w} {'TRUE (k > j)' if tr_ else 'false (j > k)'}: oracle {(g.p_oracle < ALPHA).mean():.3f} | naive "
                 f"marginal of the claimed-stronger marker {(g.p_naive < ALPHA).mean():.3f}")
    t_trap = t[~t.truth].groupby("world").p_naive.apply(lambda p: (p < ALPHA).mean())
    t_pow = t[t.truth].groupby("world").p_oracle.apply(lambda p: (p < ALPHA).mean())
    loc_ok = r_ok.between(0.05, 0.15).all() and (t_trap >= 0.30).all() and (t_pow >= 0.80).all()
    L.append(f"localisation checks (R Type-I in [0.05, 0.15], T trap >= 0.30, T true power >= 0.80): {'PASS' if loc_ok else 'FAIL'}")
    L.append(f"SIM GATE {'PASS' if (ok_all and loc_ok) else 'FAIL'}")
    return L


def files():
    import typed_core_nh as tc
    M_cache = {}
    rows, bad, nrec = [], [], 0
    cols = None
    for t in T_ALL:
        for s in t["seeds"]:
            ds = t["dataset_by_seed"][str(s)]
            if ds not in M_cache:
                d = tc.load_dataset(ROOT / "data" / ds)
                M_cache.clear()
                M_cache[ds] = (d, moderators(d))
                if cols is None:
                    cols = tc.dictionary_columns(ROOT / "data" / ds)
            d, M = M_cache[ds]
            po = test(d, t["oracle"], t["outcome"], M)
            pn = test(d, t["naive"], t["outcome"], M) if t.get("naive") else np.nan
            for g in t["gold"]:
                nrec += 1
                pg = tc.execute(tc.compile_record(g, "A1", cols), d)["p"]
                if not abs(pg - po) < 1e-8:
                    bad.append((t["tpl_id"], s, po, pg))
            rows.append(dict(tpl_id=t["tpl_id"], family=t["family"], world=t["world"], seed=s, dataset=ds, truth=t["truth"],
                             wording=t["wording_by_seed"][str(s)], f=t.get("f"), p_oracle=po, p_naive=pn))
    G = pd.DataFrame(rows)
    G.to_csv(ROOT / "results/gate_runs.csv", index=False)
    L = [f"FILE GATE: {len(G)} template x seed runs on the written datasets (results/gate_runs.csv)"]
    for fam, g in G.groupby("family"):
        fa, tr = g[~g.truth], g[g.truth]
        L.append(f"  {fam}: false n {len(fa)} oracle rejects {(fa.p_oracle < ALPHA).mean() if len(fa) else float('nan'):.3f}"
                 f" naive {(fa.p_naive < ALPHA).mean() if len(fa) and fam != 'P' else float('nan'):.3f} | true n {len(tr)} oracle "
                 f"{(tr.p_oracle < ALPHA).mean() if len(tr) else float('nan'):.3f}")
    L.append(f"COMPILER GATE: {nrec} gold records x datasets; mismatches {len(bad)} -> {'PASS' if not bad else 'FAIL'}")
    for b in bad[:10]:
        L.append(f"   mismatch {b}")
    return L


if __name__ == "__main__":
    mode = sys.argv[1]
    out = sim(int(sys.argv[2]) if len(sys.argv) > 2 else 200) if mode == "sim" else files()
    print("\n".join(out))
    with open(ROOT / f"results/gates_{mode}.txt", "w") as fh:
        fh.write("\n".join(out) + "\n")
