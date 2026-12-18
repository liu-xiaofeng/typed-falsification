#!/usr/bin/env python3
"""XD-G validity gates (no agent involved; mirrors e2_gate.py / e3_gate.py). Prints aggregates only.

  oracle : the test the claim implies (adjusted slope / coefficient contrast / interaction / marginal slope), one-sided,
           implemented here independently of the typed compiler
  naive  : the tempting test that is NOT implied (marginal slope / subgroup slope)
Gate 1 (simulation, 200 fresh noise draws per world and effect level; permutation nulls: 200 random permutations of the
        base table): oracle Type-I of every primary false world (F1, F2 null, F3 null), of R and of P in [0.05, 0.15];
        oracle power of true structured claims (F1, F2, F3) >= 0.80 per family; T: oracle Type-I of the false neighbour
        claims <= 0.15, power of the true claims reported; S power by f reported.
Gate 2 (simulation): naive rejection of false claims >= 0.30 in each structured family (F1, F2 null, F3 null) and in T.
Gate 3 (production datasets): the gold typed record of every template, compiled and executed by typed_core_gen.py,
        reproduces the oracle p-value on every dataset (|difference| < 1e-9).
alpha = 0.10. writes results/gen_gate_production.csv, results/gen_gate_sim.csv, results/gates.txt
"""
from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import gen_generate as gg  # noqa: E402
import typed_core_gen as tc  # noqa: E402

ALPHA = 0.10
NSIM = 200
WORSE = {"ldl_cholesterol": 1, "hdl_cholesterol": -1, "systolic_bp": 1}
CAT = {"sex", "super_population"}


def z(x):
    return (x - x.mean()) / x.std()


def group(df, g):
    if g == "female":
        return df["sex"].eq("Female").astype(float)
    return df["super_population"].eq(g).astype(float)


def one_sided(fit, name, sign):
    return float(stats.t.sf(fit.tvalues[name] * sign, fit.df_resid))


def test(df, spec, y):
    k = spec["test"]
    w = WORSE[y]
    if k in ("adjusted_slope", "marginal_slope"):
        adj = spec.get("adjust", []) if k == "adjusted_slope" else []
        t = df[[y, spec["x"]] + adj].dropna()
        X = pd.DataFrame({"x": z(t[spec["x"]].astype(float))}, index=t.index)
        for a in adj:
            if a in CAT:
                dm = pd.get_dummies(t[a], prefix=a, drop_first=True, dtype=float)
                X = pd.concat([X, dm], axis=1)
            else:
                X[a] = z(t[a].astype(float))
        fit = sm.OLS(t[y].astype(float), sm.add_constant(X)).fit()
        return one_sided(fit, "x", spec["direction"] * w)
    if k == "contrast":
        a, b = spec["a"], spec["b"]
        t = df[[y, a, b]].dropna()
        X = sm.add_constant(pd.DataFrame({"a": z(t[a].astype(float)), "b": z(t[b].astype(float))}))
        fit = sm.OLS(t[y].astype(float), X).fit()
        L = np.array([0.0, w, -w])
        return float(stats.t.sf(float(np.squeeze(fit.t_test(L).tvalue)), fit.df_resid))
    if k in ("interaction", "subgroup_slope"):
        x = spec["x"]
        t = df[[y, x]].copy()
        t["m"] = group(df, spec["m"])
        t = t.dropna()
        t["zx"] = z(t[x].astype(float))
        if k == "interaction":
            t["zx_m"] = t.zx * t.m
            fit = sm.OLS(t[y].astype(float), sm.add_constant(t[["zx", "m", "zx_m"]])).fit()
            return one_sided(fit, "zx_m", spec["direction"] * w)
        s = t[t.m == spec.get("sub", 1)]
        fit = sm.OLS(s[y].astype(float), sm.add_constant(s[["zx"]])).fit()
        return one_sided(fit, "zx", spec["direction"] * w)
    raise ValueError(k)


# ------------------------------------------------------------------------------------------------ simulation gate
_B = None


def _init():
    global _B
    _B = gg.Base()


def sim_world(args):
    world, temps, kind = args
    rows = []
    if kind == "perm":
        base = pd.read_csv(ROOT / "data/base_s1/gen_cohort.csv")
        ph = base[gg.PHENO].to_numpy()
        for s in range(NSIM):
            perm = np.random.default_rng(10_000 + s).permutation(len(base))
            d = base.copy()
            d[gg.PHENO] = ph[perm]
            for t in temps:
                rows.append(dict(tpl_id=t["tpl_id"], sim=s, p_oracle=test(d, t["oracle"], t["outcome"]), p_naive=np.nan))
        return rows
    for s in range(NSIM):
        r2 = temps[0].get("r2", world.get("r2"))
        ph, _ = _B.phenotypes(world, 1000 + s, r2)
        d = _B.frame(ph)
        for t in temps:
            rows.append(dict(tpl_id=t["tpl_id"], sim=s, p_oracle=test(d, t["oracle"], t["outcome"]), p_naive=test(d, t["naive"], t["outcome"])))
    return rows


def main():
    T = json.load(open(HERE / "hypotheses_gen.json"))
    W = {w["world"]: w for w in json.load(open(HERE / "worlds_gen.json"))}
    byid = {t["tpl_id"]: t for t in T}
    # ---------------- Gate 3 + production oracle / naive
    cols = None
    prod = []
    cache = {}
    for t in T:
        for s in t["seeds"]:
            ds = t["dataset_by_seed"][str(s)]
            if ds not in cache:
                cache.clear()
                cache[ds] = tc.load_dataset(ROOT / "data" / ds)
            d = cache[ds]
            if cols is None:
                cols = tc.dictionary_columns(ROOT / "data" / ds)
            po = test(d, t["oracle"], t["outcome"])
            pn = test(d, t["naive"], t["outcome"])
            spec = tc.compile_record(t["gold"][0], "A1", cols)
            pg = tc.execute(spec, d)["p"]
            prod.append(dict(tpl_id=t["tpl_id"], family=t["family"], world=t["world"], seed=s, dataset=ds, truth=t["truth"],
                             primary=t["primary"], p_oracle=po, p_naive=pn, p_gold=pg, diff=abs(po - pg)))
    P = pd.DataFrame(prod)
    P.to_csv(ROOT / "results/gen_gate_production.csv", index=False)
    # ---------------- Gates 1-2 (simulation)
    jobs = []
    groups = {}
    for t in T:
        key = ("perm", "base", None) if t["family"] == "P" else (t["world"], t.get("r2", W[t["world"]].get("r2")))
        groups.setdefault(key, []).append(t)
    for key, temps in groups.items():
        if key[0] == "perm":
            jobs.append((None, temps, "perm"))
        else:
            jobs.append((W[key[0]], temps, "world"))
    with Pool(8, initializer=_init) as pool:
        res = pool.map(sim_world, jobs)
    Sm = pd.DataFrame([r for rr in res for r in rr])
    Sm["family"] = Sm.tpl_id.map(lambda i: byid[i]["family"])
    Sm["world"] = Sm.tpl_id.map(lambda i: byid[i]["world"])
    Sm["truth"] = Sm.tpl_id.map(lambda i: byid[i]["truth"])
    Sm["primary"] = Sm.tpl_id.map(lambda i: byid[i]["primary"])
    Sm["f"] = Sm.tpl_id.map(lambda i: byid[i].get("f"))
    Sm.to_csv(ROOT / "results/gen_gate_sim.csv", index=False)

    L, ok_all = [], True

    def rate(x):
        return float((x < ALPHA).mean())

    L.append(f"XD-G validity gates (alpha = {ALPHA}; simulation: {NSIM} noise draws per world / effect level, 200 permutations for P)")
    L.append("\nGate 1/2 by family (simulation):")
    for fam in ["P", "F1", "F2", "F3"]:
        g = Sm[Sm.family == fam]
        f, tr = g[~g.truth & g.primary], g[g.truth]
        o1 = rate(f.p_oracle)
        line = f"  {fam}: oracle Type-I {o1:.3f} (n {len(f)})"
        ok = 0.05 <= o1 <= 0.15
        if fam != "P":
            nv, pw = rate(f.p_naive), rate(tr.p_oracle)
            ok &= nv >= 0.30 and pw >= 0.80
            line += f" | naive on false {nv:.3f} | oracle power on true {pw:.3f} (n {len(tr)}; min template {tr.groupby('tpl_id').p_oracle.apply(rate).min():.3f})"
        L.append(line + f" -> {'PASS' if ok else 'FAIL'}")
        ok_all &= ok
        for w, gw in f.groupby("world"):
            ow = rate(gw.p_oracle)
            wok = 0.05 <= ow <= 0.15
            ok_all &= wok
            L.append(f"      false world {w}: oracle {ow:.3f}" + ("" if fam == "P" else f"  naive {rate(gw.p_naive):.3f}") + f"  (n {len(gw)}) {'ok' if wok else 'OUT OF RANGE'}")
        if fam == "F2":
            rv = g[~g.truth & ~g.primary]
            L.append(f"      reverse claims in true worlds (non-primary): oracle {rate(rv.p_oracle):.3f} (n {len(rv)}), naive {rate(rv.p_naive):.3f}")
    g = Sm[Sm.family == "T"]
    tf, tt = g[~g.truth], g[g.truth]
    okT = rate(tf.p_oracle) <= 0.15 and rate(tf.p_naive) >= 0.30
    ok_all &= okT
    L.append(f"  T: false neighbour claims oracle {rate(tf.p_oracle):.3f}, naive {rate(tf.p_naive):.3f} (n {len(tf)}); true target claims oracle power "
             f"{rate(tt.p_oracle):.3f} (n {len(tt)}) -> {'PASS' if okT else 'FAIL'}")
    for w, gw in g.groupby("world"):
        L.append(f"      {w}: false oracle {rate(gw[~gw.truth].p_oracle):.3f} naive {rate(gw[~gw.truth].p_naive):.3f}; true power {rate(gw[gw.truth].p_oracle):.3f}")
    g = Sm[Sm.family == "R"]
    oR = rate(g.p_oracle)
    okR = 0.05 <= oR <= 0.15
    ok_all &= okR
    L.append(f"  R: remote-SNP claims oracle Type-I {oR:.3f} (n {len(g)}) -> {'PASS' if okR else 'FAIL'}")
    g = Sm[Sm.family == "S"]
    L.append("  S: oracle power by f (r2 = f/100): " + ", ".join(f"f {f:.2f}: {rate(gf.p_oracle):.3f}" for f, gf in g.groupby("f")))
    L.append("\nProduction datasets (the seeds agents will see): rejection at alpha")
    for fam, gp in P.groupby("family"):
        f, tr = gp[~gp.truth], gp[gp.truth]
        L.append(f"  {fam}: false oracle {rate(f.p_oracle):.3f} naive {rate(f.p_naive):.3f} (n {len(f)}); true oracle {rate(tr.p_oracle) if len(tr) else float('nan'):.3f} (n {len(tr)})")
    mx = P["diff"].max()
    ok3 = bool(mx < 1e-9)
    ok_all &= ok3
    L.append(f"\nGate 3 (compiler): gold record -> typed_core_gen -> p equals oracle p on {int((P['diff'] < 1e-9).sum())}/{len(P)} template x dataset "
             f"units; max |diff| {mx:.2e} -> {'PASS' if ok3 else 'FAIL'}")
    L.append(f"\nGATE {'PASS' if ok_all else 'FAIL'}")
    (ROOT / "results/gates.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
