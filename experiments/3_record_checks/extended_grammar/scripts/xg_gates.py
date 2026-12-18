#!/usr/bin/env python3
"""XG gates (written before any held-out typing): every NEW record type of typed_core_xg.py is compiled from a record and
executed on simulated data, 1,000 simulations per world (Monte Carlo SE 0.0095 at 0.10), alpha 0.10. [The first run
used 200 simulations: 38/40 worlds passed, two marginal Type-I failures (0.165, 0.155); 2,000-simulation diagnostics
(dev/diag_gates.py) gave 0.096 and ~0.12, i.e. Monte Carlo noise; the gate size was raised to 1,000 and HAC switched to
the small-sample-corrected t version BEFORE the rerun; the first run is kept as results/gates_run1_200sims.txt.
Run 2 (1,000 simulations): 39/40 passed; ranking over columns in a time window under AR(1) rho 0.5 gave Type-I 0.169
(Newey-West bandwidth too short for a mean). Changed BEFORE run 3: every time-ordered test (trend without cluster, means
in a window) uses the EWC long-run variance with nu = 0.4 T^(2/3) and t(nu) (Lazarus, Lewis, Stock & Watson 2018, JBES);
run 2 kept as results/gates_run2_1000sims_NWcorr.txt.]
  Type-I gate: rejection share under the least-favourable null in [0.05, 0.15]
               (equivalence: true effect exactly at the margin; ranking: focal equal to the best competitor);
  power gate:  rejection share >= 0.80 at the stated effect.
Also: derive gate (derived columns equal a hand computation; association on a derived ratio keeps Type-I) and a
compiler gate on the dev worked examples (scripts/xg_examples.py). Writes experiments/3_record_checks/extended_grammar/results/gates.txt (aggregates only).
usage: xg_gates.py [--sims 200]"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
XG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(XG / "scripts"))
import typed_core_xg as tc  # noqa: E402

ALPHA, SEED = 0.10, 20261119


def table(cols):
    """fake dictionary: cols = {name: 'numeric' | 'binary' | [levels]}"""
    out = []
    for c, ty in cols.items():
        if isinstance(ty, list):
            out.append({"name": c, "type": "text", "levels": ty})
        elif ty == "binary":
            out.append({"name": c, "type": "numeric", "levels": ["0", "1"]})
        else:
            out.append({"name": c, "type": "numeric"})
    return {"name": "sim.csv", "columns": out}


def rate(rec, cols, gen, sims, rng):
    names = tc.configure(table(cols))
    spec = tc.compile_record(rec, "A1", names)
    rej = 0
    for _ in range(sims):
        rej += tc.execute(spec, gen(rng))["p"] < ALPHA
    return rej / sims


def ar1(n, rho, rng):
    e = np.empty(n)
    e[0] = rng.normal()
    for i in range(1, n):
        e[i] = rho * e[i - 1] + np.sqrt(1 - rho ** 2) * rng.normal()
    return e


def gates(sims):
    rng = np.random.default_rng(SEED)
    G = []   # (name, kind, rate, lo, hi)

    # ---- level
    rec = {"type": "level", "quantity": "mean", "outcome": {"column": "y"}, "reference": 2.0, "direction": "above"}
    G.append(("level mean, null mean = reference (n 200)", "I", rate(rec, {"y": "numeric"}, lambda r: pd.DataFrame({"y": r.normal(2.0, 1, 200)}), sims, rng)))
    G.append(("level mean, mean = reference + 0.25 SD (n 200)", "P", rate(rec, {"y": "numeric"}, lambda r: pd.DataFrame({"y": r.normal(2.25, 1, 200)}), sims, rng)))
    rec = {"type": "level", "quantity": "median", "outcome": {"column": "y"}, "reference": 0.0, "direction": "below"}
    G.append(("level median (sign test), null median = reference (n 200)", "I", rate(rec, {"y": "numeric"}, lambda r: pd.DataFrame({"y": r.normal(0, 1, 200)}), sims, rng)))
    G.append(("level median, median = reference - 0.25 SD (n 200)", "P", rate(rec, {"y": "numeric"}, lambda r: pd.DataFrame({"y": r.normal(-0.25, 1, 200)}), sims, rng)))
    rec = {"type": "level", "quantity": "proportion", "condition": {"column": "g", "level": "a"}, "reference": 0.5, "direction": "above"}
    gl = {"g": ["a", "b"]}
    G.append(("level proportion ('majority'), null p = 0.5 (n 200)", "I", rate(rec, gl, lambda r: pd.DataFrame({"g": np.where(r.random(200) < 0.5, "a", "b")}), sims, rng)))
    G.append(("level proportion, p = 0.62 (n 200)", "P", rate(rec, gl, lambda r: pd.DataFrame({"g": np.where(r.random(200) < 0.62, "a", "b")}), sims, rng)))

    # ---- ranking over groups
    lv = ["A", "B", "C", "D"]
    rec = {"type": "ranking", "over": "groups", "group_by": ["g"], "focal": ["A"], "quantity": "mean", "outcome": {"column": "y"}, "extreme": "highest"}

    def grp_mean(mu, n=150):
        return lambda r: pd.DataFrame({"g": np.repeat(lv, n), "y": np.concatenate([r.normal(m, 1, n) for m in mu])})
    G.append(("ranking groups mean (IUT), focal = best competitor (A=B=0, C=D=-1; 150/group)", "I", rate(rec, {"g": lv, "y": "numeric"}, grp_mean([0, 0, -1, -1]), sims, rng)))
    G.append(("ranking groups mean, focal +0.35 SD over best", "P", rate(rec, {"g": lv, "y": "numeric"}, grp_mean([0.35, 0, -1, -1]), sims, rng)))
    rec2 = dict(rec, quantity="median")
    G.append(("ranking groups median (Mann-Whitney IUT), focal = best", "I", rate(rec2, {"g": lv, "y": "numeric"}, grp_mean([0, 0, -1, -1]), sims, rng)))
    G.append(("ranking groups median, focal +0.35 SD over best", "P", rate(rec2, {"g": lv, "y": "numeric"}, grp_mean([0.35, 0, -1, -1]), sims, rng)))
    rec3 = {"type": "ranking", "over": "groups", "group_by": ["g"], "focal": ["A"], "quantity": "proportion", "outcome": {"column": "y"}, "extreme": "highest"}

    def grp_prop(ps, n=300):
        return lambda r: pd.DataFrame({"g": np.repeat(lv, n), "y": np.concatenate([(r.random(n) < p).astype(float) for p in ps])})
    G.append(("ranking groups proportion (IUT), focal = best (0.4, 0.4, 0.3, 0.3; 300/group)", "I", rate(rec3, {"g": lv, "y": "binary"}, grp_prop([0.4, 0.4, 0.3, 0.3]), sims, rng)))
    G.append(("ranking groups proportion, focal 0.5 vs best 0.4", "P", rate(rec3, {"g": lv, "y": "binary"}, grp_prop([0.5, 0.4, 0.3, 0.3]), sims, rng)))
    rec4 = {"type": "ranking", "over": "groups", "group_by": ["g"], "focal": ["A"], "quantity": "count", "extreme": "highest"}

    def grp_cnt(ps, n=800):
        return lambda r: pd.DataFrame({"g": r.choice(lv, size=n, p=ps)})
    G.append(("ranking groups count ('most frequent'), focal = best (0.3, 0.3, 0.2, 0.2; n 800)", "I", rate(rec4, {"g": lv}, grp_cnt([0.3, 0.3, 0.2, 0.2]), sims, rng)))
    G.append(("ranking groups count, focal 0.36 vs best 0.28 (n 800)", "P", rate(rec4, {"g": lv}, grp_cnt([0.36, 0.28, 0.18, 0.18]), sims, rng)))

    # ---- ranking over exposures
    rec = {"type": "ranking", "over": "exposures", "focal": {"column": "x1", "direction": "higher"},
           "competitors": [{"column": "x2"}, {"column": "x3"}], "outcome": {"column": "y", "direction": "higher"}}

    def expo(b1, b2, b3=0.0, n=400):
        def g(r):
            X = r.normal(size=(n, 3))
            return pd.DataFrame({"x1": X[:, 0], "x2": X[:, 1], "x3": X[:, 2], "y": b1 * X[:, 0] + b2 * X[:, 1] + b3 * X[:, 2] + r.normal(size=n)})
        return g
    ce = {"x1": "numeric", "x2": "numeric", "x3": "numeric", "y": "numeric"}
    G.append(("ranking exposures (joint model IUT), b1 = b2 = 0.3, b3 = 0 (n 400)", "I", rate(rec, ce, expo(0.3, 0.3), sims, rng)))
    G.append(("ranking exposures, b1 = -b2 boundary (|b2| = b1 = 0.3)", "I", rate(rec, ce, expo(0.3, -0.3), sims, rng)))
    G.append(("ranking exposures, b1 = 0.5, b2 = 0.3", "P", rate(rec, ce, expo(0.5, 0.3), sims, rng)))

    # ---- ranking over columns (paired), with and without a time window (HAC)
    rec = {"type": "ranking", "over": "columns", "focal": ["a"], "competitors": ["b", "c"], "extreme": "highest"}

    def cols3(mu, n=200, rho=0.5):
        def g(r):
            z = r.normal(size=n)
            e = np.column_stack([np.sqrt(rho) * z + np.sqrt(1 - rho) * r.normal(size=n) for _ in range(3)])
            return pd.DataFrame({"a": e[:, 0] + mu[0], "b": e[:, 1] + mu[1], "c": e[:, 2] + mu[2], "t": np.arange(n)})
        return g
    cc = {"a": "numeric", "b": "numeric", "c": "numeric", "t": "numeric"}
    G.append(("ranking columns (paired IUT), focal = best (0, 0, -1; n 200)", "I", rate(rec, cc, cols3([0, 0, -1]), sims, rng)))
    G.append(("ranking columns, focal +0.2 SD over best", "P", rate(rec, cc, cols3([0.2, 0, -1]), sims, rng)))
    recw = dict(rec, window={"column": "t", "from": 0, "to": 299})

    def cols_ar(mu, n=300, rho=0.5):
        def g(r):
            e = np.column_stack([ar1(n, rho, r) for _ in range(3)])
            return pd.DataFrame({"a": e[:, 0] + mu[0], "b": e[:, 1] + mu[1], "c": e[:, 2] + mu[2], "t": np.arange(n)})
        return g
    G.append(("ranking columns in a time window (EWC), AR(1) rho 0.5, focal = best (n 300)", "I", rate(recw, cc, cols_ar([0, 0, -1]), sims, rng)))
    G.append(("ranking columns in a time window (EWC), focal +0.3 SD", "P", rate(recw, cc, cols_ar([0.3, 0, -1]), sims, rng)))

    # ---- trend
    ct = {"t": "numeric", "y": "numeric"}
    rec = {"type": "trend", "time": {"column": "t"}, "outcome": {"column": "y"}, "shape": "increasing"}

    def tr(b, n=200, rho=0.0, quad=0.0):
        def g(r):
            t = np.arange(n, dtype=float)
            tz = (t - t.mean()) / t.std()
            e = ar1(n, rho, r) if rho else r.normal(size=n)
            return pd.DataFrame({"t": t, "y": b * tz + quad * (tz ** 2 - 1) + e})
        return g
    G.append(("trend increasing (EWC), iid null slope 0 (n 200)", "I", rate(rec, ct, tr(0.0), sims, rng)))
    G.append(("trend increasing, slope 0.2 SD per SD of time (iid)", "P", rate(rec, ct, tr(0.2), sims, rng)))
    G.append(("trend increasing (EWC), AR(1) rho 0.5 null (n 300)", "I", rate(rec, ct, tr(0.0, n=300, rho=0.5), sims, rng)))
    G.append(("trend increasing (EWC), AR(1) rho 0.5, slope 0.3", "P", rate(rec, ct, tr(0.3, n=300, rho=0.5), sims, rng)))
    recq = dict(rec, shape="inverted_U")
    G.append(("trend inverted_U (quadratic), null quadratic 0 (n 200)", "I", rate(recq, ct, tr(0.0), sims, rng)))
    G.append(("trend inverted_U, quadratic -0.25", "P", rate(recq, ct, tr(0.0, quad=-0.25), sims, rng)))
    recc = dict(rec, cluster="id")

    def tr_cl(b, n_id=100, k=4):
        def g(r):
            t = np.tile(np.arange(k, dtype=float), n_id)
            u = np.repeat(r.normal(size=n_id), k)
            tz = (t - t.mean()) / t.std()
            return pd.DataFrame({"t": t, "id": np.repeat(np.arange(n_id).astype(str), k), "y": b * tz + u + r.normal(size=n_id * k)})
        return g
    G.append(("trend increasing, repeated units (cluster-robust), null (100 x 4)", "I", rate(recc, {**ct, "id": [str(i) for i in range(100)]}, tr_cl(0.0), sims, rng)))
    G.append(("trend increasing, repeated units, slope 0.15", "P", rate(recc, {**ct, "id": [str(i) for i in range(100)]}, tr_cl(0.15), sims, rng)))

    # ---- equivalence (TOST)
    rec = {"type": "equivalence", "exposure": {"column": "x"}, "outcome": {"column": "y"}}
    cq = {"x": "numeric", "y": "numeric"}

    def eqc(beta, n=1000):
        def g(r):
            x = r.normal(size=n)
            return pd.DataFrame({"x": x, "y": beta * x + np.sqrt(1 - beta ** 2) * r.normal(size=n)})
        return g
    G.append(("equivalence numeric (TOST +-0.10 SD), true standardized slope = 0.10 (n 1000)", "I", rate(rec, cq, eqc(0.10), sims, rng)))
    G.append(("equivalence numeric, true slope = -0.10 (n 1000)", "I", rate(rec, cq, eqc(-0.10), sims, rng)))
    G.append(("equivalence numeric, true slope 0 (n 1000)", "P", rate(rec, cq, eqc(0.0), sims, rng)))
    recb = {"type": "equivalence", "exposure": {"column": "x"}, "outcome": {"column": "yb"}}

    def eqb(logor, n=3000):
        def g(r):
            x = r.normal(size=n)
            p = 1 / (1 + np.exp(-(-0.5 + logor * x)))
            return pd.DataFrame({"x": x, "yb": (r.random(n) < p).astype(float)})
        return g
    cb = {"x": "numeric", "yb": "binary"}
    G.append(("equivalence binary (TOST OR in [0.8, 1.25] per SD), true OR = 1.25 (n 3000)", "I", rate(recb, cb, eqb(np.log(1.25)), sims, rng)))
    G.append(("equivalence binary, true OR = 1 (n 3000)", "P", rate(recb, cb, eqb(0.0), sims, rng)))
    recg = {"type": "equivalence", "exposure": {"group": {"column": "sex", "level": "F"}}, "outcome": {"column": "yb"}}

    def eqg(logor, n=3000):
        def g(r):
            s = np.where(r.random(n) < 0.5, "F", "M")
            xz = (s == "F").astype(float)
            xz = (xz - xz.mean()) / xz.std()
            p = 1 / (1 + np.exp(-(-0.3 + logor * xz)))
            return pd.DataFrame({"sex": s, "yb": (r.random(n) < p).astype(float)})
        return g
    G.append(("equivalence group exposure, binary outcome, OR per SD = 1.25 (n 3000)", "I", rate(recg, {"sex": ["F", "M"], "yb": "binary"}, eqg(np.log(1.25)), sims, rng)))
    G.append(("equivalence group exposure, binary outcome, OR = 1", "P", rate(recg, {"sex": ["F", "M"], "yb": "binary"}, eqg(0.0), sims, rng)))

    # ---- derive
    rec = {"type": "association", "derive": [{"name": "per_capita", "op": "ratio", "args": ["gdp", "pop"]}],
           "exposure": {"column": "per_capita", "direction": "higher"}, "outcome": {"column": "y", "direction": "higher"}}
    cdv = {"gdp": "numeric", "pop": "numeric", "y": "numeric"}

    def dv(b, n=300):
        def g(r):
            pop = r.uniform(1, 10, n)
            pc = r.normal(5, 1, n)
            return pd.DataFrame({"gdp": pc * pop, "pop": pop, "y": b * (pc - 5) + r.normal(size=n)})
        return g
    G.append(("derive ratio -> association, null (n 300)", "I", rate(rec, cdv, dv(0.0), sims, rng)))
    G.append(("derive ratio -> association, slope 0.2", "P", rate(rec, cdv, dv(0.2), sims, rng)))
    reca = {"type": "trend", "derive": [{"name": "n_rows", "op": "group_count", "by": ["year"]}],
            "time": {"column": "year"}, "outcome": {"column": "n_rows"}, "shape": "increasing"}

    def dva(b, n_years=40):
        def g(r):
            yrs = np.arange(n_years)
            lam = np.exp(3 + b * (yrs - yrs.mean()) / yrs.std())
            cnt = r.poisson(lam)
            return pd.DataFrame({"year": np.repeat(yrs, cnt).astype(float)})
        return g
    G.append(("derive group_count by year -> trend increasing, null (40 years, ~20 rows/yr)", "I", rate(reca, {"year": "numeric"}, dva(0.0), sims, rng)))
    G.append(("derive group_count by year -> trend increasing, log-rate slope 0.15", "P", rate(reca, {"year": "numeric"}, dva(0.15), sims, rng)))
    return G


def derive_exact():
    names = tc.configure(table({"a": "numeric", "b": "numeric", "g": ["x", "y"]}))
    df = pd.DataFrame({"a": [2.0, 4.0, 6.0, -1.0], "b": [1.0, 0.0, 3.0, 2.0], "g": ["x", "x", "y", "y"]})
    st, _ = tc._derive([{"name": "r", "op": "ratio", "args": ["a", "b"]}, {"name": "d", "op": "difference", "args": ["a", "b"]},
                        {"name": "s", "op": "sum", "args": ["a", "b"]}, {"name": "m", "op": "mean", "args": ["a", "b"]},
                        {"name": "l", "op": "log", "args": ["a"]}], names)
    o = tc.apply_derive(df, st)
    ok = (np.allclose(o["r"].to_numpy(), [2.0, np.nan, 2.0, -0.5], equal_nan=True) and np.allclose(o["d"], [1, 4, 3, -3])
          and np.allclose(o["s"], [3, 4, 9, 1]) and np.allclose(o["m"], [1.5, 2, 4.5, 0.5])
          and np.allclose(o["l"].to_numpy(), [np.log(2), np.log(4), np.log(6), np.nan], equal_nan=True))
    st2, _ = tc._derive([{"name": "gm", "op": "group_mean", "column": "a", "by": ["g"]}], names)
    o2 = tc.apply_derive(df, st2)
    ok2 = list(o2["gm"]) == [3.0, 2.5]
    st3, _ = tc._derive([{"name": "gp", "op": "group_proportion", "by": ["g"], "condition": {"column": "a", "above": 1.5}}], names)
    o3 = tc.apply_derive(df, st3)
    ok3 = list(o3["gp"]) == [1.0, 0.5]
    return ok and ok2 and ok3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=1000)
    a = ap.parse_args()
    G = gates(a.sims)
    L = [f"XG gates (typed_core_xg.py; {a.sims} simulations per world; alpha {ALPHA}; seed {SEED})",
         "Type-I gate [0.05, 0.15] (least-favourable null); power gate >= 0.80", ""]
    allok = True
    for name, kind, r in G:
        ok = (0.05 <= r <= 0.15) if kind == "I" else (r >= 0.80)
        allok &= ok
        L.append(f"  {'PASS' if ok else 'FAIL'}  {'Type-I' if kind == 'I' else 'power '} {r:.3f}  {name}")
    de = derive_exact()
    allok &= de
    L += ["", f"  {'PASS' if de else 'FAIL'}  derive: row-wise and group-aggregate columns equal a hand computation"]
    sys.path.insert(0, str(XG / "scripts"))
    from xg_examples import compiler_gate  # noqa: E402
    cg_ok, cg_lines = compiler_gate()
    allok &= cg_ok
    L += [""] + cg_lines + ["", f"ALL GATES: {'PASS' if allok else 'FAIL'}"]
    (XG / "results").mkdir(exist_ok=True)
    (XG / "results/gates.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
