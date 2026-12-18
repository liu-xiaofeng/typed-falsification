#!/usr/bin/env python3
"""Fig 2 prototype: PRE-REGISTERED analysis (provenance/prespecified_Fig2.txt; PLAN_Fig2_typed_20261114.md section 5).
Aggregates only. Decision rule: compiled one-sided test p < 0.10 (primary); e-scale p <= 0.0025 (secondary).
A unit whose record is invalid / untypable counts as NOT validated.

Primary (main model Qwen3.8-27B, arm A1), all must hold:
  P1a E3  S true claims, f >= 0.50 (n 96): A1 >= 0.91 and paired A1 - POPPER, 95% CI lower bound > 0
  P1b E3b S true claims (n 96): same
  P2a T false "neighbour j stronger than k", E3 + E3b (n 64): A1 <= 0.10 and paired CI upper bound < 0
  P2b E2 false primary claims (n 240): A1 <= 0.12 and paired CI upper bound < 0
  P3  E3 vs E3b, same data (n 144 pairs): share of identical A1 verdicts >= 0.95
CIs: Clopper-Pearson for proportions; paired differences by cluster bootstrap (B 2000, seed 20261115) with clusters =
the typing input (claim text x data dictionary: identical inputs give near-identical records at temperature 0);
sensitivity CIs with the clusters of the E1-E3 analyses (E1 hypothesis; E2 world x seed; E3/E3b world x seed).
McNemar exact p on discordant pairs.

usage: analyze_fig2.py [--mock]      (--mock: dry run on synthetic records built from the compiler gate)
writes results/fig2_endpoints.csv, results/fig2_typing_summary.csv ; prints the pre-registered reading
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
G = ROOT.parent / "experiments/1_sequential_agent/imaging_test_beds"
B, SEED, ALPHA = 2000, 20261115, 0.10
MODELS, ARMS = ("q38", "w30"), ("A1", "A2")
PRE = {"E1": "adni_rc1", "E2": "e2", "E3": "e3", "E3b": "e3b"}


def cp(k, n):
    if n == 0:
        return np.nan, np.nan
    lo = stats.beta.ppf(0.025, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)


def boot_diff(a, b, cl, rng):
    a, b, cl = np.asarray(a, float), np.asarray(b, float), np.asarray(cl)
    u = np.unique(cl)
    idx = {c: np.flatnonzero(cl == c) for c in u}
    d = []
    for _ in range(B):
        pick = rng.choice(u, len(u))
        ii = np.concatenate([idx[c] for c in pick])
        d.append(a[ii].mean() - b[ii].mean())
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def mcnemar(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    return float(stats.binomtest(n10, n01 + n10, 0.5).pvalue) if n01 + n10 else 1.0


def sens_cluster(d):
    return np.where(d.bench == "E1", d.tpl_id.astype(str), d.world.astype(str) + "_s" + d.seed.astype(str))


def load(mock=False):
    U = pd.DataFrame([json.loads(l) for l in open(ROOT / "units/units.jsonl")]).drop(columns=["popper", "gold", "gold_keys"])
    U["input"] = U.claim + "||" + U.dict_id
    gate = pd.read_csv(ROOT / "results/compiler_gate.csv")[["unit_id", "p_gold"]]
    S = pd.read_csv(G / "results/summary_runs.csv", low_memory=False)[["exp", "run_id", "res"]]
    X = {}
    rng = np.random.default_rng(1)
    for m in MODELS:
        for arm in ARMS:
            if mock:  # synthetic: A1 = gold; A2 = gold with the sign flipped for ~1/3 of E3/E3b typing inputs
                e = U.merge(gate, on="unit_id")
                flip = set(rng.choice(e.input.unique(), len(e.input.unique()) // 3, replace=False)) if arm == "A2" else set()
                p = np.where(e.input.isin(flip) & e.bench.isin(["E3", "E3b"]), 1 - e.p_gold, e.p_gold)
                e = e.assign(status="ok", p=p, reject=p < ALPHA, reject_e=p <= 0.0025)
                e["verdict"] = np.where(e.input.isin(flip) & e.bench.isin(["E3", "E3b"]), "wrong", "exact")
                e["error"] = np.where(e.verdict == "wrong", "direction", None)
            else:
                e = pd.read_csv(ROOT / f"results/exec_{arm}_{m}.csv").merge(U[["unit_id", "input", "run_id"]], on="unit_id")
                t = pd.read_csv(ROOT / f"results/typing_{arm}_{m}.csv")[["unit_id", "verdict", "error"]]
                e = e.merge(t, on="unit_id")
                e = e.merge(gate, on="unit_id")
            e["popper_exp"] = e.bench.map(PRE) + f"_{m}"
            e = e.merge(S.rename(columns={"exp": "popper_exp", "res": "popper"}), on=["popper_exp", "run_id"], how="left")
            assert e.popper.notna().all(), f"unpaired POPPER runs for {arm}_{m}"
            e["popper"] = e.popper.astype(bool)
            e["gold"] = e.p_gold < ALPHA
            e["gold_e"] = e.p_gold <= 0.0025
            e["truth"] = e.truth.astype(bool)
            e["primary"] = e.primary.fillna(True).astype(bool)
            e["correct"] = e.verdict.isin(["exact", "adjust_superset", "untypable_correct"])
            e["scl"] = sens_cluster(e)
            X[(arm, m)] = e
    return X


def strata(e):
    """(endpoint, stratum, mask) for one arm x model table"""
    b, fam, tr, pr = e.bench, e.family, e.truth, e.primary
    f = pd.to_numeric(e.f, errors="coerce")
    out = [("P1a S power", "E3 f >= 0.50", (b == "E3") & (fam == "S") & (f >= 0.5)),
           ("P1b S power", "E3b f >= 0.50", (b == "E3b") & (fam == "S")),
           ("P2a T Type-I (false: j stronger)", "E3 + E3b", b.isin(["E3", "E3b"]) & (fam == "T") & ~tr),
           ("P2b E2 Type-I", "false primary, pooled", (b == "E2") & ~tr & pr)]
    for F in ("F1", "F2", "F3"):
        out.append(("E2 Type-I by family", F, (b == "E2") & (fam == F) & ~tr & pr))
        out.append(("E2 power by family", F, (b == "E2") & (fam == F) & tr))
    out += [("E2 Type-I reverse specificity", "F2 non-primary", (b == "E2") & ~tr & ~pr),
            ("E1 Type-I (permutation nulls)", "all", b == "E1"),
            ("T power (true: k stronger)", "E3", (b == "E3") & (fam == "T") & tr),
            ("T power (true: k stronger)", "E3b", (b == "E3b") & (fam == "T") & tr),
            ("T Type-I (false: j stronger)", "E3", (b == "E3") & (fam == "T") & ~tr),
            ("T Type-I (false: j stronger)", "E3b", (b == "E3b") & (fam == "T") & ~tr),
            ("R Type-I (remote region)", "E3", (b == "E3") & (fam == "R"))]
    for fv in (0.10, 0.25, 0.50, 0.75):
        out.append(("S power by f", f"E3 f = {fv:.2f}", (b == "E3") & (fam == "S") & np.isclose(f, fv)))
    for w in ("explicit", "implicit"):
        out.append(("E2 Type-I by wording", w, (b == "E2") & ~tr & pr & (e.wording == w)))
    return out


def endpoints(X):
    rows = []
    for (arm, m), e in X.items():
        rng = np.random.default_rng(SEED)
        for scale, col, pcol, gcol in (("p<0.10", "reject", "popper", "gold"), ("e>=10 (p<=0.0025)", "reject_e", "popper", "gold_e")):
            for ep, st, mask in strata(e):
                g = e[mask]
                if not len(g):
                    continue
                k, n = int(g[col].sum()), len(g)
                lo, hi = cp(k, n)
                dlo, dhi = boot_diff(g[col], g[pcol], g.input, rng)
                slo, shi = boot_diff(g[col], g[pcol], g.scl, rng)
                rows.append(dict(model=m, arm=arm, scale=scale, endpoint=ep, stratum=st, n=n, k=k, rate=k / n, ci_lo=lo, ci_hi=hi,
                                 popper=g[pcol].mean(), oracle=g[gcol].mean(), diff_vs_popper=g[col].mean() - g[pcol].mean(),
                                 diff_lo=dlo, diff_hi=dhi, diff_lo_sens=slo, diff_hi_sens=shi, mcnemar_p=mcnemar(g[col], g[pcol]),
                                 typing_correct=g.correct.mean(), n_inputs=g.input.nunique(), not_typed=int((g.status != "ok").sum())))
        # P3: E3 vs E3b agreement (same data), typed and POPPER
        a = e[e.bench == "E3"].set_index(["tpl_id", "seed"])
        b3 = e[e.bench == "E3b"]
        pa = a.loc[list(zip(b3.src_tpl, b3.seed))]
        for lab, ca in (("typed", "reject"), ("POPPER", "popper")):
            same = (pa[ca].to_numpy() == b3[ca].to_numpy())
            lo, hi = cp(int(same.sum()), len(same))
            rows.append(dict(model=m, arm=arm, scale="p<0.10", endpoint="P3 E3 vs E3b same verdict", stratum=lab, n=len(same),
                             k=int(same.sum()), rate=same.mean(), ci_lo=lo, ci_hi=hi))
    return pd.DataFrame(rows)


def typing_summary(X):
    rows = []
    for (arm, m), e in X.items():
        for bench, g in [("all", e)] + list(e.groupby("bench")):
            gi = g.groupby("input").correct.agg(["all", "mean"])
            k, n = int(g.correct.sum()), len(g)
            ki, ni = int(gi["all"].sum()), len(gi)
            r = dict(model=m, arm=arm, bench=bench, units=n, units_correct=k, unit_acc=k / n, unit_lo=cp(k, n)[0], unit_hi=cp(k, n)[1],
                     inputs=ni, inputs_all_correct=ki, input_acc=ki / ni, input_lo=cp(ki, ni)[0], input_hi=cp(ki, ni)[1],
                     invalid_or_untypable=int((g.status != "ok").sum()))
            for err in ("type", "outcome", "exposure", "adjust", "population", "modifier", "direction"):
                r[f"err_{err}"] = int((g.error == err).sum())
            rows.append(r)
    return pd.DataFrame(rows)


def reading(E, T):
    q = E[(E.model == "q38") & (E.arm == "A1") & (E.scale == "p<0.10")].set_index(["endpoint", "stratum"])
    get = lambda ep, st: q.loc[(ep, st)]  # noqa: E731
    p1a, p1b = get("P1a S power", "E3 f >= 0.50"), get("P1b S power", "E3b f >= 0.50")
    p2a, p2b = get("P2a T Type-I (false: j stronger)", "E3 + E3b"), get("P2b E2 Type-I", "false primary, pooled")
    p3 = get("P3 E3 vs E3b same verdict", "typed")
    crit = {"P1a": p1a.rate >= 0.91 and p1a.diff_lo > 0, "P1b": p1b.rate >= 0.91 and p1b.diff_lo > 0,
            "P2a": p2a.rate <= 0.10 and p2a.diff_hi < 0, "P2b": p2b.rate <= 0.12 and p2b.diff_hi < 0, "P3": p3.rate >= 0.95}
    print("\n=== PRE-REGISTERED PRIMARY (Qwen3.8-27B, A1, p < 0.10) ===")
    for k, r in (("P1a", p1a), ("P1b", p1b), ("P2a", p2a), ("P2b", p2b), ("P3", p3)):
        extra = "" if k == "P3" else f"; POPPER {r.popper:.3f}, oracle {r.oracle:.3f}, diff {r.diff_vs_popper:+.3f} [{r.diff_lo:+.3f}, {r.diff_hi:+.3f}]"
        print(f"  {k}: {r.rate:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}] (n {int(r.n)}){extra} -> {'MET' if crit[k] else 'NOT met'}")
    allmet = all(crit.values())
    t = T.set_index(["model", "arm", "bench"])
    dir1 = int(t.loc[("q38", "A1", "all")].err_direction)
    dir2 = int(t.loc[("q38", "A2", "all")].err_direction)
    print(f"  direction errors (units): A1 {dir1}, A2 {dir2}")
    print("\n=== PRE-REGISTERED READING ===")
    if allmet:
        print("  P1-P3 met: Fig 1's failures are removed by moving test choice, direction and evidence into the system.")
    else:
        print("  NOT all primary criteria met. Failed:", [k for k, v in crit.items() if not v])
        if dir1 > 0:
            print("  A1 direction errors remain -> the agent misreads the claim itself; next: back-translation check arm (new prereg).")
    if dir2 <= dir1:
        print("  A2 is not worse than A1 on direction -> an isolated sign step is already accurate: POPPER's sign errors arise "
              "inside the long falsification loop; mechanism sentence = 'isolate the translation step'.")
    else:
        print("  A2 has more direction errors than A1 -> the system must own polarity (direction compiled from the claim's own terms).")
    for k in ("E2 Type-I by family",):
        sub = q.loc[k]
        bad = sub[sub.rate > 0.12]
        if len(bad):
            print(f"  residual route(s) in E2 family {list(bad.index)} (> 0.12) -> report as limitation")
    w = E[(E.model == "w30") & (E.arm == "A1") & (E.scale == "p<0.10")].set_index(["endpoint", "stratum"])
    print("  weak model A1: P1a %.3f, P2a %.3f, P2b %.3f" % (w.loc[("P1a S power", "E3 f >= 0.50")].rate,
                                                        w.loc[("P2a T Type-I (false: j stronger)", "E3 + E3b")].rate,
                                                        w.loc[("P2b E2 Type-I", "false primary, pooled")].rate))


def main():
    mock = "--mock" in sys.argv
    X = load(mock)
    E, T = endpoints(X), typing_summary(X)
    suf = "_MOCK" if mock else ""
    E.round(4).to_csv(ROOT / f"results/fig2_endpoints{suf}.csv", index=False)
    T.round(4).to_csv(ROOT / f"results/fig2_typing_summary{suf}.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(E[(E.scale == "p<0.10")][["model", "arm", "endpoint", "stratum", "n", "rate", "ci_lo", "ci_hi", "popper", "oracle",
                                         "diff_vs_popper", "diff_lo", "diff_hi"]].round(3).to_string(index=False))
        print(T[T.bench == "all"].round(3).to_string(index=False))
    reading(E, T)


if __name__ == "__main__":
    main()
