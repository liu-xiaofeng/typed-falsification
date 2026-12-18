#!/usr/bin/env python3
"""Fig 3 analysis of an executor output (results/audit/<name>_tests.csv). Aggregates only.
  reading e-value  product of chunk e-values over its eligible non-source chunks (mixture LR, frozen grid)
  claim e-value    minimum over the claim's TESTABLE readings (readings with no eligible chunk are dropped and counted)
  E1  replication: e-BH (q 0.10) over testable claims; share discovered, Clopper-Pearson 95% CI and a cluster
      bootstrap by paper (PMID; B 2000, seed 20261117)
  E2  operationalisation sensitivity: reading-level e-BH (q 0.10) over all testable readings; among claims with >= 2
      testable readings, share discordant (>= 1 reading discovered and >= 1 not). Because low power alone creates
      discordance, the expected share under HOMOGENEITY is simulated (each claim's common effect = fixed-effect pooled
      d over all its reading x chunk tests; within-chunk correlation of readings 0.8, sensitivity 0.5 / 0.95; 500
      simulations; the same reading-level e-BH). Reported: observed, expected (95% simulation interval), excess,
      P(simulated >= observed).
  E3  reversals: e-BH (q 0.10) over the flipped-direction claim e-values; every reversal listed.
  E4  where non-discovery concentrates: logistic GEE (exchangeable, clustered by paper) of discovery on exposure family,
      outcome family, population restriction, approximation flag, log total n (descriptive).
  Effects: per reading, fixed-effect pooled standardised effect d = sum(stat sqrt(n)) / sum(n), SE 1/sqrt(sum n);
      DerSimonian-Laird random effects over chunks with I^2.
  Controls (N1): e-BH over the 6 controls and, separately, over the 6 flipped controls (stop rule: any flipped control
      discovered = pipeline sign error). Permuted runs (N2): number of discoveries (all false).
usage: analyze_audit.py <name> [--sim 500]"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.dont_write_bytecode = True
F3 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(F3 / "scripts/stats"))
import evalues as ev  # noqa: E402

Q, SEED, B = 0.10, 20261117, 2000


def cp(k, n):
    lo = stats.beta.ppf(0.025, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)


def cluster_boot(x, groups, rng):
    df = pd.DataFrame({"x": x.astype(float).values, "g": groups.values})
    gs = df.groupby("g").x.agg(["sum", "count"])
    idx = rng.integers(0, len(gs), size=(B, len(gs)))
    s, c = gs["sum"].to_numpy()[idx].sum(1), gs["count"].to_numpy()[idx].sum(1)
    r = s / np.maximum(c, 1)
    return float(np.quantile(r, 0.025)), float(np.quantile(r, 0.975))


def readings(T):
    ok = T[T.eligible & ~T.source & T.p.notna()].copy()
    ok["sq"] = ok.stat * np.sqrt(ok.n)
    R = ok.groupby(["claim_id", "pmid", "reading"]).agg(
        e=("e", "prod"), e_flip=("e_flip", "prod"), n_total=("n", "sum"), n_chunks=("chunk", "nunique"),
        sq=("sq", "sum")).reset_index()
    R["d_fe"] = R.sq / R.n_total
    R["se_fe"] = 1 / np.sqrt(R.n_total)
    re = []
    for (cid, k), g in ok.groupby(["claim_id", "reading"]):
        d, v = (g.stat / np.sqrt(g.n)).to_numpy(), (1 / g.n).to_numpy()
        w = 1 / v
        dfe = (w * d).sum() / w.sum()
        qq = (w * (d - dfe) ** 2).sum()
        tau2 = max(0.0, (qq - (len(d) - 1)) / (w.sum() - (w ** 2).sum() / w.sum())) if len(d) > 1 else 0.0
        ws = 1 / (v + tau2)
        dre = (ws * d).sum() / ws.sum()
        i2 = max(0.0, (qq - (len(d) - 1)) / qq) if len(d) > 1 and qq > 0 else 0.0
        re.append({"claim_id": cid, "reading": k, "d_re": dre, "se_re": 1 / np.sqrt(ws.sum()), "I2": i2})
    return R.merge(pd.DataFrame(re), on=["claim_id", "reading"]), ok


def expected_discordance(ok, R, rho, nsim, rng):
    """Discordance share among claims with >= 2 testable readings under homogeneity (common effect per claim)."""
    theta = ok.groupby("claim_id").apply(lambda g: (g.stat * np.sqrt(g.n)).sum() / g.n.sum())
    keys = R[["claim_id", "reading"]].to_numpy()
    tests = ok[["claim_id", "reading", "chunk", "n"]]
    multi = R.groupby("claim_id").reading.nunique()
    multi = set(multi[multi >= 2].index)
    tests = tests.assign(th=tests.claim_id.map(theta))
    out = []
    for _ in range(nsim):
        u = {(c, ch): rng.standard_normal() for c, ch in tests[["claim_id", "chunk"]].drop_duplicates().to_numpy()}
        z = tests.th * np.sqrt(tests.n) + np.sqrt(rho) * np.array([u[(c, ch)] for c, ch in
                                                                     tests[["claim_id", "chunk"]].to_numpy()]) \
            + np.sqrt(1 - rho) * rng.standard_normal(len(tests))
        e = ev.e_mixlr(stats.norm.sf(z.to_numpy()), tests.n.to_numpy().astype(float))
        er = pd.Series(e).groupby([tests.claim_id.values, tests.reading.values]).prod()
        er = er.reindex(pd.MultiIndex.from_arrays(keys.T))
        disc = pd.Series(ev.ebh(er.to_numpy(), Q), index=er.index)
        g = disc.groupby(level=0).agg(["any", "all"])
        g = g[g.index.isin(multi)]
        out.append(float((g["any"] & ~g["all"]).mean()))
    return np.array(out)


def features():
    """Claim features for E4 (public text): exposure / outcome family of the first reading, population restriction,
    approximation flag, source set."""
    fam = lambda c: ("amyloid" if c.startswith("amyloid_") else "tau" if c.startswith("tau_") else "FDG" if c.startswith(  # noqa: E731
        "fdg_") else "MRI" if c.startswith(("hippocampus", "brain_mask")) else "other (demographic, genetic, clinical)")
    rows = []
    for l in open(F3 / "lit/t_claim_readings.jsonl"):
        c = json.loads(l)
        r = next(x["record"] for x in c["readings"] if "record" in x)
        e = r.get("exposure") or (r.get("exposures") or [{}])[0]
        ex = e.get("column") or ("amyloid" if "amyloid" in json.dumps(e) else "group")
        y = r["outcome"]["column"]
        out = ("diagnosis/progression" if y in ("diagnosis", "progressed_to_worse_diagnosis") else
               "cognition" if y.startswith(("mmse", "cdr", "adas")) else "imaging")
        pop = r.get("population") or {}
        popl = pop.get("level") or pop.get("subgroup") or "none"
        rows.append({"claim_id": c["claim_id"], "set": c["set"], "exposure_family": fam(ex) if ex != "group" else "group",
                     "outcome_family": out, "population": popl, "approx": bool(c["flags"])})
    return pd.DataFrame(rows)


def e4(claims):
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    X = claims.merge(features(), on="claim_id")   # (a variable named C would shadow patsy's C())
    X["y"] = X.disc.astype(float)
    X["logn"] = np.log(X.n_total)
    X["pop"] = np.where(X.population.isin(["CN", "MCI", "Dementia"]), X.population,
                        np.where(X.population == "none", "none", "other"))
    lines = ["E4 discovery share by group (descriptive):"]
    for col in ("set", "exposure_family", "outcome_family", "pop", "approx"):
        g = X.groupby(col).y.agg(["mean", "size"])
        lines.append(f"   {col}: " + "; ".join(f"{k} {v['mean']:.2f} (n {int(v['size'])})" for k, v in g.iterrows()))
    if min(X.y.sum(), (1 - X.y).sum()) < 5:
        lines.append("   GEE not estimated: fewer than 5 claims in one outcome class")
        return lines
    try:
        m = smf.gee("y ~ C(outcome_family) + C(pop) + approx + logn", groups="pmid", data=X,
                    family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
        lines.append("   GEE (clustered by paper) log-odds: " + "; ".join(
            f"{k} {v:+.2f} [{m.conf_int().loc[k, 0]:+.2f}, {m.conf_int().loc[k, 1]:+.2f}]" for k, v in m.params.items()))
    except Exception as ex:  # noqa: BLE001
        lines.append(f"   GEE not estimable: {type(ex).__name__}")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--sim", type=int, default=500)
    a = ap.parse_args()
    T = pd.read_csv(F3 / f"results/audit/{a.name}_tests.csv", dtype={"pmid": str})
    rng = np.random.default_rng(SEED)
    R, ok = readings(T)
    allreads = T.groupby("claim_id").reading.nunique()
    C = R.groupby(["claim_id", "pmid"]).agg(e=("e", "min"), e_flip=("e_flip", "min"), n_testable=("reading", "nunique"),
                                            n_total=("n_total", "min")).reset_index()
    C["n_readings"] = C.claim_id.map(allreads)
    C["disc"] = ev.ebh(C.e.to_numpy(), Q)
    C["rev"] = ev.ebh(C.e_flip.to_numpy(), Q)
    lines = [f"{a.name}: claims in the input {T.claim_id.nunique()}; testable {len(C)}; testable readings {len(R)} of "
             f"{int(allreads.sum())}; tests {len(ok)}"]
    if a.name.endswith("_controls"):
        for flipped in (False, True):
            S = C[C.claim_id.str.endswith("[FLIPPED]") == flipped].copy()
            S["disc"] = ev.ebh(S.e.to_numpy(), Q)
            for _, r in S.iterrows():
                d = R[R.claim_id == r.claim_id].iloc[0]
                lines.append(f"  {r.claim_id:48s} discovered {bool(r.disc)!s:5s} log10 e {np.log10(max(r.e, 1e-300)):8.1f} "
                             f"chunks {int(d.n_chunks)} n {int(d.n_total)} d_RE {d.d_re:+.3f} (I2 {d.I2:.2f})")
            if flipped:
                lines.append(f"  N1 stop rule (any flipped control discovered): {'STOP' if S.disc.any() else 'pass'}")
    else:
        k, n = int(C.disc.sum()), len(C)
        lo, hi = cp(k, n)
        blo, bhi = cluster_boot(C.disc, C.pmid, rng)
        lines.append(f"E1 discovered {k}/{n} = {k / n:.3f} [CP {lo:.3f}, {hi:.3f}; cluster-bootstrap {blo:.3f}, {bhi:.3f}]")
        kr = int(C.rev.sum())
        lines.append(f"E3 reversals {kr}/{n}: {sorted(C.claim_id[C.rev])}")
        R["disc_read"] = ev.ebh(R.e.to_numpy(), Q)
        g = R.groupby("claim_id").disc_read.agg(["any", "all", "size"])
        m = g[g["size"] >= 2]
        obs = float((m["any"] & ~m["all"]).mean()) if len(m) else float("nan")
        kd = int((m["any"] & ~m["all"]).sum())
        lo, hi = cp(kd, len(m))
        lines.append(f"E2 discordant {kd}/{len(m)} = {obs:.3f} [CP {lo:.3f}, {hi:.3f}]")
        if a.sim and len(m):
            for rho in (0.8, 0.5, 0.95):
                sim = expected_discordance(ok, R, rho, a.sim, rng)
                lines.append(f"   expected under homogeneity (rho {rho}): {sim.mean():.3f} "
                             f"[{np.quantile(sim, .025):.3f}, {np.quantile(sim, .975):.3f}]; excess {obs - sim.mean():+.3f}; "
                             f"P(sim >= obs) {np.mean(sim >= obs):.3f}")
        lines += e4(C)
        S = C.merge(features()[["claim_id", "set"]], on="claim_id")
        for st, g in S.groupby("set"):
            k2, n2 = int(g.disc.sum()), len(g)
            lo2, hi2 = cp(k2, n2)
            lines.append(f"E1 by set {st}: {k2}/{n2} = {k2 / n2:.3f} [CP {lo2:.3f}, {hi2:.3f}]")
        lines.append(f"readings dropped as untestable: {int(allreads.sum()) - len(R)}; claims untestable: "
                     f"{T.claim_id.nunique() - len(C)}")
        lines.append(f"effects (testable readings): median d_RE {R.d_re.median():+.3f}; share with d_RE > 0 "
                     f"{(R.d_re > 0).mean():.3f}; median I2 {R.I2.median():.2f}")
    od = F3 / "results/audit"
    C.to_csv(od / f"{a.name}_claims.csv", index=False)
    R.to_csv(od / f"{a.name}_readings.csv", index=False)
    (od / f"{a.name}_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
