#!/usr/bin/env python3
"""RC (NOTE R-C1 of provenance/prespecified_Fig3.txt; post hoc, after review 9): empirical within-chunk correlation of
the readings of a claim, and the homogeneity simulation of reading discordance rerun with it.

Audit arm: CONF_confirmed with the ten adjudicated source pairs of VAL-S treated as source cohorts (the corrected audit,
primary since 12-12); --frozen uses the frozen arm instead.
1. For every (claim, chunk) in which >= 2 testable readings of the claim have an eligible non-source test, the people
   (rows) of the chunk are resampled with replacement (B = 200; seed from the claim, chunk and 20261212); every such
   reading is re-tested on each resample with the frozen eligibility and test (exec_core.sample, typed_core.execute);
   z = Phi^-1(1 - p) with p clipped to [1e-12, 1 - 1e-12]; Pearson correlation of z between readings over resamples
   where both were estimable; pairs with < 100 joint resamples get 0. Each matrix is projected to the nearest
   correlation matrix (eigenvalue floor 1e-6).
2. Homogeneity simulation exactly as analyze_audit.expected_discordance (claim effect = pooled d over all its tests,
   z = d sqrt(n) + noise, mixture-LR e-values, reading e = product over chunks, reading-level e-BH q 0.10, discordance
   among claims with >= 2 testable readings), with noise ~ N(0, R_chunk) per (claim, chunk) instead of a fixed rho;
   2,000 simulations, seed 20261117. Also fixed rho 0.8 / 0.5 / 0.25 / 0 for comparison (2,000 each).
   P = (#{sim >= observed} + 1) / (2,000 + 1).
3. Row-identity check: person_code duplicates within and across cohorts (counts only).
Person-level data are read only inside this job; the output is aggregates only.
usage: reading_corr.py [--frozen] [--workers 32] [--boot 200] [--nsim 2000]"""
import argparse
import hashlib
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.dont_write_bytecode = True
F3 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(F3 / "scripts/audit"))
import run_audit as RA  # noqa: E402  (sets the import paths of exec_core / typed_core / evalues)
import analyze_audit as AA  # noqa: E402

ec, tc, ev = RA.ec, RA.tc, RA.ev
VAL = F3.parents[2] / "experiments/3_record_checks/consistency_checks"
G = {}


def corrected_tests(frozen):
    T = pd.read_csv(F3 / "results/audit/CONF_confirmed_tests.csv", dtype={"pmid": str})
    if not frozen:
        conf = {(str(p), c) for p, c in json.load(open(VAL / "results/VAL_S_confirmed_missed.json"))}
        hit = np.array([(p, c) in conf for p, c in zip(T.pmid, T.cohort)])
        T.loc[hit, "source"] = True
    return T


def boot_group(task):
    cid, ch, ks = task
    D, specs = G["D"], G["specs"]
    rows = G["rows"][(cid, ch)]
    g = D.iloc[rows]
    seed = int(hashlib.sha256(f"{cid}|{ch}|20261212".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    Z = np.full((G["boot"], len(ks)), np.nan)
    for b in range(G["boot"]):
        gb = g.iloc[rng.integers(0, len(g), len(g))]
        for j, k in enumerate(ks):
            sp = specs[(cid, k)]
            try:
                if not ec.sample(sp, gb)["eligible"]:
                    continue
                p = float(tc.execute(sp, gb)["p"])
                Z[b, j] = stats.norm.isf(min(max(p, 1e-12), 1 - 1e-12))
            except Exception:  # noqa: BLE001  (not estimable on this resample)
                pass
    m = len(ks)
    R = np.eye(m)
    njoint = []
    for i in range(m):
        for j in range(i + 1, m):
            ok = np.isfinite(Z[:, i]) & np.isfinite(Z[:, j])
            njoint.append(int(ok.sum()))
            if ok.sum() >= 100 and Z[ok, i].std() > 0 and Z[ok, j].std() > 0:
                R[i, j] = R[j, i] = float(np.corrcoef(Z[ok, i], Z[ok, j])[0, 1])
    w, V = np.linalg.eigh(R)
    if w.min() < 1e-6:
        R = V @ np.diag(np.maximum(w, 1e-6)) @ V.T
        d = np.sqrt(np.diag(R))
        R = R / np.outer(d, d)
    return cid, ch, ks, R.tolist(), njoint


def simulate(ok, Rk, groups, nsim, rng, rho=None):
    """analyze_audit.expected_discordance with per-(claim, chunk) correlation matrices (or a fixed rho)."""
    ok = ok.sort_values(["claim_id", "reading", "chunk"]).reset_index(drop=True)
    theta = ok.groupby("claim_id").apply(lambda g: (g.stat * np.sqrt(g.n)).sum() / g.n.sum())
    mu = (ok.claim_id.map(theta) * np.sqrt(ok.n)).to_numpy()
    n = ok.n.to_numpy().astype(float)
    rkey = ok.claim_id + "\x00" + ok.reading.astype(str)
    starts = np.r_[0, np.flatnonzero(rkey.to_numpy()[1:] != rkey.to_numpy()[:-1]) + 1]
    rclaim = ok.claim_id.to_numpy()[starts]
    nread = pd.Series(rclaim).value_counts()
    multi = set(nread[nread >= 2].index)
    ismulti = np.array([c in multi for c in rclaim])
    pos = {(c, r, ch): i for i, (c, r, ch) in enumerate(ok[["claim_id", "reading", "chunk"]].itertuples(index=False))}
    blocks = []
    for (cid, ch), (ks, R) in Rk.items():
        idx = np.array([pos[(cid, k, ch)] for k in ks])
        blocks.append((idx, np.linalg.cholesky(np.asarray(R))))
    cc = ok.groupby(["claim_id", "chunk"]).ngroup().to_numpy()
    out = []
    for _ in range(nsim):
        if rho is None:
            eps = rng.standard_normal(len(ok))
            for idx, L in blocks:
                eps[idx] = L @ rng.standard_normal(len(idx))
        else:
            eps = np.sqrt(rho) * rng.standard_normal(cc.max() + 1)[cc] + np.sqrt(1 - rho) * rng.standard_normal(len(ok))
        e = ev.e_mixlr(stats.norm.sf(mu + eps), n)
        with np.errstate(divide="ignore", over="ignore"):
            le = np.add.reduceat(np.log(e), starts)
            disc = ev.ebh(np.exp(le), AA.Q)
        d = pd.DataFrame({"c": rclaim[ismulti], "d": disc[ismulti]}).groupby("c").d.agg(["any", "all"])
        out.append(float((d["any"] & ~d["all"]).mean()))
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frozen", action="store_true")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--nsim", type=int, default=2000)
    a = ap.parse_args()
    arm = "CONF_confirmed (frozen)" if a.frozen else "CONF_confirmed with VAL-S source pairs (corrected)"
    T = corrected_tests(a.frozen)
    R, ok = AA.readings(T)
    g = R.groupby("claim_id").reading.nunique()
    multi = set(g[g >= 2].index)
    # observed discordance (as analyze_audit E2)
    R["disc_read"] = ev.ebh(R.e.to_numpy(), AA.Q)
    m = R.groupby("claim_id").disc_read.agg(["any", "all", "size"])
    m = m[m["size"] >= 2]
    kd, nm = int((m["any"] & ~m["all"]).sum()), len(m)
    obs = kd / nm
    # data and specs
    D = RA.tables("CONF")
    cols = list(D.columns)
    specs, lab = {}, {}
    for cid, pmid, k, rec, src in RA.items("confirmed"):
        if cid in multi:
            specs[(cid, k)] = tc.compile_record(rec, "A1", cols)
    okm = ok[ok.claim_id.isin(multi)]
    tasks, rows = [], {}
    for (cid, ch), gg in okm.groupby(["claim_id", "chunk"]):
        ks = sorted(gg.reading.unique().tolist())
        if len(ks) < 2:
            continue
        sp = specs[(cid, ks[0])]
        key = json.dumps(sorted(ec.families(sp)))
        if key not in lab:
            lab[key] = ec.chunk(sp, D)
        rows[(cid, ch)] = np.flatnonzero(lab[key].eq(ch).to_numpy())
        tasks.append((cid, ch, ks))
    G.update(D=D, specs=specs, rows=rows, boot=a.boot)
    with Pool(a.workers) as pool:
        res = pool.map(boot_group, tasks, chunksize=1)
    Rk = {(cid, ch): (ks, Rm) for cid, ch, ks, Rm, _ in res}
    pair_r = np.array([Rm[i][j] for _, _, ks, Rm, _ in res for i in range(len(ks)) for j in range(i + 1, len(ks))])
    nj = np.array([x for *_, njs in res for x in njs])
    od = F3 / "results/audit_sv"
    od.mkdir(exist_ok=True)
    json.dump([{"claim_id": c, "chunk": ch, "readings": ks, "R": Rm, "n_joint": njs} for c, ch, ks, Rm, njs in res],
              open(od / f"RC_reading_corr{'_frozen' if a.frozen else ''}.json", "w"))
    L = [f"RC ({arm}); claims with >= 2 testable readings {nm}; observed discordant {kd}/{nm} = {obs:.3f}",
         f"  (claim, chunk) groups with >= 2 tested readings {len(tasks)}; reading pairs {len(pair_r)}; bootstrap B {a.boot}",
         f"  pairs with < 100 joint resamples (set to 0) {int((nj < 100).sum())}",
         f"  pairwise correlation of z: median {np.median(pair_r):.3f}, IQR [{np.quantile(pair_r, .25):.3f}, "
         f"{np.quantile(pair_r, .75):.3f}], 5-95% [{np.quantile(pair_r, .05):.3f}, {np.quantile(pair_r, .95):.3f}]; "
         f"share < 0.5 {np.mean(pair_r < 0.5):.3f}; share < 0.25 {np.mean(pair_r < 0.25):.3f}"]
    rng = np.random.default_rng(AA.SEED)
    for rho in (None, 0.8, 0.5, 0.25, 0.0):
        sim = simulate(ok, Rk, None, a.nsim, rng, rho)
        k = int((sim >= obs - 1e-12).sum())
        L.append(f"  expected under homogeneity ({'empirical R' if rho is None else f'rho {rho}'}): {sim.mean():.3f} "
                 f"[{np.quantile(sim, .025):.3f}, {np.quantile(sim, .975):.3f}]; excess {obs - sim.mean():+.3f}; "
                 f"sims >= obs {k}/{a.nsim}; P {(k + 1) / (a.nsim + 1):.4f}")
    pc = D["person_code"].astype(str)
    L.append(f"  rows {len(D)}; unique person_code {pc.nunique()}; duplicated codes within a cohort "
             f"{int(D.duplicated(['cohort', 'person_code']).sum())}; codes in > 1 cohort "
             f"{int((D.groupby('person_code').cohort.nunique() > 1).sum())}")
    (od / f"RC_reading_corr{'_frozen' if a.frozen else ''}.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
