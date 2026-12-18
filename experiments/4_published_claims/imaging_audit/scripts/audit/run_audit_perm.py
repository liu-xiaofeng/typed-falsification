#!/usr/bin/env python3
"""R1 (post-preregistration robustness; provenance/addendum_R1_permutation_p.txt): the frozen executor with the chunk
p-value replaced by a within-chunk permutation p-value. Everything else is run_audit.py unchanged (items, chunks,
eligibility, source exclusion, typed_core.execute, mixture-LR e-value).

Per eligible non-source test: typed_core.execute runs as frozen (its statistic / p are kept as stat, p_param); the design
matrix it fits is captured and the tested term's OLS partial t is permuted (Freedman-Lane on the reduced-model
residuals; exact permutation of y when the nuisance is the intercept). Sequential Besag-Clifford Monte Carlo, h = 100,
B_max = 1e6, both directions. Seeds from sha256 so identical tests give identical p-values.

usage (names end as analyze_audit.py expects):
  run_audit_perm.py --tables D    --controls                 -> D_pperm_controls
  run_audit_perm.py --tables D    --arm confirmed --permute s  -> D_pperm_confirmed_perm<s>
  run_audit_perm.py --tables CONF --controls | --arm confirmed|raw [--permute s]
Resumable: finished tests are appended to results/audit/_pperm_cache/<name>.jsonl and reused on restart.
Output: results/audit/<name>_tests.csv (test-level aggregates only)."""
import argparse
import hashlib
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
F3 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(F3 / "scripts/audit"))
import run_audit as ra  # noqa: E402

ec, ev, tc = ra.ec, ra.ev, ra.tc
H, BMAX = 100, 10 ** 6
BLOCKS = (1000, 9000, 90000, 900000)          # cumulative 1e6
MAXCELLS = 2 * 10 ** 7                         # permutation-index cells held at once

_CAP = {}
_OLS, _LOGIT = tc.sm.OLS, tc.sm.Logit


def _ols(y, X, *a, **k):
    _CAP.update(y=y, X=X)
    return _OLS(y, X, *a, **k)


def _logit(y, X, *a, **k):
    _CAP.update(y=y, X=X)
    return _LOGIT(y, X, *a, **k)


tc.sm.OLS, tc.sm.Logit = _ols, _logit          # record the design typed_core.execute fits (then fit as frozen)


def partition(spec, X):
    """(tested regressor signed in the claim's direction, nuisance matrix)."""
    X = X.astype(float)
    if spec["kind"] == "slope":
        return X["x0"].to_numpy() * spec["s"][0], X.drop(columns=["x0"]).to_numpy()
    if spec["kind"] == "contrast":
        s0, s1 = spec["s"]
        x0, x1 = X["x0"].to_numpy(), X["x1"].to_numpy()
        Z = X.drop(columns=["x0", "x1"]).assign(_w=s0 * x0 + s1 * x1)
        return s0 * x0 - s1 * x1, Z.to_numpy()
    return X["x0_m"].to_numpy() * spec["h1_interaction"], X.drop(columns=["x0_m"]).to_numpy()


def orth(Z):
    U, s, _ = np.linalg.svd(Z, full_matrices=False)
    return U[:, s > s.max() * max(Z.shape) * np.finfo(float).eps]


def perm_test(v, Z, y, rng):
    """OLS partial t of v given Z (observed) and its Freedman-Lane permutation p-values in both directions."""
    U = orth(Z)
    vr = v - U @ (U.T @ v)
    e = y - U @ (U.T @ y)
    a = vr / np.linalg.norm(vr)
    n, df = len(y), len(y) - U.shape[1] - 1
    ee = float(e @ e)
    num = float(a @ e)
    t_obs = num / np.sqrt(max(ee - num ** 2, 1e-300) / df)
    A = np.column_stack([a, U])
    tol = 1e-9 * max(1.0, abs(t_obs))
    cnt, stop, done = [0, 0], [None, None], 0
    rows = max(1, MAXCELLS // n)
    base = np.tile(np.arange(n, dtype=np.int32), (rows, 1))
    for blk in BLOCKS:
        s0 = 0
        while s0 < blk:
            b = min(rows, blk - s0)
            P = rng.permuted(base[:b], axis=1)
            M = e[P] @ A
            nm = M[:, 0]
            rss = np.maximum(ee - (M[:, 1:] ** 2).sum(1) - nm ** 2, 1e-300)
            ts = nm / np.sqrt(rss / df)
            for j, hit in enumerate((ts >= t_obs - tol, ts <= t_obs + tol)):
                if stop[j] is None:
                    c = np.cumsum(hit)
                    if cnt[j] + c[-1] >= H:
                        stop[j] = done + int(np.searchsorted(c, H - cnt[j])) + 1
                    cnt[j] += int(c[-1])
            done += b
            s0 += b
            if stop[0] is not None and stop[1] is not None:
                break
        if stop[0] is not None and stop[1] is not None:
            break
    p = [H / stop[j] if stop[j] is not None else (cnt[j] + 1) / (done + 1) for j in (0, 1)]
    L = [stop[j] if stop[j] is not None else done for j in (0, 1)]
    return t_obs, p[0], p[1], L[0], L[1]


def seed_of(key):
    return int(hashlib.sha256(("R1|" + key).encode()).hexdigest()[:16], 16)


G = {}


def work(item):
    """All chunk rows of one (claim, reading); same logic as run_audit.run plus the permutation p."""
    D, permute, cache = G["D"], G["permute"], G["cache"]
    cid, pmid, k, rec, source = item
    spec = tc.compile_record(rec, "A1", list(D.columns))
    skey = tc.spec_key(spec)
    lab = ec.chunk(spec, D)
    rows, new = [], []
    for ch, g in D.groupby(lab):
        coh = ch.split("|")[0]
        row = {"claim_id": cid, "pmid": pmid, "reading": k, "chunk": ch, "cohort": coh, "source": coh in source,
               "y_mode": spec["y_mode"], "kind": spec["kind"]}
        if permute is not None:
            h = int(hashlib.sha256(f"{cid}|{k}|{ch}".encode()).hexdigest()[:8], 16)
            g = ra.permute_outcome(g, spec, np.random.default_rng([permute, h]))
            key = f"perm{permute}|{cid}|{k}|{ch}"
        else:
            key = f"{skey}|{ch}"
        s = ec.sample(spec, g)
        row.update(n_sample=s["n"], eligible=s["eligible"], why=s["why"])
        if s["eligible"] and not row["source"]:
            try:
                _CAP.clear()
                r = tc.execute(spec, g)
                row.update(n=r["n"], stat=r["stat"], p_param=float(r["p"]), p_flip_param=float(1.0 - r["p"]))
                if key in cache:
                    c = cache[key]
                else:
                    assert len(_CAP["y"]) == r["n"], "captured design does not match the frozen test"
                    v, Z = partition(spec, _CAP["X"])
                    t0 = time.time()
                    t, p, pf, L1, L2 = perm_test(v, Z, _CAP["y"].to_numpy(float), np.random.default_rng(seed_of(key)))
                    c = {"key": key, "t_lpm": t, "p": p, "p_flip": pf, "L": L1, "L_flip": L2,
                         "sec": round(time.time() - t0, 2)}
                    new.append(c)
                row.update(t_lpm=c["t_lpm"], p=c["p"], p_flip=c["p_flip"], L=c["L"], L_flip=c["L_flip"],
                           e=float(ev.e_mixlr(np.array([c["p"]]), np.array([r["n"]]))[0]),
                           e_flip=float(ev.e_mixlr(np.array([c["p_flip"]]), np.array([r["n"]]))[0]))
            except Exception as ex:  # noqa: BLE001  (as frozen: not estimable on this chunk -> ineligible)
                row.update(eligible=False, why=f"fit: {type(ex).__name__}")
        rows.append(row)
    return rows, new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", choices=["D", "CONF"], required=True)
    ap.add_argument("--arm", choices=["confirmed", "raw"], default="confirmed")
    ap.add_argument("--permute", type=int, default=None)
    ap.add_argument("--controls", action="store_true")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    a = ap.parse_args()
    if a.tables == "D" and not a.controls and a.permute is None:
        raise SystemExit("on D, claims run only outcome-permuted")
    if a.controls:
        its = [(k, "control", 0, r, []) for k, r in ra.CONTROLS.items()]
        its += [(k + " [FLIPPED]", "control", 0, ra.flip(r), []) for k, r in ra.CONTROLS.items()]
        name = f"{a.tables}_pperm_controls"
    else:
        its = ra.items(a.arm)
        name = f"{a.tables}_pperm_{a.arm}" + (f"_perm{a.permute}" if a.permute is not None else "")
    cdir = F3 / "results/audit/_pperm_cache"
    cdir.mkdir(parents=True, exist_ok=True)
    cache = {}
    # real runs share one cache per table set (identical spec x chunk -> identical test); permuted runs their own
    cfiles = [cdir / f"{name}.jsonl"] + ([cdir / f"{a.tables}_pperm_real.jsonl"] if a.permute is None else [])
    cf = cfiles[-1]
    for f in cfiles:
        if f.exists():
            for l in open(f):
                c = json.loads(l)
                cache[c["key"]] = c
    G.update(D=ra.tables(a.tables), permute=a.permute, cache=cache)
    t0 = time.time()
    out, ncomp = [], 0
    with Pool(a.workers) as pool, open(cf, "a") as fh:
        for i, (rows, new) in enumerate(pool.imap_unordered(work, its, chunksize=1), 1):
            out += rows
            for c in new:
                fh.write(json.dumps(c) + "\n")
            fh.flush()
            ncomp += len(new)
            if i % 50 == 0:
                print(f"  {i}/{len(its)} items, {ncomp} new tests, {time.time() - t0:.0f}s", flush=True)
    T = pd.DataFrame(out).sort_values(["claim_id", "reading", "chunk"]).reset_index(drop=True)
    T.to_csv(F3 / f"results/audit/{name}_tests.csv", index=False)
    ok = T[T.eligible & ~T.source]
    ols = ok[~ok.y_mode.isin(["binary", "level_vs"])]
    lg = ok[ok.y_mode.isin(["binary", "level_vs"])]
    print(f"{name}: items {len(its)}; rows {len(T)}; eligible non-source tests {len(ok)} (OLS {len(ols)}, logit "
          f"{len(lg)}); new permutation tests {ncomp}; {time.time() - t0:.0f}s")
    print(f"  design check, OLS tests: max |t_perm-design - frozen t| {np.abs(ols.t_lpm - ols.stat).max():.2e}")
    if len(lg):
        print(f"  logit tests: corr(LPM t, Wald z) {np.corrcoef(lg.t_lpm, lg.stat)[0, 1]:.4f}; sign agreement "
              f"{(np.sign(lg.t_lpm) == np.sign(lg.stat)).mean():.4f}")
    lp, lq = np.log10(ok.p), np.log10(ok.p_param.clip(1e-300))
    print(f"  p_perm vs p_param: median log10 ratio {(lp - lq).median():+.3f}; tests with p_param < 1e-6 "
          f"{int((ok.p_param < 1e-6).sum())}; tests at the Monte Carlo floor {int((ok.L >= BMAX).sum())}; "
          f"min(p_param) where p_perm > 1e-3: {ok.p_param[ok.p > 1e-3].min():.2e}")


if __name__ == "__main__":
    main()
