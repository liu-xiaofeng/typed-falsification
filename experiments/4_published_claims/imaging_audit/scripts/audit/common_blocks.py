#!/usr/bin/env python3
"""CB (exploratory, 2026-12-14; after the reviews of 12-13): do the readings of a claim disagree because they are
different readings, or because they were tested in different cohort-tracer blocks?

Inputs (test-level and literature-level aggregates only; no participant data are read), corrected audit = results/audit_sv
(results/audit when the script sits in the shadow tree fig3_audit_sv):
  CONF_confirmed_tests.csv, CONF_pperm_confirmed_tests.csv   one row per test (reading x block)
  RC_reading_corr.json                                       empirical correlation of readings per block (reading_corr.py)
  lit/t_claim_readings.jsonl                                 records of the readings (public claim text)
  fidelity/results/FC_readings.csv                           consensus fidelity group of each reading (step 6a; skipped
                                                             when the file is absent, as in the public release)

Steps
  1  reproduce the main analysis: claim-level e-BH (154/241; 161 with permutation P values), reading-level e-BH,
     discordant claims among those with >= 2 testable readings (31/137).
  2  block structure of the 137 claims: all testable readings on identical blocks / some block shared by all / none.
     Expected discordance under homogeneity in the MAIN design, by this structure (no restriction, no new threshold).
  3  restricted design: the readings of a claim keep only the blocks that all its testable readings share; reading e-value
     = product over those blocks. Claims without a shared block leave the rate (their readings stay in the e-BH family
     with their original e-values; variant 'null': with e = 1). Two decision rules: the threshold of the main
     reading-level e-BH held fixed, and e-BH re-run on the restricted evidence.
  4  homogeneity simulation in the restricted design (model of analyze_audit.expected_discordance: common effect per
     claim = pooled d over the tests of the design, z = d sqrt(n) + noise, block noise shared by the readings of a claim
     with correlation rho; mixture-LR e-values; reading-level e-BH over the same family; 500 simulations, seed 20261117,
     rho 0.8 then 0.5 then 0.95), and with the empirical correlation matrices of reading_corr.py (2,000 simulations,
     P = (k + 1) / 2,001). The simulation code is the vectorised form used in reading_corr.simulate, with two changes:
     the rate is taken over a given set of claims, and simulated P values can be floored (permutation rule, as
     analyze_perm.py).
  5  the CDR-SB / MMSE pairs: readings of one claim that differ only in the slope of CDR-SB versus MMSE, on all their
     blocks and on the blocks the two share.
  6  exploration: discordance by fidelity of the tested readings and by the record element that varies across readings.
Outputs: CB_common_blocks.csv (long table) and CB_common_blocks.txt in the corrected-audit directory.
usage: common_blocks.py [--nsim 500] [--nsim-emp 2000] [--replay]"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.dont_write_bytecode = True
F3 = Path(__file__).resolve().parents[2]
A = F3 / "results/audit_sv" if (F3 / "results/audit_sv").is_dir() else F3 / "results/audit"     # corrected audit
FCF = F3.parents[2] / "experiments/4_published_claims/imaging_audit/fidelity/results/FC_readings.csv"
sys.path.insert(0, str(F3 / "scripts/stats"))
sys.path.insert(0, str(F3 / "scripts/audit"))
import evalues as ev  # noqa: E402
import analyze_audit as AA  # noqa: E402

Q, SEED = AA.Q, AA.SEED
FLOOR = 1.0 / (10 ** 6 + 1)          # Monte Carlo floor of the permutation P values (analyze_perm.py)
ROWS, LINES = [], []


def say(s=""):
    LINES.append(s)
    print(s)


def rec(analysis, rule, item, k=None, n=None, value=None, lo=None, hi=None, note=""):
    ROWS.append(dict(analysis=analysis, p_value_rule=rule, item=item, k=k, n=n, value=value, lo=lo, hi=hi, note=note))


def cp(k, n):
    return AA.cp(k, n) if n else (float("nan"), float("nan"))


def discordant(R, col):
    g = R.groupby("claim_id")[col].agg(["any", "all", "size"])
    return (g["any"] & ~g["all"]) & (g["size"] >= 2)


def simulate(ok, rho, nsim, rng, sets, Rk=None, floor=None):
    """Share of discordant claims under homogeneity, over each set of claims in `sets` (dict name -> set of claim ids).
    ok = the tests of the design (claim_id, reading, chunk, n, stat). Fixed rho, or the matrices Rk if rho is None."""
    ok = ok.sort_values(["claim_id", "reading", "chunk"]).reset_index(drop=True)
    theta = ok.groupby("claim_id").apply(lambda g: (g.stat * np.sqrt(g.n)).sum() / g.n.sum())
    mu = (ok.claim_id.map(theta) * np.sqrt(ok.n)).to_numpy()
    n = ok.n.to_numpy().astype(float)
    rkey = (ok.claim_id + "\x00" + ok.reading.astype(str)).to_numpy()
    starts = np.r_[0, np.flatnonzero(rkey[1:] != rkey[:-1]) + 1]
    rclaim = ok.claim_id.to_numpy()[starts]
    cc = ok.groupby(["claim_id", "chunk"]).ngroup().to_numpy()
    blocks = []
    if rho is None:
        pos = {(c, r, ch): i for i, (c, r, ch) in enumerate(ok[["claim_id", "reading", "chunk"]].itertuples(index=False))}
        for (cid, ch), (ks, Rm) in Rk.items():
            idx = [pos[(cid, k, ch)] for k in ks if (cid, k, ch) in pos]
            if len(idx) < 2:
                continue
            keep = [j for j, k in enumerate(ks) if (cid, k, ch) in pos]
            blocks.append((np.array(idx), np.linalg.cholesky(np.asarray(Rm)[np.ix_(keep, keep)])))
    out = {k: [] for k in sets}
    for _ in range(nsim):
        if rho is None:
            eps = rng.standard_normal(len(ok))
            for idx, L in blocks:
                eps[idx] = L @ rng.standard_normal(len(idx))
        else:
            eps = np.sqrt(rho) * rng.standard_normal(cc.max() + 1)[cc] + np.sqrt(1 - rho) * rng.standard_normal(len(ok))
        p = stats.norm.sf(mu + eps)
        if floor:
            p = np.maximum(p, floor)
        e = ev.e_mixlr(p, n)
        with np.errstate(divide="ignore", over="ignore"):
            disc = ev.ebh(np.exp(np.add.reduceat(np.log(e), starts)), Q)
        d = pd.DataFrame({"c": rclaim, "d": disc}).groupby("c").d.agg(["any", "all", "size"])
        dd = (d["any"] & ~d["all"]) & (d["size"] >= 2)
        for k, s in sets.items():
            out[k].append(float(dd[dd.index.isin(s)].mean()))
    return {k: np.array(v) for k, v in out.items()}


def load(name):
    T = pd.read_csv(A / f"{name}_tests.csv", dtype={"pmid": str})
    R, ok = AA.readings(T)
    R["disc_read"] = ev.ebh(R.e.to_numpy(), Q)
    C = R.groupby(["claim_id", "pmid"]).agg(e=("e", "min"), n_testable=("reading", "nunique")).reset_index()
    C["disc"] = ev.ebh(C.e.to_numpy(), Q)
    return T, R, ok, C


def structure(ok):
    """Per multi-reading claim: blocks shared by all its testable readings and whether all readings sit on identical blocks."""
    b = ok.groupby(["claim_id", "reading"]).chunk.agg(frozenset)
    g = b.groupby(level=0)
    S = pd.DataFrame({"n_read": g.size(), "common": g.agg(lambda x: frozenset.intersection(*x)),
                      "identical": g.nunique().eq(1)})
    S = S[S.n_read >= 2]
    S["group"] = np.where(S.identical, "identical blocks", np.where(S.common.map(len) > 0, "some block shared by all", "no shared block"))
    return S, b


def restrict(ok, S):
    """Tests of the restricted design: for claims with a shared block, only the shared blocks; other claims unchanged."""
    com = S.common[S.common.map(len) > 0]
    keep = np.array([(c not in com.index) or (ch in com[c]) for c, ch in zip(ok.claim_id, ok.chunk)])
    return ok[keep].copy()


def one_rule(name, rule, a, Rk):
    T, R, ok, C = load(name)
    floor = FLOOR if rule == "permutation" else None
    # ---- 1 reproduction
    k, n = int(C.disc.sum()), len(C)
    nd = int(R.disc_read.sum())
    D = discordant(R, "disc_read")
    multi = set(D.index[R.groupby("claim_id").size().reindex(D.index) >= 2])
    kd, nm = int(D[list(multi)].sum()), len(multi)
    say(f"== {rule} P values ({name})")
    say(f"1 reproduction: claims supported {k}/{n}; readings supported {nd}/{len(R)}; tests {len(ok)}; "
        f"discordant claims {kd}/{nm} = {kd / nm:.3f}")
    rec("1 reproduction", rule, "claims supported", k, n, k / n)
    rec("1 reproduction", rule, "readings supported (reading-level e-BH)", nd, len(R), nd / len(R))
    rec("1 reproduction", rule, "discordant claims among claims with >= 2 testable readings", kd, nm, kd / nm, *cp(kd, nm))
    # ---- 2 block structure
    S, b = structure(ok)
    S["disc"] = D.reindex(S.index).astype(bool)
    sets = {g: set(S.index[S.group == g]) for g in ("identical blocks", "some block shared by all", "no shared block")}
    sets["all"] = multi
    sets["shared (identical or some)"] = sets["identical blocks"] | sets["some block shared by all"]
    rng = np.random.default_rng(SEED)
    sim_main = {rho: simulate(ok, rho, a.nsim, rng, sets, floor=floor) for rho in (0.8, 0.5, 0.95)}
    say("2 block structure of the claims with >= 2 testable readings, main design (expected = homogeneity simulation, "
        f"{a.nsim} simulations; P = share of simulations >= observed):")
    for g, s in sets.items():
        kk, nn = int(S.disc[list(s)].sum()), len(s)
        txt = f"   {g:28s} discordant {kk:2d}/{nn:3d} = {kk / nn:.3f}"
        lo, hi = cp(kk, nn)
        rec("2 block structure, main design", rule, g, kk, nn, kk / nn, lo, hi)
        for rho, sm in sim_main.items():
            x = sm[g]
            txt += f"; rho {rho}: expected {x.mean():.3f} [{np.quantile(x, .025):.3f}, {np.quantile(x, .975):.3f}] P {np.mean(x >= kk / nn - 1e-12):.3f}"
            rec("2 block structure, main design", rule, f"{g}: expected, rho {rho}", None, nn, float(x.mean()),
                float(np.quantile(x, .025)), float(np.quantile(x, .975)), f"P(sim >= obs) {np.mean(x >= kk / nn - 1e-12):.3f}; sims {a.nsim}")
        say(txt)
    med = S.common.map(len).groupby(S.group).median()
    nb = ok[ok.claim_id.isin(multi)].groupby(["claim_id", "reading"]).chunk.nunique().groupby(level=0).median()
    say(f"   blocks per reading (median over claims): {nb.median():.1f}; shared blocks per claim, median: "
        + "; ".join(f"{g} {v:.0f}" for g, v in med.items()))
    # ---- 3 restricted design
    okr = restrict(ok, S)
    shared = sets["shared (identical or some)"]
    er = okr.groupby(["claim_id", "reading"]).e.prod()
    Rr = R[["claim_id", "reading", "e", "disc_read"]].copy()
    Rr["e_r"] = [er[(c, r)] for c, r in zip(Rr.claim_id, Rr.reading)]
    assert np.allclose(Rr.e_r[~Rr.claim_id.isin(shared)], Rr.e[~Rr.claim_id.isin(shared)])
    m = len(Rr)
    thr = m / (Q * nd) if nd else np.inf
    Rr["fixed"] = Rr.e_r >= thr
    Rr["rerun"] = ev.ebh(Rr.e_r.to_numpy(), Q)
    e0 = Rr.e_r.where(~Rr.claim_id.isin(sets["no shared block"]), 1.0)
    Rr["rerun_null"] = ev.ebh(e0.to_numpy(), Q)
    n_tests = int(okr.claim_id.isin(shared).sum())
    say(f"3 restricted design: {len(shared)} claims with a shared block; their tests {int(ok.claim_id.isin(shared).sum())} -> {n_tests}; "
        f"threshold of the main reading-level e-BH: e >= {thr:.2f}")
    base = D.reindex(sorted(shared)).astype(bool)
    obs_r = {}
    for col, lab in (("fixed", "main threshold held fixed"), ("rerun", "e-BH re-run on the restricted evidence"),
                     ("rerun_null", "e-BH re-run, readings of the claims without a shared block set to e = 1")):
        Dr = discordant(Rr, col).reindex(sorted(shared)).astype(bool)
        kk, nn = int(Dr.sum()), len(Dr)
        stay, stop, new = int((base & Dr).sum()), int((base & ~Dr).sum()), int((~base & Dr).sum())
        lo, hi = cp(kk, nn)
        obs_r[col] = kk / nn
        say(f"   {lab}: discordant {kk}/{nn} = {kk / nn:.3f} [CP {lo:.3f}, {hi:.3f}]; of the {int(base.sum())} discordant in the "
            f"main analysis {stay} stay and {stop} stop; {new} new; readings supported {int(Rr[col].sum())}/{m}")
        rec("3 restricted to shared blocks", rule, lab, kk, nn, kk / nn, lo, hi,
            f"main-analysis discordant among these {int(base.sum())}: stay {stay}, stop {stop}; new {new}; readings supported {int(Rr[col].sum())}/{m}")
    # ---- 4 simulation in the restricted design
    rng = np.random.default_rng(SEED)
    rs = {"shared": shared}
    say(f"4 homogeneity simulation in the restricted design (rate over the {len(shared)} claims; observed = e-BH re-run "
        f"{obs_r['rerun']:.3f}):")
    for rho in (0.8, 0.5, 0.95):
        x = simulate(okr, rho, a.nsim, rng, rs, floor=floor)["shared"]
        pv = float(np.mean(x >= obs_r["rerun"] - 1e-12))
        say(f"   rho {rho}: expected {x.mean():.3f} [{np.quantile(x, .025):.3f}, {np.quantile(x, .975):.3f}]; excess "
            f"{obs_r['rerun'] - x.mean():+.3f}; P(sim >= obs) {pv:.3f} ({int((x >= obs_r['rerun'] - 1e-12).sum())}/{a.nsim})")
        rec("4 restricted design, expected under homogeneity", rule, f"rho {rho}", None, len(shared), float(x.mean()),
            float(np.quantile(x, .025)), float(np.quantile(x, .975)),
            f"observed {obs_r['rerun']:.3f}; sims >= obs {int((x >= obs_r['rerun'] - 1e-12).sum())}/{a.nsim}")
    if Rk is not None and rule == "parametric":
        rng = np.random.default_rng(SEED)
        for lab, design, sset, obs in (("main design, all 137", ok, {"s": multi}, kd / nm),
                                       ("restricted design", okr, {"s": shared}, obs_r["rerun"])):
            x = simulate(design, None, a.nsim_emp, rng, sset, Rk=Rk)["s"]
            kx = int((x >= obs - 1e-12).sum())
            say(f"   empirical correlation, {lab}: expected {x.mean():.3f} [{np.quantile(x, .025):.3f}, "
                f"{np.quantile(x, .975):.3f}]; observed {obs:.3f}; sims >= obs {kx}/{a.nsim_emp}; P {(kx + 1) / (a.nsim_emp + 1):.4f}")
            rec("4 expected under homogeneity, empirical correlation", rule, lab, None, len(sset["s"]), float(x.mean()),
                float(np.quantile(x, .025)), float(np.quantile(x, .975)),
                f"observed {obs:.3f}; sims >= obs {kx}/{a.nsim_emp}; P {(kx + 1) / (a.nsim_emp + 1):.4f}")
    return dict(R=R, Rr=Rr, ok=ok, okr=okr, S=S, D=D, thr=thr, multi=multi, shared=shared, b=b, C=C)


def pairs_table(R, b):
    """Pairs of testable readings of one claim whose records differ only in the outcome: slope of CDR-SB versus slope of MMSE."""
    key = {}
    for l in open(F3 / "lit/t_claim_readings.jsonl"):
        c = json.loads(l)
        for r in c["readings"]:
            if "spec_key" in r:          # the record states the direction as worse / better, so only the column differs
                s = json.loads(json.dumps(r["record"]))
                y = s["outcome"]["column"]
                s["outcome"]["column"] = "SLOPE" if y in ("cdr_sb_slope_per_year", "mmse_slope_per_year") else y
                key[(c["claim_id"], r["k"])] = (y, json.dumps(s, sort_keys=True))
    X = R[["claim_id", "reading", "e", "disc_read"]].copy()
    X["y"] = [key[(c, r)][0] for c, r in zip(X.claim_id, X.reading)]
    X["key"] = [key[(c, r)][1] for c, r in zip(X.claim_id, X.reading)]
    P = X[X.y == "cdr_sb_slope_per_year"].merge(X[X.y == "mmse_slope_per_year"], on=["claim_id", "key"], suffixes=("_c", "_m"),
                                                validate="one_to_one")
    P["share"] = [b[(c, rc)] & b[(c, rm)] for c, rc, rm in zip(P.claim_id, P.reading_c, P.reading_m)]
    P["same_blocks"] = [b[(c, rc)] == b[(c, rm)] for c, rc, rm in zip(P.claim_id, P.reading_c, P.reading_m)]
    return P


def measure_pairs(res, rule):
    R, ok, thr = res["R"], res["ok"], res["thr"]
    P = pairs_table(R, res["b"])
    etab = ok.set_index(["claim_id", "reading", "chunk"]).e
    ntab = ok.set_index(["claim_id", "reading", "chunk"]).n
    for s in ("c", "m"):
        P[f"er_{s}"] = [float(np.prod([etab[(c, r, ch)] for ch in sh])) if sh else np.nan
                        for c, r, sh in zip(P.claim_id, P[f"reading_{s}"], P.share)]
    samen = int(sum(all(ntab[(c, rc, ch)] == ntab[(c, rm, ch)] for ch in sh) for c, rc, rm, sh in
                    zip(P.claim_id, P.reading_c, P.reading_m, P.share)))
    say(f"5 CDR-SB versus MMSE slope ({rule}): pairs {len(P)} in {P.claim_id.nunique()} claims; pairs with identical block sets "
        f"{int(P.same_blocks.sum())}; pairs with a shared block {int((P.share.map(len) > 0).sum())}; pairs whose two tests have the "
        f"same n in every shared block {samen}")

    def tab(c, m, lab):
        both, neither, co, mo = int((c & m).sum()), int((~c & ~m).sum()), int((c & ~m).sum()), int((m & ~c).sum())
        say(f"   {lab}: both supported {both}, neither {neither}, CDR-SB only {co}, MMSE only {mo} (agree {both + neither}/{len(c)})")
        for item, v in (("both supported", both), ("neither", neither), ("CDR-SB only", co), ("MMSE only", mo)):
            rec("5 CDR-SB versus MMSE slope pairs", rule, f"{lab}: {item}", v, len(c), v / len(c))
    tab(P.disc_read_c.astype(bool), P.disc_read_m.astype(bool), "all blocks of each reading (main analysis)")
    tab(P.er_c >= thr, P.er_m >= thr, "blocks shared by the two readings, main threshold")
    e2 = R.set_index(["claim_id", "reading"]).e.copy()
    for s in ("c", "m"):
        for c, r, v in zip(P.claim_id, P[f"reading_{s}"], P[f"er_{s}"]):
            e2[(c, r)] = v
    d2 = pd.Series(ev.ebh(e2.to_numpy(), Q), index=e2.index)
    tab(pd.Series([d2[(c, r)] for c, r in zip(P.claim_id, P.reading_c)]), pd.Series([d2[(c, r)] for c, r in zip(P.claim_id, P.reading_m)]),
        "blocks shared by the two readings, e-BH re-run")
    return P


def explore(res):
    R, Rr, S, D = res["R"], res["Rr"], res["S"], res["D"]
    if FCF.exists():
        explore_fidelity(res)
    else:
        say("6a skipped: the raters' reading-level file is not present")
    explore_elements(res)


def explore_fidelity(res):
    R, Rr, D = res["R"], res["Rr"], res["D"]
    FC = pd.read_csv(FCF)[["claim_id", "reading", "group"]]
    X = R[["claim_id", "reading", "disc_read"]].merge(FC, on=["claim_id", "reading"], how="left", validate="one_to_one")
    X = X.merge(Rr[["claim_id", "reading", "rerun"]], on=["claim_id", "reading"])
    assert X.group.notna().all()
    per = X.groupby("claim_id").group.agg(allA=lambda g: bool((g == "A").all()), allC=lambda g: bool((g == "C").all()),
                                          anyA=lambda g: bool((g == "A").any()), anyC=lambda g: bool((g == "C").any()))
    per = per.loc[sorted(res["multi"])]
    per["disc"] = D.reindex(per.index).astype(bool)
    say("6a discordance by the fidelity of the tested readings (consensus of two raters), claims with >= 2 testable readings:")
    for lab, mk in (("all tested readings keep the claim", per.allA), ("some keep it, some change it", per.anyA & per.anyC),
                    ("all tested readings change the claim", per.allC),
                    ("other (a reading that cannot be judged)", ~per.allA & ~(per.anyA & per.anyC) & ~per.allC)):
        kk, nn = int(per.disc[mk].sum()), int(mk.sum())
        say(f"   {lab}: {kk}/{nn}")
        rec("6a discordance by fidelity of the tested readings", "parametric", lab, kk, nn, kk / nn if nn else None, *cp(kk, nn))
    A = X[X.group == "A"]
    for col, lab in (("disc_read", "main analysis"), ("rerun", "shared blocks, e-BH re-run")):
        g = A[A.claim_id.isin(res["multi"])].groupby("claim_id")[col].agg(["any", "all", "size"])
        g = g[g["size"] >= 2]
        kk, nn = int((g["any"] & ~g["all"]).sum()), len(g)
        say(f"   among the readings that keep the claim only ({lab}): claims with >= 2 such tested readings {nn}; discordant among them {kk}")
        rec("6a discordance among meaning-preserving readings only", "parametric", lab, kk, nn, kk / nn if nn else None, *cp(kk, nn))


def explore_elements(res):
    # which element of the record varies across the testable readings of a claim (record level: the direction is stated
    # as worse / better, so a change of the outcome measure does not count as a change of direction)
    R, Rr, D = res["R"], res["Rr"], res["D"]
    def flat(d, pre=""):
        out = {}
        if isinstance(d, dict):
            for k, v in d.items():
                out.update(flat(v, f"{pre}.{k}" if pre else k))
        elif isinstance(d, list) and any(isinstance(x, (dict, list)) for x in d):
            for i, x in enumerate(d):
                out.update(flat(x, f"{pre}[{i}]"))
        else:
            out[pre] = json.dumps(d, sort_keys=True)
        return out

    def element(path):
        if path.startswith("outcome.column"):
            return "outcome measure"
        if path.startswith("outcome.level") or path.startswith("outcome.versus"):
            return "outcome level or contrast"
        if path.endswith(".direction") or path in ("stronger", "stronger_in"):
            return "direction"
        if path.startswith("exposure"):
            return "exposure measure or group"
        if path.startswith("population"):
            return "population"
        if path.startswith("modifier"):
            return "modifier"
        if path.startswith("adjust"):
            return "adjustment"
        return "claim type"

    recs = {}
    for l in open(F3 / "lit/t_claim_readings.jsonl"):
        c = json.loads(l)
        for r in c["readings"]:
            if "spec_key" in r:
                recs[(c["claim_id"], r["k"])] = flat(r["record"])
    name = {e: e for e in ("outcome measure", "outcome level or contrast", "direction", "exposure measure or group", "population",
                           "modifier", "adjustment", "claim type")}
    rows = []
    for cid in sorted(res["multi"]):
        ff = [recs[(cid, k)] for k in R.reading[R.claim_id == cid]]
        paths = set().union(*ff)
        var = sorted({element(pth) for pth in paths if len({f.get(pth) for f in ff}) > 1})
        rows.append(dict(claim_id=cid, varies=" + ".join(var), n_var=len(var), **{v: True for v in var}))
    V = pd.DataFrame(rows).set_index("claim_id")
    V["disc"] = D.reindex(V.index).astype(bool)
    V["disc_r"] = discordant(Rr, "rerun").reindex(V.index).astype(bool)
    V["shared"] = V.index.isin(res["shared"])
    say("6b discordance by the record element that varies across the testable readings of a claim (a claim can vary in several):")
    for el in sorted(set(name.values())):
        if el in V:
            mk = V[el].fillna(False).astype(bool)
            kk, nn = int(V.disc[mk].sum()), int(mk.sum())
            k2, n2 = int(V.disc_r[mk & V.shared].sum()), int((mk & V.shared).sum())
            say(f"   {el:28s} main {kk:2d}/{nn:3d}; shared blocks, e-BH re-run {k2:2d}/{n2:3d}")
            rec("6b discordance by varying element", "parametric", el, kk, nn, kk / nn if nn else None, *cp(kk, nn),
                note=f"shared blocks, e-BH re-run: {k2}/{n2}")
    one = V[V.n_var == 1]
    say("   claims whose readings vary in exactly one element: " + "; ".join(
        f"{el} {int(g.disc.sum())}/{len(g)}" for el, g in one.groupby("varies")))
    for el, g in one.groupby("varies"):
        rec("6b claims varying in exactly one element", "parametric", el, int(g.disc.sum()), len(g), g.disc.mean(), *cp(int(g.disc.sum()), len(g)),
            note=f"shared blocks, e-BH re-run: {int(g.disc_r[g.shared].sum())}/{int(g.shared.sum())}")
    top = V.varies.value_counts().head(6)
    say("   most frequent combinations: " + "; ".join(f"{k} {int(V.disc[V.varies == k].sum())}/{v}" for k, v in top.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nsim", type=int, default=500)
    ap.add_argument("--nsim-emp", type=int, default=2000)
    ap.add_argument("--replay", action="store_true", help="also replay analyze_audit's own simulation stream (exact 0.132 / 0.163 / 0.108)")
    a = ap.parse_args()
    say("CB common-block sensitivity of reading discordance (exploratory, 2026-12-14). Aggregates only.")
    Rk = {(d["claim_id"], d["chunk"]): (d["readings"], d["R"]) for d in json.load(open(A / "RC_reading_corr.json"))}
    res = one_rule("CONF_confirmed", "parametric", a, Rk)
    if a.replay:
        rng = np.random.default_rng(SEED)
        AA.cluster_boot(res["C"].disc, res["C"].pmid, rng)
        obs = float(res["D"][list(res["multi"])].mean())
        for rho in (0.8, 0.5, 0.95):
            x = AA.expected_discordance(res["ok"], res["R"], rho, a.nsim, rng)
            say(f"   replay of analyze_audit (its own stream), rho {rho}: {x.mean():.3f} [{np.quantile(x, .025):.3f}, "
                f"{np.quantile(x, .975):.3f}]; P(sim >= obs) {np.mean(x >= obs):.3f}")
    measure_pairs(res, "parametric")
    explore(res)
    say()
    resp = one_rule("CONF_pperm_confirmed", "permutation", a, None)
    measure_pairs(resp, "permutation")
    pd.DataFrame(ROWS).to_csv(A / "CB_common_blocks.csv", index=False)
    (A / "CB_common_blocks.txt").write_text("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
