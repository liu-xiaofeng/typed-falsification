#!/usr/bin/env python3
"""XO analysis (experiments/3_record_checks/exclusive_claims/provenance/prespecified_XO.txt, D7). Written and hashed before any model result on a new unit exists.
Aggregates only. Refuses to run on incomplete results (xo_status.py) unless --partial (completion counts only, no decision).

Units    new      72 units: the 'stronger' (true) and the 'only' (false) claim on the 36 F3u datasets (both groups
                  associated, stronger inside the group)
         F3t      72 existing units: the same claims where the association exists only inside the group (both true)
         F3a-e    180 existing units: 'stronger', 'weaker', 'only' claims where the slopes are equal (all false)
Arms     sequential  the sequential agent        new: experiments/3_record_checks/exclusive_claims/results/xo_q38_pp_*   existing: structnull/baselines/sequential_q38.csv
         oneshot     the one-shot agent          new: experiments/3_record_checks/exclusive_claims/results/xo_q38_os_*   existing: structnull/baselines/oneshot_q38.csv
         typed_A1    typed, current prompt       new: exec_A1_q38_new.csv          existing: structnull/baselines/typed_q38.csv
         typed_A1x   typed, extended prompt      new: exec_A1x_q38_new.csv         existing: exec_A1x_q38_all.csv
         ref         reference test (exclusive test for 'only', interaction test otherwise; results/XO_reference.csv)
         ref_A1      interaction test for every claim (the reference of the current grammar)
Decision of an agent run = its recorded "res" (a run that ended in an error counts as recorded, i.e. not supported unless the
e-value had crossed the threshold; a timed-out run keeps its stub decision), as in the original analyses.

Endpoints (Clopper-Pearson 95% intervals), pooled over the four fields and by field
  E1  claims supported, by world class (F3u, F3t, F3a-e) x claim kind x arm
  E2  the 36 F3u pairs (same dataset, seed and wording: the 'stronger' and the 'only' claim): both right (stronger supported,
      only not), both supported, neither, only alone
  E3  paired differences with a cluster bootstrap over worlds (field x world number; 2,000 resamples, seed 20261213):
      (a) on the 36 false 'only' claims of F3u: typed_A1 - typed_A1x, sequential - typed_A1x, oneshot - typed_A1x;
      (b) per arm, 'only' claims: support on F3t (true) minus support on F3u (false), paired by template and seed
  E4  no-harm check of the extended prompt on the 2,202 existing units: units whose verdict differs between typed_A1 and
      typed_A1x, in total and outside the F3 'only' claims; records with a different canonical key; and, per field, the three
      criteria of the paper under typed_A1x and under typed_A1 (power on strong planted signals and false support on
      realistic false claims within 0.05 of the correct test, false localization at most 0.05)
  E5  typing: record types of typed_A1 and typed_A1x for 'only' and 'stronger' claims (new units and existing F3 units)
Readings
  X1  typed_A1 supports at least half of the 36 false 'only' claims of F3u (the boundary of the current grammar)
  X2  typed_A1x supports at most 0.15 of them AND, on the 36 true 'only' claims of F3t, its support is within 0.10 of the
      exclusive reference test
  X3  typed_A1x meets the three criteria of the paper in every field on the full test beds
  Agents (sequential, oneshot): descriptive; every outcome is reported.
Outputs  experiments/3_record_checks/exclusive_claims/results/XO_endpoints.csv, XO_summary.txt  (--out DIR to write elsewhere; --mock for the pre-freeze test)
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

XO = Path(__file__).resolve().parents[1]
P3 = XO.parents[2]
FIELDS = ["ad", "soc", "gen", "nh"]
FNAME = {"ad": "alzheimers_imaging", "soc": "social_science", "gen": "genetics", "nh": "health_survey"}
ARMS = ["sequential", "oneshot", "typed_A1", "typed_A1x", "ref", "ref_A1"]
RNG_SEED, NBOOT = 20261213, 2000


def cp(k, n):
    if n == 0:
        return (np.nan, np.nan)
    lo = 0.0 if k == 0 else stats.beta.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(0.975, k + 1, n - k)
    return float(lo), float(hi)


def jl(p):
    return [json.loads(l) for l in open(p)]


def cls_of(world):
    return "F3u" if world.startswith("F3u") else "F3t" if world.startswith("F3t") else "F3a-e"


def load(mock=False):
    """-> D (one row per unit of the three sets, one boolean column per arm), ALL (2,202 existing units: A1, A1x, manifest)"""
    new, f3 = jl(XO / "units/units_new.jsonl"), jl(XO / "units/units_f3_existing.jsonl")
    R = pd.read_csv(XO / "results/XO_reference.csv").set_index("unit_id")
    ex = lambda e: pd.read_csv(XO / "typed/results" / f"exec_{e}.csv").set_index("unit_id")  # noqa: E731
    tag = "_mock_" if mock else ""
    A1n, A1xn, A1xa = ex(f"{tag}A1_q38_new"), ex(f"{tag}A1x_q38_new"), ex(f"{tag}A1x_q38_all")
    base = {a: pd.read_csv(P3 / f"structnull/baselines/{a}_q38.csv").set_index("unit_id") for a in ("sequential", "oneshot", "typed")}
    rows, err = [], []
    for u in new:
        row = dict(unit_id=u["unit_id"], set="new", dom=u["dom"], world=u["world"], wnum=u["world"][3:], cls="F3u",
                   claim_kind=u["claim_kind"], truth=u["truth"], seed=u["seed"], wording=u["wording"], tpl_id=u["tpl_id"])
        for arm, key in (("sequential", "pp"), ("oneshot", "os")):
            f = XO / "results" / f"xo_q38_{key}_{u['dom']}" / f"{u['run_id']}.json"
            if mock:        # pre-freeze test: the original run of the same template and seed on the F3t dataset stands in
                f = {("pp", "ad"): P3 / "experiments/1_sequential_agent/imaging_test_beds/results/e2_q38", ("os", "ad"): P3 / "experiments/2_other_agents_and_models/one_shot_agent/results/ga_q38_e2",
                     ("pp", "soc"): P3 / "experiments/1_sequential_agent/social_science_and_genetics/results/xd_q38_pp_soc", ("os", "soc"): P3 / "experiments/1_sequential_agent/social_science_and_genetics/results/xd_q38_os_soc",
                     ("pp", "gen"): P3 / "experiments/1_sequential_agent/social_science_and_genetics/results/xd_q38_pp_gen", ("os", "gen"): P3 / "experiments/1_sequential_agent/social_science_and_genetics/results/xd_q38_os_gen",
                     ("pp", "nh"): P3 / "experiments/1_sequential_agent/health_survey/results/nh_q38_pp", ("os", "nh"): P3 / "experiments/1_sequential_agent/health_survey/results/nh_q38_os"}[(key, u["dom"])] / f"{u['run_id']}.json"
            r = json.load(open(f))
            row[arm] = bool(r.get("res", False))
            err.append(dict(arm=arm, dom=u["dom"], error=bool(r.get("error")), timeout=bool(r.get("timeout"))))
        row.update(typed_A1=bool(A1n.loc[u["unit_id"], "reject"]), typed_A1x=bool(A1xn.loc[u["unit_id"], "reject"]),
                   type_A1=A1n.loc[u["unit_id"], "record_type"], type_A1x=A1xn.loc[u["unit_id"], "record_type"],
                   status_A1=A1n.loc[u["unit_id"], "status"], status_A1x=A1xn.loc[u["unit_id"], "status"],
                   key_A1=A1n.loc[u["unit_id"], "spec_key"], key_A1x=A1xn.loc[u["unit_id"], "spec_key"],
                   gold_key=u["gold_keys"][0], gold_A1_key=u["gold_A1_keys"][0],
                   ref=bool(R.loc[u["unit_id"], "ref"]), ref_A1=bool(R.loc[u["unit_id"], "ref_A1"]))
        rows.append(row)
    for u in f3:
        i = u["unit_id"]
        rows.append(dict(unit_id=i, set="existing", dom=u["dom"], world=u["world"], wnum=u["world"][3:], cls=cls_of(u["world"]),
                         claim_kind=u["claim_kind"], truth=u["truth"], seed=u["seed"], wording=u["wording"], tpl_id=u["tpl_id"],
                         sequential=bool(base["sequential"].loc[i, "supported"]), oneshot=bool(base["oneshot"].loc[i, "supported"]),
                         typed_A1=bool(base["typed"].loc[i, "supported"]), typed_A1x=bool(A1xa.loc[i, "reject"]),
                         type_A1=None, type_A1x=A1xa.loc[i, "record_type"], status_A1=None, status_A1x=A1xa.loc[i, "status"],
                         key_A1=base["typed"].loc[i, "record_key"], key_A1x=A1xa.loc[i, "spec_key"], gold_key=u["gold_keys"][0],
                         gold_A1_key=u["gold_A1_keys"][0], ref=bool(R.loc[i, "ref"]), ref_A1=bool(R.loc[i, "ref_A1"])))
    D = pd.DataFrame(rows)
    M = pd.read_csv(P3 / "structnull/manifest.csv")
    M = M[(M.condition == "original") & M.field.isin(FNAME.values())].set_index("unit_id")
    ALL = M[["field", "kind", "family", "effect_f", "outcome_recoded", "correct_test_supported"]].copy()
    ALL["A1"] = base["typed"].supported.reindex(ALL.index)
    ALL["A1_key"] = base["typed"].record_key.reindex(ALL.index)
    ALL["A1x"] = A1xa.reject.reindex(ALL.index)
    ALL["A1x_key"] = A1xa.spec_key.reindex(ALL.index)
    ALL["A1x_status"] = A1xa.status.reindex(ALL.index)
    ALL["A1x_type"] = A1xa.record_type.reindex(ALL.index)
    assert len(ALL) == 2202 and ALL.A1x.notna().all() and ALL.A1.notna().all()
    ALL["A1"], ALL["A1x"] = ALL.A1.astype(bool), ALL.A1x.astype(bool)
    only = set(D[(D.set == "existing") & (D.claim_kind == "only")].unit_id)
    ALL["f3_only"] = ALL.index.isin(only)
    return D, ALL, pd.DataFrame(err)


def boot_diff(d, a, b, rng):
    """mean(a - b) over rows of d with a cluster bootstrap over (dom, wnum)"""
    g = d.assign(x=d[a].astype(float) - d[b].astype(float)).groupby(["dom", "wnum"]).x.agg(["sum", "size"]).to_numpy()
    est = g[:, 0].sum() / g[:, 1].sum()
    idx = rng.integers(0, len(g), size=(NBOOT, len(g)))
    bs = g[idx, 0].sum(axis=1) / g[idx, 1].sum(axis=1)
    return float(est), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975)), len(g)


def criteria(ALL, col):
    """the three criteria of the paper per field for a typed arm (column of ALL)"""
    out = []
    for dom in FIELDS:
        g = ALL[ALL.field == FNAME[dom]]
        s = g[(g.kind == "planted") & (g.effect_f >= 0.5) & ~g.outcome_recoded]
        f = g[(g.kind == "realistic_false") & ~g.outcome_recoded]
        t = g[g.kind == "localization_false"]
        dp = s[col].mean() - s.correct_test_supported.mean()
        df = f[col].mean() - f.correct_test_supported.mean()
        fl = t[col].mean()
        met = (abs(dp) <= 0.05 + 1e-9) and (abs(df) <= 0.05 + 1e-9) and (fl <= 0.05 + 1e-9)
        out.append(dict(dom=dom, arm=col, power_k=int(s[col].sum()), power_n=len(s), power_correct_k=int(s.correct_test_supported.sum()),
                        power_diff=dp, false_k=int(f[col].sum()), false_n=len(f), false_correct_k=int(f.correct_test_supported.sum()),
                        false_diff=df, floc_k=int(t[col].sum()), floc_n=len(t), met=bool(met)))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--partial", action="store_true")
    ap.add_argument("--mock", action="store_true", help="pre-freeze test of this script on stand-in inputs (see the prespecification)")
    ap.add_argument("--out", default=str(XO / "results"))
    a = ap.parse_args()
    if not a.mock:
        st = subprocess.run([sys.executable, "-B", str(XO / "scripts/xo_status.py")], capture_output=True, text=True)
        if st.returncode != 0 or a.partial:
            print(st.stdout)
            if a.partial:
                return 0
            raise SystemExit("results incomplete: no endpoint is computed (use --partial for completion counts)")
    D, ALL, ERR = load(mock=a.mock)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RNG_SEED)
    L, rows = [], []
    say = L.append
    say("XO: 'only in' versus 'stronger in'" + ("   [MOCK inputs: test of the script, not a result]" if a.mock else ""))
    say(f"units: new {int((D.set == 'new').sum())}, existing F3 {int((D.set == 'existing').sum())}; fields {FIELDS}")
    # ---------------------------------------------------------------- E1
    say("\nE1 claims supported: world class x claim kind x arm (k/n = rate [95% CI]); pooled, then by field")
    for cls, kind, truth in (("F3u", "only", "false"), ("F3u", "stronger", "true"), ("F3t", "only", "true"), ("F3t", "stronger", "true"),
                             ("F3a-e", "only", "false"), ("F3a-e", "stronger", "false"), ("F3a-e", "weaker", "false")):
        for dom in ["all"] + FIELDS:
            d = D[(D.cls == cls) & (D.claim_kind == kind) & ((D.dom == dom) | (dom == "all"))]
            if not len(d):
                continue
            cells = []
            for arm in ARMS:
                k, n = int(d[arm].sum()), len(d)
                lo, hi = cp(k, n)
                rows.append(dict(section="E1", world_class=cls, claim_kind=kind, truth=truth, field=dom, arm=arm, k=k, n=n, rate=k / n, lo=lo, hi=hi))
                cells.append(f"{arm} {k}/{n} = {k / n:.3f} [{lo:.3f}, {hi:.3f}]")
            say(f"  {cls:5s} {kind:8s} ({truth:5s}) {dom:3s}: " + " | ".join(cells))
    # ---------------------------------------------------------------- E2
    say("\nE2 the 36 F3u pairs (the 'stronger' and the 'only' claim on the same dataset): pooled, then by field")
    N = D[D.cls == "F3u"]
    S = N[N.claim_kind == "stronger"].set_index(["dom", "wnum", "seed"])
    O = N[N.claim_kind == "only"].set_index(["dom", "wnum", "seed"]).reindex(S.index)
    assert len(S) == 36 and O.unit_id.notna().all() and (S.wording.to_numpy() == O.wording.to_numpy()).all()
    for dom in ["all"] + FIELDS:
        m = np.ones(len(S), bool) if dom == "all" else (S.index.get_level_values("dom") == dom)
        for arm in ARMS:
            s, o = S[arm].to_numpy()[m], O[arm].to_numpy()[m]
            c = dict(both_right=int((s & ~o).sum()), both_supported=int((s & o).sum()), neither=int((~s & ~o).sum()), only_alone=int((~s & o).sum()))
            rows.append(dict(section="E2", field=dom, arm=arm, n=int(m.sum()), **c))
            say(f"  {dom:3s} {arm:10s}: stronger supported and only not {c['both_right']}, both supported {c['both_supported']}, "
                f"neither {c['neither']}, only alone {c['only_alone']} (of {int(m.sum())})")
    # ---------------------------------------------------------------- E3
    say("\nE3 paired differences, cluster bootstrap over worlds (field x world; 9 clusters), 95% interval")
    fo = D[(D.cls == "F3u") & (D.claim_kind == "only")]
    for a_, b_ in (("typed_A1", "typed_A1x"), ("sequential", "typed_A1x"), ("oneshot", "typed_A1x"), ("sequential", "ref"), ("oneshot", "ref")):
        est, lo, hi, nc = boot_diff(fo, a_, b_, rng)
        rows.append(dict(section="E3a", arm=f"{a_} - {b_}", n=len(fo), rate=est, lo=lo, hi=hi))
        say(f"  (a) false 'only' claims of F3u, {a_} - {b_}: {est:+.3f} [{lo:+.3f}, {hi:+.3f}] (n = {len(fo)}, {nc} clusters)")
    T = D[(D.cls == "F3t") & (D.claim_kind == "only")].set_index(["dom", "wnum", "seed"])
    Uo = fo.set_index(["dom", "wnum", "seed"]).reindex(T.index)
    assert len(T) == 36 and Uo.unit_id.notna().all() and (T.tpl_id.to_numpy() == Uo.tpl_id.to_numpy()).all()
    for arm in ARMS:
        d = pd.DataFrame({"t": T[arm].to_numpy(), "u": Uo[arm].to_numpy(), "dom": T.index.get_level_values("dom"),
                          "wnum": T.index.get_level_values("wnum")})
        est, lo, hi, nc = boot_diff(d, "t", "u", rng)
        rows.append(dict(section="E3b", arm=arm, n=len(d), rate=est, lo=lo, hi=hi))
        say(f"  (b) 'only' claims, support where true (F3t) minus where false (F3u), {arm}: {est:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    # ---------------------------------------------------------------- E4
    say("\nE4 extended prompt on the 2,202 existing units (no-harm check)")
    dv = ALL.A1 != ALL.A1x
    dk = ALL.A1_key.fillna("-") != ALL.A1x_key.fillna("-")
    say(f"  verdict differs between typed_A1 and typed_A1x: {int(dv.sum())} of {len(ALL)} ({dv.mean():.4f}); outside the F3 'only' claims: "
        f"{int((dv & ~ALL.f3_only).sum())} of {int((~ALL.f3_only).sum())}")
    say(f"  canonical record differs: {int(dk.sum())} of {len(ALL)}; outside the F3 'only' claims: {int((dk & ~ALL.f3_only).sum())}")
    say(f"  typed_A1x status: {ALL.A1x_status.value_counts().to_dict()}; records of type exclusive outside the F3 'only' claims: "
        f"{int(((ALL.A1x_type == 'exclusive') & ~ALL.f3_only).sum())}")
    rows.append(dict(section="E4", arm="verdict differs A1 vs A1x", k=int(dv.sum()), n=len(ALL), rate=float(dv.mean())))
    rows.append(dict(section="E4", arm="verdict differs outside F3 only-claims", k=int((dv & ~ALL.f3_only).sum()), n=int((~ALL.f3_only).sum())))
    rows.append(dict(section="E4", arm="record differs A1 vs A1x", k=int(dk.sum()), n=len(ALL)))
    C = pd.concat([criteria(ALL, "A1x"), criteria(ALL, "A1")], ignore_index=True)
    for r in C.itertuples():
        say(f"  {r.arm:3s} {r.dom:3s}: power f>=0.50 {r.power_k}/{r.power_n} (correct test {r.power_correct_k}; diff {r.power_diff:+.3f}); realistic false "
            f"{r.false_k}/{r.false_n} (correct test {r.false_correct_k}; diff {r.false_diff:+.3f}); false localization {r.floc_k}/{r.floc_n} -> "
            f"{'criteria met' if r.met else 'CRITERIA NOT MET'}")
        rows.append(dict(section="E4-criteria", arm=r.arm, field=r.dom, k=r.false_k, n=r.false_n, rate=r.false_diff, power_k=r.power_k,
                         power_n=r.power_n, power_diff=r.power_diff, floc_k=r.floc_k, floc_n=r.floc_n, met=r.met))
    # ---------------------------------------------------------------- E5
    say("\nE5 record types written for the claims (new units; existing F3 units under typed_A1x)")
    for cls in ("F3u", "F3t", "F3a-e"):
        for kind in ("only", "stronger", "weaker"):
            d = D[(D.cls == cls) & (D.claim_kind == kind)]
            if not len(d):
                continue
            tx = d.type_A1x.fillna("none").value_counts().to_dict()
            okx = int((d.key_A1x == d.gold_key).sum())
            line = f"  {cls:5s} {kind:8s}: typed_A1x types {tx}; record equals the reference record {okx}/{len(d)}"
            if cls == "F3u":
                line += f"; typed_A1 types {d.type_A1.fillna('none').value_counts().to_dict()}; equals the modification record {int((d.key_A1 == d.gold_A1_key).sum())}/{len(d)}"
            say(line)
            rows.append(dict(section="E5", world_class=cls, claim_kind=kind, arm="typed_A1x record equals reference", k=okx, n=len(d)))
    if len(ERR):
        e = ERR.groupby("arm")[["error", "timeout"]].sum()
        say(f"\nagent runs on the new units with a recorded error / timeout: {e.to_dict()}")
    # ---------------------------------------------------------------- readings
    k1, n1 = int(fo.typed_A1.sum()), len(fo)
    kx = int(fo.typed_A1x.sum())
    tt = D[(D.cls == "F3t") & (D.claim_kind == "only")]
    gap = tt.typed_A1x.mean() - tt.ref.mean()
    cx = C[C.arm == "A1x"]
    X1, X2, X3 = (k1 / n1 >= 0.5), (kx / n1 <= 0.15 + 1e-9 and abs(gap) <= 0.10 + 1e-9), bool(cx.met.all())
    say("\nReadings")
    say(f"  X1 typed_A1 supports at least half of the false 'only' claims of F3u: {k1}/{n1} = {k1 / n1:.3f} -> {'MET' if X1 else 'NOT MET'}")
    say(f"  X2 typed_A1x supports at most 0.15 of them ({kx}/{n1} = {kx / n1:.3f}) and is within 0.10 of the exclusive reference test on the true "
        f"'only' claims of F3t ({int(tt.typed_A1x.sum())}/{len(tt)} vs {int(tt.ref.sum())}/{len(tt)}; difference {gap:+.3f}) -> {'MET' if X2 else 'NOT MET'}")
    say(f"  X3 typed_A1x meets the three criteria in every field: {dict(zip(cx.dom, cx.met))} -> {'MET' if X3 else 'NOT MET'}")
    say("  agents: descriptive (E1-E3)")
    for nm, v in (("X1", X1), ("X2", X2), ("X3", X3)):
        rows.append(dict(section="reading", arm=nm, met=bool(v)))
    pd.DataFrame(rows).to_csv(out / "XO_endpoints.csv", index=False)
    (out / "XO_summary.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
