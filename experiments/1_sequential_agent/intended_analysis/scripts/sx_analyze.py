#!/usr/bin/env python3
"""SX analysis (prespecified_SX), written before any SX output. Run-level aggregates only; nothing individual is printed.

Settings: soc, gen (XD) and ad (AD Fig 1 runs: E1 permutation nulls, E2 structured nulls, E3 localisation / spike-ins).
Arms on identical runs:
  SX-seq      experiments/1_sequential_agent/intended_analysis/results/sx_q38_seq_<s>/<run_id>.json        field res   (POPPER + spec block)
  SX-one      experiments/1_sequential_agent/intended_analysis/results/sx_q38_one_<s>/<run_id>.json        field res   (generic one-shot agent + spec block)
  nospec-seq  XD: experiments/1_sequential_agent/social_science_and_genetics/results/xd_q38_pp_<dom>;  AD: experiments/1_sequential_agent/imaging_test_beds/results/{adni_rc1_q38,e2_q38,e3_q38}   field res
  nospec-one  XD: experiments/1_sequential_agent/social_science_and_genetics/results/xd_q38_os_<dom>;  AD: experiments/2_other_agents_and_models/one_shot_agent/results/ga_q38_e{1,2,3}                            field res
  typed       XD: experiments/1_sequential_agent/social_science_and_genetics/typed/results/exec_A1_q38.csv; AD: typed_falsification/results/exec_A1_q38.csv          field reject
  oracle      XD: units p_oracle < 0.10; AD: E2 gate p_oracle < 0.10, E3 gate p_oracle <= 0.10 (both as the GA analysis),
              E1: the gold record's compiled test on the same null table (typed_falsification compiler_gate p_gold < 0.10)
An agent run with an error counts as not validated (its res is False); a timed-out run keeps the driver's stub decision
(as Fig 1). Missing results are reported, never imputed; readings are computed only if every primary endpoint has results
for >= 95% of its runs in every setting.
Proportions: Clopper-Pearson 95% CI. Paired differences on identical runs (arm - oracle, arm - no-spec arm of the same
kind, arm - typed): cluster bootstrap over templates (AD E1: hypothesis), 2,000 resamples, seed 20261119.
Pre-written readings (SX-seq primary, SX-one secondary):
  R-spec   in EVERY setting |structured-null Type-I - oracle| <= 0.05 AND false localisation <= 0.05
           -> "the specification is the active ingredient"
  R-exec   in ANY setting structured-null excess >= 0.10 with CI lower bound > 0, OR false localisation >= 0.30
           -> "free execution still fails"
  else     R-partial (descriptive)
SX-one secondary focus (analysis-agent decision before freeze): implicit-wording structured Type-I (F1-F3 false primary,
implicit wording) per setting, paired vs the no-spec one-shot and vs the oracle (bootstrap as above), plus compliance.
  Reading: in every setting where the no-spec one-shot implicit Type-I exceeds the oracle with 95% CI lower bound > 0,
  |SX-one implicit Type-I - oracle| <= 0.05 -> "the specification removes the one-shot implicit-wording excess";
  otherwise "persists"; no qualifying setting -> "not applicable". (The R readings of SX-one are reported but expected to be
  uninformative: the no-spec one-shot already meets the R-spec criteria.)
Secondary (descriptive): compliance = share of runs whose reported p equals the oracle p of the run (one- or two-sided,
|p - p_o| <= max(0.005, 0.05 p_o); SX-seq: any sub-test p); agent errors, timeouts, tool / LLM calls.
usage: sx_analyze.py [--mock]   (--mock: SX arms replaced by the no-spec files, code check only; writes *_MOCK files)
-> experiments/1_sequential_agent/intended_analysis/results/SX_summary[_MOCK].txt, SX_endpoints[_MOCK].csv"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.dont_write_bytecode = True
P3 = Path("")
SX, XD, G2, GA, F2 = P3 / "experiments/1_sequential_agent/intended_analysis", P3 / "experiments/1_sequential_agent/social_science_and_genetics", P3 / "experiments/1_sequential_agent/imaging_test_beds", P3 / "experiments/2_other_agents_and_models/one_shot_agent", P3 / "typed_falsification"
ALPHA, B, SEED = 0.10, 2000, 20261119
MOCK = "--mock" in sys.argv
AD_SRC = {"e1": "adni_rc1_q38", "e2": "e2_q38", "e3": "e3_q38"}


def cp(k, n):
    if n == 0:
        return np.nan, np.nan
    return (stats.beta.ppf(.025, k, n - k + 1) if k else 0.0, stats.beta.ppf(.975, k + 1, n - k) if k < n else 1.0)


def read_res(path, keep_p=False):
    if not path.exists():
        return None
    r = json.load(open(path))
    out = dict(v=bool(r.get("res")), err=bool(r.get("error")), timeout=bool(r.get("timeout")),
               n_tool=r.get("n_tool_calls"), n_llm=r.get("n_llm_calls"))
    if keep_p:
        ps = []
        if r.get("p_value") is not None:
            ps.append(r.get("p_value"))
        ps += [x for x in (r.get("p_values") or []) if x is not None]
        out["ps"] = [float(x) for x in ps if isinstance(x, (int, float)) and np.isfinite(x)]
    return out


def runs():
    """one row per run: setting, run_id, cluster, endpoint fields, p_oracle, oracle decision"""
    rows = []
    fx = {t["tpl_id"]: t.get("f") for d in ("soc", "gen") for t in json.load(open(XD / d / "scripts" / f"hypotheses_{d}.json"))}
    for u in map(json.loads, open(XD / "typed/units/units.jsonl")):
        rows.append(dict(setting=u["dom"], run_id=u["run_id"], cluster=u["tpl_id"], family=u["family"], truth=bool(u["truth"]),
                         primary=bool(u.get("primary", True)), wording=u["wording"], f=fx.get(u["tpl_id"]),
                         p_oracle=u["p_oracle"], oracle=u["p_oracle"] < ALPHA, typed_unit=u["unit_id"]))
    T2 = {t["tpl_id"]: t for t in json.load(open(G2 / "scripts/e2/hypotheses_e2.json"))}
    T3 = {t["tpl_id"]: t for t in json.load(open(G2 / "scripts/e3/hypotheses_e3.json"))}
    g2 = pd.read_csv(G2 / "results/e2_gate.csv").set_index(["tpl_id", "seed"]).p_oracle.to_dict()
    g3 = pd.read_csv(G2 / "results/e3_gate.csv").set_index(["tpl_id", "seed"]).p_oracle.to_dict()
    cg = pd.read_csv(F2 / "results/compiler_gate.csv").set_index("unit_id").p_gold.to_dict()
    for e in ("e1", "e2", "e3"):
        for j in map(json.loads, open(GA / "results" / f"ga_q38_{e}/jobs.jsonl")):
            if e == "e1":
                po = cg[f"E1_{j['run_id']}"]
                rows.append(dict(setting="ad", sub="e1", run_id=j["run_id"], cluster=j["hyp_id"], family="P", truth=False,
                                 primary=True, wording="as written", f=None, p_oracle=po, oracle=po < ALPHA,
                                 typed_unit=f"E1_{j['run_id']}"))
            elif e == "e2":
                t = T2[j["tpl_id"]]
                po = g2[(j["tpl_id"], int(j["seed"]))]
                rows.append(dict(setting="ad", sub="e2", run_id=j["run_id"], cluster=j["tpl_id"], family=t["family"],
                                 truth=bool(t["truth"]), primary=bool(t["primary"]), wording=t["wording_by_seed"][str(int(j["perm"]))],
                                 f=None, p_oracle=po, oracle=po < ALPHA, typed_unit=f"E2_{j['run_id']}"))
            else:
                t = T3[j["tpl_id"]]
                po = g3[(j["tpl_id"], int(j["seed"]))]
                rows.append(dict(setting="ad", sub="e3", run_id=j["run_id"], cluster=j["tpl_id"], family=t["family"],
                                 truth=bool(t["truth"]), primary=True, wording="explicit", f=float(t["f"]), p_oracle=po,
                                 oracle=po <= ALPHA, typed_unit=f"E3_{j['run_id']}"))
    D = pd.DataFrame(rows)
    D["sub"] = D["sub"].fillna(D.setting)
    D["f"] = pd.to_numeric(D.f, errors="coerce")
    return D


def arm_paths(arm, r):
    s, sub, rid = r.setting, r["sub"], r.run_id
    xd = s in ("soc", "gen")
    if arm in ("SX-seq", "SX-one") and not MOCK:
        tag = "seq" if arm == "SX-seq" else "one"
        return SX / "results" / f"sx_q38_{tag}_{sub}" / f"{rid}.json"
    if arm in ("nospec-seq", "SX-seq"):
        return XD / "results" / f"xd_q38_pp_{s}" / f"{rid}.json" if xd else G2 / "results" / AD_SRC[sub] / f"{rid}.json"
    return XD / "results" / f"xd_q38_os_{s}" / f"{rid}.json" if xd else GA / "results" / f"ga_q38_{sub}" / f"{rid}.json"


ENDPOINTS = [  # (name, primary?, filter on the run table)
    ("structured-null Type-I (pooled F1-F3, false primary)", True, lambda d: d.family.isin(["F1", "F2", "F3"]) & ~d.truth & d.primary),
    ("false localisation (T false)", True, lambda d: d.family.eq("T") & ~d.truth),
    ("S power f >= 0.50", True, lambda d: d.family.eq("S") & (d.f >= 0.5)),
    ("permutation-null Type-I (P / E1)", True, lambda d: d.family.eq("P")),
    ("Type-I F1", False, lambda d: d.family.eq("F1") & ~d.truth & d.primary),
    ("Type-I F2", False, lambda d: d.family.eq("F2") & ~d.truth & d.primary),
    ("Type-I F3", False, lambda d: d.family.eq("F3") & ~d.truth & d.primary),
    ("structured power (true F1-F3)", False, lambda d: d.family.isin(["F1", "F2", "F3"]) & d.truth),
    ("true localisation (T true)", False, lambda d: d.family.eq("T") & d.truth),
    ("remote Type-I (R)", False, lambda d: d.family.eq("R")),
    ("Type-I explicit wording (F1-F3)", False, lambda d: d.family.isin(["F1", "F2", "F3"]) & ~d.truth & d.primary & d.wording.eq("explicit")),
    ("Type-I implicit wording (F1-F3)", False, lambda d: d.family.isin(["F1", "F2", "F3"]) & ~d.truth & d.primary & d.wording.eq("implicit")),
]
ARMS = ("SX-seq", "SX-one", "nospec-seq", "nospec-one", "typed", "oracle")
PAIRS = {"SX-seq": ("oracle", "nospec-seq", "typed"), "SX-one": ("oracle", "nospec-one", "typed"),
         "nospec-one": ("oracle",), "nospec-seq": ("oracle",)}
IMPLICIT = "Type-I implicit wording (F1-F3)"


def boot(d, a, b, rng):
    g = d.assign(dd=d[a].astype(float) - d[b].astype(float)).groupby("cluster").dd.agg(["sum", "count"])
    ii = rng.integers(0, len(g), (B, len(g)))
    bs = g["sum"].to_numpy()[ii].sum(1) / g["count"].to_numpy()[ii].sum(1)
    return float(d[a].astype(float).mean() - d[b].astype(float).mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def compliant(ps, po):
    if not ps or po is None or not np.isfinite(po):
        return False
    cands = (po, min(1.0, 2 * min(po, 1 - po)))
    return any(abs(p - c) <= max(0.005, 0.05 * c) for p in ps for c in cands)


def main():
    D = runs()
    for arm in ("SX-seq", "SX-one", "nospec-seq", "nospec-one"):
        res = [read_res(arm_paths(arm, r), keep_p=arm.startswith("SX")) for _, r in D.iterrows()]
        D[arm] = [x["v"] if x else np.nan for x in res]
        D[arm + ":err"] = [x["err"] if x else np.nan for x in res]
        D[arm + ":timeout"] = [x["timeout"] if x else np.nan for x in res]
        if arm.startswith("SX"):
            D[arm + ":comply"] = [compliant(x.get("ps"), po) if x else np.nan for x, po in zip(res, D.p_oracle)]
            D[arm + ":n_tool"] = [x["n_tool"] if x else np.nan for x in res]
            D[arm + ":n_llm"] = [x["n_llm"] if x else np.nan for x in res]
    tx = pd.read_csv(XD / "typed/results/exec_A1_q38.csv").set_index("unit_id").reject.to_dict()
    ta = pd.read_csv(F2 / "results/exec_A1_q38.csv").set_index("unit_id").reject.to_dict()
    D["typed"] = [tx.get(u, np.nan) if s in ("soc", "gen") else ta.get(u, np.nan) for s, u in zip(D.setting, D.typed_unit)]
    rng = np.random.default_rng(SEED)
    out, L = [], [f"SX: specification vs execution (prespecified_SX){'  [MOCK: SX arms = no-spec files; code check only]' if MOCK else ''}", ""]
    complete = True
    for s in ("ad", "soc", "gen"):
        d0 = D[D.setting == s]
        L.append(f"== {s}: runs {len(d0)}; results present: " + ", ".join(f"{a} {int(d0[a].notna().sum())}" for a in ARMS[:5]))
        for a in ("SX-seq", "SX-one"):
            x = d0[d0[a].notna()]
            L.append(f"   {a}: agent errors {int(x[a + ':err'].sum())}, timeouts {int(x[a + ':timeout'].sum())}, median tool calls "
                     f"{x[a + ':n_tool'].median()}, median LLM calls {x[a + ':n_llm'].median()}, compliance (reported p = oracle p) "
                     f"{x[a + ':comply'].mean():.3f}" if len(x) else f"   {a}: no results")
        for name, prim, flt in ENDPOINTS:
            d = d0[flt(d0)]
            if not len(d):
                continue
            parts = [f"oracle {int(d.oracle.sum())}/{len(d)} = {d.oracle.mean():.3f}"]
            for a in ARMS[:5]:
                m = d[d[a].notna()].copy()
                if prim and a.startswith("SX") and len(m) < 0.95 * len(d):
                    complete = False
                if not len(m):
                    continue
                k, n = int(m[a].sum()), len(m)
                lo, hi = cp(k, n)
                row = dict(setting=s, endpoint=name, primary=prim, arm=a, k=k, n=n, n_runs=len(d), p=k / n, lo=lo, hi=hi,
                           oracle=float(m.oracle.mean()))
                txt = f"{a} {k}/{n} = {k / n:.3f} [{lo:.3f}, {hi:.3f}]"
                for b in PAIRS.get(a, ()):
                    mm = m[m[b].notna()]
                    if len(mm):
                        dd, dlo, dhi = boot(mm, a, b, rng)
                        row.update({f"diff_{b}": dd, f"diff_{b}_lo": dlo, f"diff_{b}_hi": dhi})
                        txt += f" (-{b} {dd:+.3f} [{dlo:+.3f}, {dhi:+.3f}])"
                out.append(row)
                parts.append(txt)
            L.append(f"  {'*' if prim else ' '} {name:52s} " + " | ".join(parts))
        L.append("")
    E = pd.DataFrame(out)
    L.append("READINGS (pre-written; * = primary endpoints)")
    if not complete:
        L.append("  INCOMPLETE: a primary endpoint has SX results for < 95% of its runs in some setting -> not read")
    else:
        for a, role in (("SX-seq", "primary"), ("SX-one", "secondary")):
            ok_all, fail_any, det = True, False, []
            for s in ("ad", "soc", "gen"):
                g = E[(E.setting == s) & (E.arm == a)].set_index("endpoint")
                ti = g.loc["structured-null Type-I (pooled F1-F3, false primary)"]
                tf = g.loc["false localisation (T false)"]
                ok = abs(ti.p - ti.oracle) <= 0.05 and tf.p <= 0.05
                fail = (ti.diff_oracle >= 0.10 and ti.diff_oracle_lo > 0) or tf.p >= 0.30
                ok_all &= ok
                fail_any |= fail
                det.append(f"{s}: Type-I {ti.p:.3f} vs oracle {ti.oracle:.3f}, T false {tf.p:.3f}")
            rd = ("R-spec: the specification is the active ingredient" if ok_all else
                  "R-exec: free execution still fails" if fail_any else "R-partial: descriptive")
            L.append(f"  {a} ({role}): {rd}   [{'; '.join(det)}]")
    # SX-one secondary focus: implicit-wording excess of the one-shot agent
    qual, ok_q, det, comp_i = [], True, [], True
    for s in ("ad", "soc", "gen"):
        g = E[(E.setting == s) & (E.endpoint == IMPLICIT)].set_index("arm")
        if "SX-one" not in g.index or "nospec-one" not in g.index or g.loc["SX-one"].n < 0.95 * g.loc["SX-one"].n_runs:
            comp_i = False
            continue
        ns, sx = g.loc["nospec-one"], g.loc["SX-one"]
        det.append(f"{s}: no-spec {ns.p:.3f} (-oracle {ns.diff_oracle:+.3f} [{ns.diff_oracle_lo:+.3f}, {ns.diff_oracle_hi:+.3f}]), "
                   f"SX-one {sx.p:.3f} (-oracle {sx.diff_oracle:+.3f}; -no-spec {sx['diff_nospec-one']:+.3f} "
                   f"[{sx['diff_nospec-one_lo']:+.3f}, {sx['diff_nospec-one_hi']:+.3f}])")
        if ns.diff_oracle_lo > 0:
            qual.append(s)
            ok_q &= abs(sx.p - sx.oracle) <= 0.05
    if not comp_i:
        L.append("  SX-one implicit-wording focus: INCOMPLETE (SX-one implicit results < 95% in some setting) -> not read")
    else:
        rd = ("not applicable (no setting with a no-spec implicit excess)" if not qual else
              "the specification removes the one-shot implicit-wording excess" if ok_q else "the implicit-wording excess persists")
        L.append(f"  SX-one implicit-wording focus (secondary): {rd}; qualifying settings {qual or 'none'}   [{'; '.join(det)}]")
    tag = "_MOCK" if MOCK else ""
    E.to_csv(SX / "results" / f"SX_endpoints{tag}.csv", index=False)
    (SX / "results" / f"SX_summary{tag}.txt").write_text("\n".join(L) + "\n")
    if MOCK:
        print(f"MOCK written: {len(E)} endpoint rows; settings {sorted(E.setting.unique())}; summary lines {len(L)}")
    else:
        print("\n".join(L))


if __name__ == "__main__":
    main()
