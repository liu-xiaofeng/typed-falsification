#!/usr/bin/env python3
"""FR analysis (prespecified_FR), written before any FR production output. Run-level aggregates only; nothing individual is printed.

Run table, endpoint filters, oracle p values and the cluster bootstrap are those of the frozen SX analysis
(experiments/1_sequential_agent/intended_analysis/scripts/sx_analyze.py: runs(), ENDPOINTS, boot; imported read only, no bytecode written).
Arms on identical runs (settings ad = E1 + E2 + E3, soc, gen):
  FR arms    experiments/2_other_agents_and_models/trained_agent/results/fr_<model>_<arm>_<sub>/<run_id>.json   model fisher14 | coder14, arm c (claim) | s (claim + specification)
             decision rules: native (the agent's "Reject H0", alpha 0.05), judge (YES to the follow-up question),
             p10 (reported p < 0.10), p05 (reported p < 0.05)
  oracle     correct test at alpha 0.10 (as Fig 1 / SX) and at alpha 0.05 (p_oracle < 0.05; the agent's own level)
  one-shot   Qwen3.8 generic agent without specification (experiments/2_other_agents_and_models/one_shot_agent / experiments/1_sequential_agent/social_science_and_genetics; field res), typed (Qwen3.8 record + fixed code)
A run with an error / no final answer counts as NOT validated under every rule. Missing results are reported, never imputed;
readings are computed only if every primary endpoint has FR results for >= 95% of its runs in every setting.
Proportions: Clopper-Pearson 95% CI. Paired differences on identical runs: cluster bootstrap over templates, 2,000 resamples,
seed 20261202. Readings as written in prespecified_FR section 6.
usage: fr_analyze.py [--mock]   (--mock: FR results replaced by the no-spec one-shot files; code check only, writes *_MOCK files)
-> experiments/2_other_agents_and_models/trained_agent/results/FR_summary[_MOCK].txt, FR_endpoints[_MOCK].csv"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.dont_write_bytecode = True
P3 = Path("")
FR = P3 / "experiments/2_other_agents_and_models/trained_agent"
B, SEED = 2000, 20261202
MOCK = "--mock" in sys.argv
_argv = sys.argv
sys.argv = [sys.argv[0]]                      # sx_analyze reads --mock from argv at import; FR mock is handled here
_spec = importlib.util.spec_from_file_location("sx_analyze_frozen", P3 / "experiments/1_sequential_agent/intended_analysis/scripts/sx_analyze.py")
sx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sx)
sys.argv = _argv
sx.B, sx.SEED = B, SEED

MODELS = (("fisher14", "Fisher-R1-14B"), ("coder14", "backbone Qwen2.5-Coder-14B"))
RULES = ("native", "judge", "p10", "p05")
PRIMARY = ("structured-null Type-I (pooled F1-F3, false primary)", "false localisation (T false)")
SETTINGS = ("ad", "soc", "gen")


def cp(k, n):
    if n == 0:
        return np.nan, np.nan
    return (stats.beta.ppf(.025, k, n - k + 1) if k else 0.0, stats.beta.ppf(.975, k + 1, n - k) if k < n else 1.0)


def p_to_z(p):                                # Fisher-R1 evaluate.py: two-sided z of a p value, floored and capped
    p = max(float(p), 2.2e-16)
    return 0.0 if p >= 1 else min(float(stats.norm.ppf(1 - p / 2)), 10.0)


def strict_match(p, po):
    """Fisher-R1's own Strict criterion (|z(p) - z(p_ref)| < 0.5) against the correct test's p, one- or two-sided"""
    if p is None or po is None or not np.isfinite(po):
        return False
    return any(abs(p_to_z(p) - p_to_z(c)) < 0.5 for c in (po, min(1.0, 2 * min(po, 1 - po))))


def load():
    D = sx.runs()
    typed = {s: pd.read_csv(p).set_index("unit_id").reject.to_dict() for s, p in
             (("ad", sx.F2 / "results/exec_A1_q38.csv"), ("xd", sx.XD / "typed/results/exec_A1_q38.csv"))}
    D["typed"] = [typed["ad" if r.setting == "ad" else "xd"].get(r.typed_unit, np.nan) for r in D.itertuples()]
    D["oracle10"] = D.oracle.astype(bool)
    D["oracle05"] = D.p_oracle < 0.05
    os_ = []
    for _, r in D.iterrows():
        x = sx.read_res(sx.arm_paths("nospec-one", r))
        os_.append(x["v"] if x else np.nan)
    D["oneshot_q38"] = os_
    for key, _ in MODELS:
        for arm in ("c", "s"):
            cols = {f"{key}_{arm}_{k}": [] for k in RULES + ("done", "final", "err", "strict", "turns", "code", "voids", "tok")}
            for _, r in D.iterrows():
                p = FR / "results" / f"fr_{key}_{arm}_{r['sub']}" / f"{r.run_id}.json"
                if MOCK:
                    x = sx.read_res(sx.arm_paths("nospec-one", r), keep_p=True)
                    g = None if x is None else dict(res_native=x["v"], res_judge=x["v"], res_p10=x["v"], res_p05=x["v"], has_final=not x["err"],
                                                    error=x["err"], p_value=(x["ps"] or [None])[0], n_turns=x["n_llm"], n_code=x["n_tool"],
                                                    void_attempts=[], completion_tokens=0)
                else:
                    g = json.load(open(p)) if p.exists() else None
                c = lambda k, v: cols[f"{key}_{arm}_{k}"].append(v)  # noqa: E731
                c("done", g is not None)
                if g is None:
                    for k in RULES + ("final", "err", "strict", "turns", "code", "voids", "tok"):
                        c(k, np.nan)
                    continue
                ok = bool(g.get("has_final"))
                for k in RULES:
                    c(k, bool(g.get(f"res_{k}")) and ok)
                c("final", ok)
                c("err", bool(g.get("error")))
                c("strict", strict_match(g.get("p_value"), r.p_oracle) if ok else False)
                c("turns", g.get("n_turns"))
                c("code", g.get("n_code"))
                c("voids", len(g.get("void_attempts") or []))
                c("tok", g.get("completion_tokens"))
            for k, v in cols.items():
                D[k] = v
    return D


def rate(d, col):
    x = d[col].dropna().astype(bool)
    k, n = int(x.sum()), len(x)
    lo, hi = cp(k, n)
    return k, n, (k / n if n else np.nan), lo, hi


def diff(d, a, b, rng):
    dd = d[[a, b, "cluster"]].dropna()
    if not len(dd):
        return np.nan, np.nan, np.nan
    return sx.boot(dd, a, b, rng)


def classify(e2, t):
    """per setting and rule: 'fail' (G1 rule), 'cal' (G2 rule), 'mid'. e2 / t = (k, n, rate, lo, hi)"""
    if (e2[2] > 0.15 and e2[3] > 0.10) or (t[2] > 0.12 and t[3] > 0.10):
        return "fail"
    if e2[2] <= 0.12 and t[2] <= 0.12:
        return "cal"
    return "mid"


def main():
    D = load()
    rng = np.random.default_rng(SEED)
    L, rows = [], []
    L.append("FR arm" + (" [MOCK: FR results replaced by the Qwen3.8 one-shot files]" if MOCK else "") +
             " - Fisher-R1-14B and its backbone through Fisher-R1's released harness on the test-bed runs; share validated")
    L.append("")
    for key, label in MODELS:
        for arm in ("c", "s"):
            p = f"{key}_{arm}_"
            for s in SETTINGS:
                d = D[D.setting == s]
                dn = d[d[p + "done"]]
                L.append(f"{label:28s} arm {arm.upper()} {s:3s}: results {len(dn)}/{len(d)}; final answer {int(dn[p + 'final'].sum())}; "
                         f"error / no verdict {int(dn[p + 'err'].sum())}; runs with a void attempt {int((dn[p + 'voids'] > 0).sum())}; "
                         f"median turns {dn[p + 'turns'].median():.0f}, R calls {dn[p + 'code'].median():.0f}, generated tokens {dn[p + 'tok'].median():.0f}")
    L.append("")
    cls, ok_cov, oper = {}, True, {}
    for key, label in MODELS:
        for arm in ("c", "s"):
            p = f"{key}_{arm}_"
            for s in SETTINGS:
                d = D[D.setting == s]
                oper[(key, arm, s)] = float(d[p + "final"].dropna().mean()) if d[p + "done"].any() else np.nan
                L.append(f"--- {label}, arm {arm.upper()}, setting {s}  (share of runs with a parseable final answer {oper[(key, arm, s)]:.3f})")
                for name, prim, flt in sx.ENDPOINTS:
                    e = d[flt(d)]
                    if not len(e):
                        continue
                    cov = float(e[p + "done"].mean())
                    if prim and key == "fisher14" and cov < 0.95:
                        ok_cov = False
                    r = {k: rate(e, p + k) for k in RULES}
                    o10, o05 = rate(e, "oracle10"), rate(e, "oracle05")
                    ty, os_ = rate(e, "typed"), rate(e, "oneshot_q38")
                    stc = rate(e, p + "strict")
                    main_rule = "p10" if arm == "s" else "native"
                    ref = "oracle10" if main_rule == "p10" else "oracle05"
                    dd = diff(e, p + main_rule, ref, rng)
                    dj = diff(e, p + "judge", "oracle10", rng)
                    dt = diff(e, p + main_rule, "typed", rng)
                    rows.append(dict(model=key, arm=arm.upper(), setting=s, endpoint=name, primary=prim, n=len(e), coverage=cov,
                                     **{f"{k}_k": r[k][0] for k in RULES}, **{f"{k}": r[k][2] for k in RULES},
                                     **{f"{k}_lo": r[k][3] for k in RULES}, **{f"{k}_hi": r[k][4] for k in RULES},
                                     oracle10=o10[2], oracle05=o05[2], typed=ty[2], oneshot_q38=os_[2], strict_match=stc[2],
                                     main_rule=main_rule, main_minus_oracle=dd[0], main_minus_oracle_lo=dd[1], main_minus_oracle_hi=dd[2],
                                     judge_minus_oracle10=dj[0], judge_minus_oracle10_lo=dj[1], judge_minus_oracle10_hi=dj[2],
                                     main_minus_typed=dt[0], main_minus_typed_lo=dt[1], main_minus_typed_hi=dt[2]))
                    L.append(f"  {name[:46]:46s} n {len(e):3d} | native {r['native'][0]:3d} = {r['native'][2]:.3f} [{r['native'][3]:.3f}, {r['native'][4]:.3f}]"
                             f" | judge {r['judge'][2]:.3f} [{r['judge'][3]:.3f}, {r['judge'][4]:.3f}] | p<.10 {r['p10'][2]:.3f} | p<.05 {r['p05'][2]:.3f}"
                             f" | oracle .10 {o10[2]:.3f} .05 {o05[2]:.3f} | typed {ty[2]:.3f} | one-shot q38 {os_[2]:.3f}"
                             f" | {main_rule} - oracle {dd[0]:+.3f} [{dd[1]:+.3f}, {dd[2]:+.3f}] | strict-p match {stc[2]:.3f}")
                    if name in PRIMARY:
                        for k in RULES:
                            cls.setdefault((key, arm, s, k), {})[name] = r[k]
            L.append("")
    E = pd.DataFrame(rows)
    # ---- training effect: Fisher-R1 minus backbone on identical runs (claim-only arm), primary endpoints + permutation null
    L.append("--- training effect (arm C): Fisher-R1 minus backbone, paired on identical runs, cluster bootstrap")
    for s in SETTINGS:
        d = D[D.setting == s]
        for name, prim, flt in sx.ENDPOINTS[:4]:
            e = d[flt(d)]
            if not len(e):
                continue
            for k in ("native", "judge"):
                x = diff(e, f"fisher14_c_{k}", f"coder14_c_{k}", rng)
                L.append(f"  {s:3s} {name[:46]:46s} {k:6s} {x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]")
    L.append("")
    # ---- readings (prespecified_FR section 6)
    L.append("READINGS (prespecified_FR section 6)")
    if not ok_cov:
        L.append("  coverage < 95% for a primary endpoint of Fisher-R1: readings NOT computed.")
    else:
        per = {}
        for s in SETTINGS:
            if not oper[("fisher14", "c", s)] >= 0.80:
                per[s] = {"native": "inoperable", "judge": "inoperable"}
                continue
            per[s] = {k: classify(cls[("fisher14", "c", s, k)][PRIMARY[0]], cls[("fisher14", "c", s, k)][PRIMARY[1]]) for k in ("native", "judge")}
        for s in SETTINGS:
            L.append(f"  Fisher-R1 arm C, {s}: native rule -> {per[s]['native']}; judge rule -> {per[s]['judge']}")
        both = lambda s, v: per[s]["native"] == v and per[s]["judge"] == v  # noqa: E731
        n_fail, n_cal = sum(both(s, "fail") for s in SETTINGS), sum(both(s, "cal") for s in SETTINGS)
        if any(per[s]["native"] == "inoperable" for s in SETTINGS):
            L.append("  MAIN READING F0 - the trained agent cannot operate on these tasks in at least one setting (final answers < 80%); "
                     "calibration readings are reported only for the operable settings above.")
        elif n_fail >= 2:
            L.append(f"  MAIN READING F1 - training does not close the specification gap (fails in {n_fail}/3 settings under BOTH decision rules).")
        elif n_cal == 3:
            L.append("  MAIN READING F2 - the trained agent is calibrated on these test beds (all 3 settings, both decision rules).")
        else:
            L.append(f"  MAIN READING F3 - mixed or rule-dependent (fail in {n_fail}/3, calibrated in {n_cal}/3 settings under both rules); descriptive.")
        # specification arm (rule p10), SX criteria
        spec, any_exec = [], False
        for s in SETTINGS:
            e2 = E[(E.model == "fisher14") & (E.arm == "S") & (E.setting == s) & (E.endpoint == PRIMARY[0])].iloc[0]
            t = E[(E.model == "fisher14") & (E.arm == "S") & (E.setting == s) & (E.endpoint == PRIMARY[1])].iloc[0]
            spec.append(abs(e2.p10 - e2.oracle10) <= 0.05 and t.p10 <= 0.05)
            any_exec |= bool((e2.main_minus_oracle >= 0.10 and e2.main_minus_oracle_lo > 0) or t.p10 >= 0.30)
        L.append("  SPECIFICATION ARM (Fisher-R1 + specification, rule p < 0.10): " +
                 ("S-spec - given the specification the trained agent reproduces the correct test in every setting" if all(spec) else
                  "S-exec - with the correct specification the agent's own execution still fails in at least one setting" if any_exec else
                  "S-partial - descriptive"))
    tag = "_MOCK" if MOCK else ""
    E.to_csv(FR / f"results/FR_endpoints{tag}.csv", index=False)
    (FR / f"results/FR_summary{tag}.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
