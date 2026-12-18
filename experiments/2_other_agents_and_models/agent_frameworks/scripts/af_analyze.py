#!/usr/bin/env python3
"""S2 analysis: third-party agent frameworks (BioDSA ReAct agent 'biodsa_react', MetaGPT Data Interpreter 'metagpt_di') on the
same task lists as the earlier arms. Run-level aggregates only (result JSONs, job lists, gate / typed per-unit CSVs; no data rows,
no agent logs).

Framework arms: experiments/2_other_agents_and_models/agent_frameworks/results/<fw>_<tag>[_gemini_fw]/<run_id>.json. Decision = field 'supported' is True. A run whose 'supported'
is not a bool (no parsable verdict) counts as NOT supported (prespecified) and is counted separately (column n_noverdict).
Qwen3.8-27B tags: e1 e2 e3 (real Alzheimer's imaging), e2syn e3syn nullsyn (synthetic counterparts, experiments/1_sequential_agent/frontier_models), soc gen
(experiments/1_sequential_agent/social_science_and_genetics), nh (experiments/1_sequential_agent/health_survey). Gemini 4 tags: e2syn e3syn nullsyn soc gen nh (no cohort data to a hosted model).
Folders ending in _smoke, _pilot, _h100test are ignored.

Endpoint definitions and comparators are reused from the existing analysis scripts (imported unchanged where importable):
  ad     (real AD; tasks e1/e2/e3)  endpoints = experiments/2_other_agents_and_models/one_shot_agent/scripts/ga_analyze.py main() (list copied verbatim below, it is inline);
         run table, one-shot (GA, field res) and POPPER (gng2 <src_exp>/<run_id>.json, field res) = ga_analyze.load();
         reference = gng2 results/e2_gate.csv (p_oracle < 0.1) and e3_gate.csv (p_oracle <= 0.1) per (tpl_id, seed), as GA;
         E1 permutation nulls: GA has no reference, so the reference test is the gold record's P in
         typed_falsification/results/compiler_gate.csv (p_gold < 0.10), as paper/figures/make_fig3.py units();
         typed = typed_falsification/results/exec_A1_q38.csv (reject), unit_id -> run_id via typed_falsification/units/units.jsonl.
  adsyn  (synthetic AD; e2syn/e3syn/nullsyn)  endpoints = experiments/1_sequential_agent/frontier_models/scripts/fx_analyze_p.py ENDPOINTS + part();
         POPPER = experiments/1_sequential_agent/frontier_models/results/fx_q38_<task> (Qwen) and fx_gemini_<task> (Gemini 4), loaded with fx_analyze_p.load();
         reference = experiments/1_sequential_agent/frontier_models/results/e2syn_gate.csv / e3syn_gate.csv (p_oracle < 0.1, as fx_analyze_p.py) per (tpl_id, seed);
         nullsyn has no gate (no reference); no one-shot or typed arm exists on the synthetic datasets.
  soc gen (experiments/1_sequential_agent/social_science_and_genetics)  endpoints, units, reference (units p_oracle < 0.10), POPPER (xd_<key>_pp_<dom>), one-shot (xd_<key>_os_<dom>)
         and typed (experiments/1_sequential_agent/social_science_and_genetics/typed/results/exec_A1_<key>.csv, reject) = experiments/1_sequential_agent/social_science_and_genetics/scripts/xd_analyze.py (U, ENDPOINTS, agent, typed);
         keys q38 (Qwen) and gemini (Gemini 4; no POPPER arm exists for it in soc/gen).
  nh     (experiments/1_sequential_agent/health_survey)  same through experiments/1_sequential_agent/health_survey/scripts/nh_analyze.py; keys q38 and gemini_nh (Gemini 4). POPPER gemini_nh uses the
         prespecified per-run view of the paper (paper/figures/paperstyle.py nh_run: the original file of a run that was later
         re-run, experiments/1_sequential_agent/health_survey/_errored_superseded_20261122/results/nh_gemini_nh_pp, otherwise experiments/1_sequential_agent/health_survey/results/nh_gemini_nh_pp); 216 runs.
2026-12-17 (follow-up): same-model typed arm for Gemini 4 (exp A1_gemini_fw, same frozen clients/executors as the
gemini/gemini_nh typed arms): typed_falsification/results/exec_A1_gemini_fw.csv (AD real), experiments/1_sequential_agent/social_science_and_genetics/typed/results/exec_A1_gemini_fw.csv (soc, gen),
experiments/1_sequential_agent/health_survey/typed/results/exec_A1_gemini_fw.csv (nh). In the Gemini blocks the typed comparator is now this arm ('typed, Gemini 4',
arm key 'typed'); the earlier comparators stay as extra arms 'popper_earlier' / 'oneshot_earlier' / 'typed_earlier'
(Gemini 4, earlier runs). AD real gets a Gemini block without framework arms: typed Gemini 4 (framework runs) next to the reference, typed Qwen
('typed_q38') and typed Gemini 4 (earlier runs) ('typed_earlier'). The Qwen blocks are unchanged.
Every arm is evaluated on the runs of the endpoint for which it has a result; framework arms are complete, so where a
comparator has fewer runs the framework arms are also reported on exactly the comparator's runs (run_set 'runs of <arm>').
Disagreement = runs whose decision differs from the reference test's decision, over all runs of a field with a per-run
reference, split by false and true claims (truth field). Proportions: Clopper-Pearson 95% CI.
-> experiments/2_other_agents_and_models/agent_frameworks/results/S2_summary.txt, experiments/2_other_agents_and_models/agent_frameworks/results/S2_endpoints.csv"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
AF = Path(__file__).resolve().parents[1]
P3 = AF.parents[2]
for sub in ("experiments/2_other_agents_and_models/one_shot_agent/scripts", "experiments/1_sequential_agent/social_science_and_genetics/scripts", "experiments/1_sequential_agent/health_survey/scripts", "experiments/1_sequential_agent/frontier_models/scripts"):
    sys.path.insert(0, str(P3 / sub))
import fx_analyze_p as fa  # noqa: E402
import ga_analyze as ga  # noqa: E402
import nh_analyze as na  # noqa: E402
import xd_analyze as xa  # noqa: E402

ALPHA = 0.10
cp = ga.cp
FW = {"biodsa_react": "BioDSA ReAct", "metagpt_di": "MetaGPT DI"}
MODEL = {"qwen": ("", "Qwen3.8-27B"), "gemini_fw": ("_gemini_fw", "Gemini 4")}
FIELDS = {"ad": "Alzheimer's imaging, real cohort data (tasks e1 permutation nulls, e2 structured nulls, e3 spike-ins)",
          "adsyn": "Alzheimer's imaging, synthetic counterparts (experiments/1_sequential_agent/frontier_models: e2syn, e3syn, nullsyn; same run_ids)",
          "soc": "Social science (experiments/1_sequential_agent/social_science_and_genetics soc)", "gen": "Genetics (experiments/1_sequential_agent/social_science_and_genetics gen)", "nh": "Health survey, NHANES (experiments/1_sequential_agent/health_survey)"}
TAGS = {"ad": ("e1", "e2", "e3"), "adsyn": ("e2syn", "e3syn", "nullsyn"), "soc": ("soc",), "gen": ("gen",), "nh": ("nh",)}
GEMINI_NOTE = ("The framework arms and the typed arm run with them (key gemini_fw) were run after the Gemini 4 "
               "test-bed arms; comparators marked earlier are those test-bed runs.")
EXPECTED = {"qwen": ("popper", "oneshot", "typed"), "gemini_fw": ("typed", "popper_earlier", "oneshot_earlier", "typed_earlier")}


# ------------------------------------------------------------------------------------------------ framework arms
def fw_arm(fw, field, model):
    rows = []
    sfx = MODEL[model][0]
    for tag in TAGS[field]:
        d = AF / "results" / f"{fw}_{tag}{sfx}"
        for line in open(d / "jobs.jsonl"):
            j = json.loads(line)
            f = d / f"{j['run_id']}.json"
            if not f.exists():
                continue
            r = json.load(open(f))
            s = r.get("supported")
            err = r.get("error")
            rows.append(dict(run_id=j["run_id"], v=s is True, nv=not isinstance(s, bool), err=bool(err),
                             err_kind=(str(err).split(":")[0][:40] if err else ""), truth_af=r.get("truth"),
                             extra=r.get("n_reminders", r.get("n_report_tasks")), exp=d.name))
    A = pd.DataFrame(rows)
    n_jobs = sum(sum(1 for _ in open(AF / "results" / f"{fw}_{tag}{sfx}" / "jobs.jsonl")) for tag in TAGS[field])
    A.attrs.update(n_jobs=n_jobs, src="experiments/2_other_agents_and_models/agent_frameworks/results/" + ",".join(f"{fw}_{t}{sfx}" for t in TAGS[field]))
    return A


def simple(df, src, err_col="err"):
    """Comparator arm -> DataFrame(run_id, v, err)."""
    out = pd.DataFrame({"run_id": df.run_id.values, "v": df.v.astype(bool).values,
                        "err": df[err_col].astype(bool).values if err_col in df else False})
    out.attrs["src"] = src
    return out


# ------------------------------------------------------------------------------------------------ fields
def field_ad():
    """Real AD (Fig 1 tasks): run table + POPPER + one-shot from ga_analyze.load(); reference per run; typed q38."""
    D = ga.load()
    D["family"] = D.family.astype(object)
    G2 = ga.G2
    seeds = {}
    for tag in ("e2", "e3"):
        for line in open(AF / "results" / f"biodsa_react_{tag}" / "jobs.jsonl"):
            j = json.loads(line)
            seeds[j["run_id"]] = (j["tpl_id"], int(j["seed"]))
    g2 = pd.read_csv(G2 / "results/e2_gate.csv")
    g3 = pd.read_csv(G2 / "results/e3_gate.csv")
    r2 = {(t, int(s)): p < 0.1 for t, s, p in zip(g2.tpl_id, g2.seed, g2.p_oracle)}
    r3 = {(t, int(s)): p <= 0.1 for t, s, p in zip(g3.tpl_id, g3.seed, g3.p_oracle)}
    U = pd.DataFrame([json.loads(line) for line in open(P3 / "typed_falsification/units/units.jsonl")])[["unit_id", "bench", "run_id"]]
    U = U[U.bench.isin(["E1", "E2", "E3"])]
    cg = pd.read_csv(P3 / "typed_falsification/results/compiler_gate.csv").set_index("unit_id")
    r1 = {rid: bool(cg.loc[u, "p_gold"] < ALPHA) for u, b, rid in zip(U.unit_id, U.bench, U.run_id) if b == "E1"}
    ref = []
    for rid, task in zip(D.run_id, D.task):
        ref.append(r1.get(rid, np.nan) if task == "adni" else r2[seeds[rid]] if task == "e2" else r3[seeds[rid]])
    D["ref"] = ref
    D["truth"] = D.truth.astype(bool)
    # comparators
    perr = []
    src = {"adni": "adni_rc1_q38", "e2": "e2_q38", "e3": "e3_q38"}
    for rid, task in zip(D.run_id, D.task):
        p = G2 / "results" / src[task] / f"{rid}.json"
        perr.append(bool(json.load(open(p)).get("error")) if p.exists() else np.nan)
    D["popper_err"] = perr
    pop = D[D.popper.notna()].assign(v=lambda x: x.popper.astype(bool), err=lambda x: x.popper_err.astype(bool))
    one = D[D.done].assign(v=lambda x: x.ga.astype(bool), err=lambda x: x.ga_err.astype(bool))
    e = pd.read_csv(P3 / "typed_falsification/results/exec_A1_q38.csv").merge(U[["unit_id", "run_id"]], on="unit_id")
    typ = pd.DataFrame({"run_id": e.run_id, "v": e.reject.astype(bool), "err": e.status.ne("ok")})

    def typ_ad(key):
        x = pd.read_csv(P3 / f"typed_falsification/results/exec_A1_{key}.csv").merge(U[["unit_id", "run_id"]], on="unit_id")
        return simple(pd.DataFrame({"run_id": x.run_id, "v": x.reject.astype(bool), "err": x.status.ne("ok")}),
                      f"typed_falsification/results/exec_A1_{key}.csv (reject)")
    comps = {"qwen": {"popper": ("POPPER (sequential)", "Qwen3.8-27B", simple(pop, "experiments/1_sequential_agent/imaging_test_beds/results/{adni_rc1_q38,e2_q38,e3_q38} (res)")),
                      "oneshot": ("one-shot code agent (GA)", "Qwen3.8-27B", simple(one, "experiments/2_other_agents_and_models/one_shot_agent/results/ga_q38_e{1,2,3} (res)")),
                      "typed": ("typed falsification", "Qwen3.8-27B", simple(typ, "typed_falsification/results/exec_A1_q38.csv (reject)"))},
             "gemini_fw": {"typed": ("typed, Gemini 4", "Gemini 4", typ_ad("gemini_fw")),
                       "typed_q38": ("typed, Qwen3.8-27B", "Qwen3.8-27B", simple(typ, "typed_falsification/results/exec_A1_q38.csv (reject)")),
                       "typed_earlier": ("typed falsification", "Gemini 4 (earlier runs)", typ_ad("gemini"))}}
    # endpoints: verbatim from experiments/2_other_agents_and_models/one_shot_agent/scripts/ga_analyze.py main() (masks; GA's oracle column replaced by the per-run reference)
    eps = [("P-E1 permutation-null Type-I", D.task.eq("adni"))]
    for fam in ("F1", "F2", "F3"):
        eps.append((f"P-E2 structured-null Type-I {fam}", D.task.eq("e2") & D.family.eq(fam) & ~D.truth & D.primary))
    eps.append(("P-E2 structured-null Type-I pooled", D.task.eq("e2") & ~D.truth & D.primary))
    for w in ("explicit", "implicit"):
        eps.append((f"E2 Type-I pooled | {w}", D.task.eq("e2") & ~D.truth & D.primary & D.wording.eq(w)))
    eps.append(("E2 power (true claims)", D.task.eq("e2") & D.truth))
    eps.append(("P-T E3 false localisation", D.task.eq("e3") & D.family.eq("T") & ~D.truth))
    eps.append(("E3 T power (true localisation)", D.task.eq("e3") & D.family.eq("T") & D.truth))
    eps.append(("E3 R Type-I (remote region)", D.task.eq("e3") & D.family.eq("R")))
    for fv in (0.10, 0.25, 0.50, 0.75):
        eps.append((f"E3 S power f = {fv:.2f}", D.task.eq("e3") & D.family.eq("S") & D.f.eq(fv)))
    eps.append(("P-S E3 power f >= 0.50", D.task.eq("e3") & D.family.eq("S") & (D.f >= 0.5)))
    # check: the per-run reference reproduces GA's gate-level oracle rates where GA defines one
    gacheck = {"P-E2 structured-null Type-I pooled": (g2[~g2.truth & g2.primary].p_oracle < 0.1).mean(),
               "P-T E3 false localisation": (g3[g3.family.eq("T") & ~g3.truth].p_oracle <= 0.1).mean(),
               "E3 R Type-I (remote region)": (g3[g3.family.eq("R")].p_oracle <= 0.1).mean(),
               "P-S E3 power f >= 0.50": (g3[g3.family.eq("S") & (g3.f >= 0.5)].p_oracle <= 0.1).mean()}
    for fam in ("F1", "F2", "F3"):
        gacheck[f"P-E2 structured-null Type-I {fam}"] = (g2[(g2.family == fam) & ~g2.truth & g2.primary].p_oracle < 0.1).mean()
    for name, m in eps:
        if name in gacheck:
            assert abs(D[m].ref.astype(float).mean() - gacheck[name]) < 1e-12, name
    frame = D[["run_id", "task", "truth", "ref"]].copy()
    return frame, [(n, frame.run_id.isin(D[m].run_id)) for n, m in eps], comps


def field_adsyn():
    """Synthetic AD (experiments/1_sequential_agent/frontier_models): FX endpoints via fx_analyze_p.part(); POPPER q38 / gemini via fx_analyze_p.load()."""
    rows = []
    for task in TAGS["adsyn"]:
        for line in open(AF / "results" / f"biodsa_react_{task}" / "jobs.jsonl"):
            j = json.loads(line)
            rows.append(dict(run_id=j["run_id"], task=task, seed=j.get("seed")))
    F = pd.DataFrame(rows)
    des = pd.DataFrame({"run_id": F.run_id})
    pq = {t: fa.load(P3 / "experiments/1_sequential_agent/frontier_models/results" / f"fx_q38_{t}", des[F.task.eq(t)]) for t in TAGS["adsyn"]}
    pa = {t: fa.load(P3 / "experiments/1_sequential_agent/frontier_models/results" / f"fx_gemini_{t}", des[F.task.eq(t)]) for t in TAGS["adsyn"]}
    meta = pd.concat([pq[t][["run_id", "tpl_id", "family"]] for t in TAGS["adsyn"]])      # FX's own family / template labels
    F = F.merge(meta, on="run_id", how="left")
    g2 = pd.read_csv(P3 / "experiments/1_sequential_agent/frontier_models/results/e2syn_gate.csv")
    g3 = pd.read_csv(P3 / "experiments/1_sequential_agent/frontier_models/results/e3syn_gate.csv")
    gate = {(t, int(s)): (bool(tr), p < 0.1) for g in (g2, g3) for t, s, tr, p in zip(g.tpl_id, g.seed, g.truth, g.p_oracle)}
    F["truth"] = [gate[(t, int(s))][0] if k != "nullsyn" else False for t, s, k in zip(F.tpl_id, F.seed.fillna(0), F.task)]
    F["ref"] = [gate[(t, int(s))][1] if k != "nullsyn" else np.nan for t, s, k in zip(F.tpl_id, F.seed.fillna(0), F.task)]
    eps = []
    for name, task, fam in fa.ENDPOINTS:
        sel = fa.part(F[F.task.eq(task)], task, fam)
        eps.append((name, F.run_id.isin(sel.run_id)))
    tog = lambda d: pd.DataFrame({"run_id": d.run_id, "v": d.res.astype(bool), "err": d.error.astype(bool)})  # noqa: E731
    comps = {"qwen": {"popper": ("POPPER (sequential)", "Qwen3.8-27B",
                                 simple(pd.concat([tog(pq[t]) for t in TAGS["adsyn"]]), "experiments/1_sequential_agent/frontier_models/results/fx_q38_{e2syn,e3syn,nullsyn} (res)"))},
             "gemini_fw": {"popper_earlier": ("POPPER (sequential)", "Gemini 4 (earlier runs)",
                                  simple(pd.concat([tog(pa[t]) for t in TAGS["adsyn"]]), "experiments/1_sequential_agent/frontier_models/results/fx_gemini_{e2syn,e3syn,nullsyn} (res)"))}}
    return F[["run_id", "task", "truth", "ref"]], eps, comps


def nh_gemini_nh_pp(U):
    """POPPER Gemini 4 on NHANES, prespecified per-run view (paperstyle.nh_run): original file of a re-run run."""
    sup, prod = P3 / "experiments/1_sequential_agent/health_survey/_errored_superseded_20261122/results/nh_gemini_nh_pp", P3 / "experiments/1_sequential_agent/health_survey/results/nh_gemini_nh_pp"
    rows = []
    for rid in U.run_id:
        f = sup / f"{rid}.json" if (sup / f"{rid}.json").exists() else prod / f"{rid}.json"
        if f.exists():
            r = json.load(open(f))
            rows.append(dict(run_id=rid, v=bool(r.get("res")), err=bool(r.get("error"))))
    return pd.DataFrame(rows, columns=["run_id", "v", "err"])


def typed_status(base, key, dom):
    e = pd.read_csv(base / f"exec_A1_{key}.csv")
    e = e[e.dom == dom]
    return dict(zip(e.run_id, e.status.ne("ok")))


def field_xdnh(dom):
    mod = na if dom == "nh" else xa
    U = mod.U[mod.U.dom == dom].copy()
    base = P3 / ("experiments/1_sequential_agent/health_survey/typed/results" if dom == "nh" else "experiments/1_sequential_agent/social_science_and_genetics/typed/results")
    rdir = "experiments/1_sequential_agent/health_survey/results/nh_{k}_{a}" if dom == "nh" else "experiments/1_sequential_agent/social_science_and_genetics/results/xd_{k}_{a}_" + dom

    def ty(key):
        t = mod.typed(key, dom)
        st = typed_status(base, key, dom)
        t["err"] = t.run_id.map(st).fillna(False).astype(bool)
        return simple(t, f"{base.relative_to(P3)}/exec_A1_{key}.csv (reject)")

    comps = {"qwen": {"popper": ("POPPER (sequential)", "Qwen3.8-27B", simple(mod.agent("q38", "pp", dom), rdir.format(k="q38", a="pp") + " (res)")),
                      "oneshot": ("one-shot code agent", "Qwen3.8-27B", simple(mod.agent("q38", "os", dom), rdir.format(k="q38", a="os") + " (res)")),
                      "typed": ("typed falsification", "Qwen3.8-27B", ty("q38"))}}
    if dom == "nh":
        comps["gemini_fw"] = {"typed": ("typed, Gemini 4", "Gemini 4", ty("gemini_fw")),
                          "popper_earlier": ("POPPER (sequential)", "Gemini 4 (earlier runs)",
                                     simple(nh_gemini_nh_pp(U), "experiments/1_sequential_agent/health_survey/_errored_superseded_20261122/results/nh_gemini_nh_pp + experiments/1_sequential_agent/health_survey/results/nh_gemini_nh_pp "
                                                             "(res; prespecified view as paperstyle.nh_run)")),
                          "oneshot_earlier": ("one-shot code agent", "Gemini 4 (earlier runs)", simple(mod.agent("gemini_nh", "os", dom), rdir.format(k="gemini_nh", a="os") + " (res)")),
                          "typed_earlier": ("typed falsification", "Gemini 4 (earlier runs)", ty("gemini_nh"))}
    else:
        comps["gemini_fw"] = {"typed": ("typed, Gemini 4", "Gemini 4", ty("gemini_fw")),
                          "oneshot_earlier": ("one-shot code agent", "Gemini 4 (earlier runs)", simple(mod.agent("gemini", "os", dom), rdir.format(k="gemini", a="os") + " (res)")),
                          "typed_earlier": ("typed falsification", "Gemini 4 (earlier runs)", ty("gemini"))}
    frame = pd.DataFrame({"run_id": U.run_id.values, "task": dom, "truth": U.truth.astype(bool).values,
                          "ref": U.oracle.astype(bool).values})
    eps = [(name, frame.run_id.isin(U[flt(U)].run_id)) for name, flt in mod.ENDPOINTS.items()]
    return frame, eps, comps


# ------------------------------------------------------------------------------------------------ computation
def stats_row(sel, A):
    m = sel.merge(A, on="run_id", how="inner")
    n = len(m)
    k = int(m.v.sum())
    lo, hi = cp(k, n) if n else (np.nan, np.nan)
    r = m[m.ref.notna()]
    nv = int(m.nv.sum()) if "nv" in m else np.nan
    return dict(n=n, k=k, rate=k / n if n else np.nan, ci_lo=lo, ci_hi=hi, ref_n=len(r), ref_k=int(r.ref.astype(bool).sum()),
                ref_rate=r.ref.astype(bool).mean() if len(r) else np.nan,
                n_disagree=int((r.v != r.ref.astype(bool)).sum()) if len(r) else np.nan,
                n_noverdict=nv, n_error=int(m.err.sum()) if "err" in m else np.nan,
                rate_excl_noverdict=(k / (n - nv)) if (n and nv == nv and n - nv > 0) else np.nan), set(m.run_id)


def cell(r, nv=True):
    if not r or not r["n"]:
        return "n/a"
    s = f"{r['k']}/{r['n']}={r['rate']:.3f} [{r['ci_lo']:.3f},{r['ci_hi']:.3f}]"
    if nv and r.get("n_noverdict") == r.get("n_noverdict") and r.get("n_noverdict"):
        s += f" nv{r['n_noverdict']}"
    return s


# pooled block (2026-12-17 follow-up): the paper's pooled denominators. Realistic false claims = AD E2 false primary
# (240) + structured-null false primary F1-F3 in soc, gen, nh (120 each) = 600; true claims of the same families = AD E2 true (88)
# + true F1-F3 (48 per field) = 232. Gemini 4: the three fields with same-data pairing only (soc, gen, nh: 360 / 144).
POOL_FALSE = {"ad": "P-E2 structured-null Type-I pooled", "soc": "structured-null Type-I (pooled F1-F3, false primary)",
              "gen": "structured-null Type-I (pooled F1-F3, false primary)", "nh": "structured-null Type-I (pooled F1-F3, false primary)"}
POOL_TRUE = {"ad": "E2 power (true claims)", "soc": "structured power (true F1-F3)", "gen": "structured power (true F1-F3)",
             "nh": "structured power (true F1-F3)"}
POOL_SPEC = {"qwen": (("ad", "soc", "gen", "nh"), ["biodsa_react", "metagpt_di", "popper", "oneshot", "typed"],
                      "Qwen3.8-27B, four fields (AD real, soc, gen, nh)"),
             "gemini_fw": (("soc", "gen", "nh"), ["biodsa_react", "metagpt_di", "typed"],
                       "Gemini 4, three fields with same-data pairing (soc, gen, nh); typed = same-model arm A1_gemini_fw")}
POOL_CHECK = {"qwen": {("typed", "false_k"): 55, ("typed", "true_k"): 220, ("oneshot", "false_k"): 51, ("oneshot", "true_k"): 224,
                       ("oneshot", "dis_false"): 49, ("typed", "dis_false"): 27, ("reference", "false_k"): 48,
                       ("reference", "true_k"): 232, ("popper", "false_k"): 231, ("popper", "true_k"): 107}}


def pooled(store):
    L, rows = ["", "=" * 160, "POOLED BLOCK: the paper's pooled denominators (realistic false claims = AD E2 false primary + F1-F3 false primary "
               "in each other field; true claims = the same families' true claims). Same run_ids for every arm.", ""], []
    for model, (fields, arms, title) in POOL_SPEC.items():
        parts = {}
        for kind, spec in (("false", POOL_FALSE), ("true", POOL_TRUE)):
            for field in fields:
                frame, eps, allarms = store[(field, model)]
                sel = frame[eps[spec[field]]]
                parts.setdefault(kind, []).append((field, sel, allarms))
        res = {}
        nfalse = sum(len(s) for _, s, _ in parts["false"])
        ntrue = sum(len(s) for _, s, _ in parts["true"])
        res["reference"] = dict(false_k=int(sum(s.ref.astype(bool).sum() for _, s, _ in parts["false"])), false_n=nfalse,
                                true_k=int(sum(s.ref.astype(bool).sum() for _, s, _ in parts["true"])), true_n=ntrue,
                                dis_false=0, dis_true=0, nv_false=np.nan, nv_true=np.nan, label="reference test", mod="")
        for ak in arms:
            d = {}
            for kind in ("false", "true"):
                m = pd.concat([s.merge(al[ak][2], on="run_id", how="inner") for _, s, al in parts[kind]])
                assert len(m) == (nfalse if kind == "false" else ntrue), (model, ak, kind, len(m))
                d[f"{kind}_k"], d[f"{kind}_n"] = int(m.v.sum()), len(m)
                d[f"dis_{kind}"] = int((m.v != m.ref.astype(bool)).sum())
                d[f"dis_{kind}_supported_ref_not"] = int((m.v & ~m.ref.astype(bool)).sum())
                d[f"dis_{kind}_notsupported_ref_supported"] = int((~m.v & m.ref.astype(bool)).sum())
                d[f"nv_{kind}"] = int(m.nv.sum()) if "nv" in m else np.nan
            al0 = parts["false"][0][2]
            d.update(label=al0[ak][0], mod=al0[ak][1])
            res[ak] = d
        L.append(f"-- {title}: {nfalse} realistic false claims, {ntrue} true claims")
        L.append(f"   {'arm':46s}{'false supported':>26s}{'true detected':>26s}{'differs from ref (false)':>30s}{'differs from ref (true)':>30s}"
                 f"{'no verdict F/T':>18s}")
        for ak in ["reference", *arms]:
            d = res[ak]
            lo, hi = cp(d["false_k"], d["false_n"])
            lo2, hi2 = cp(d["true_k"], d["true_n"])
            nvs = "-" if d["nv_false"] != d["nv_false"] else f"{d['nv_false']}/{d['nv_true']}"
            lab = d["label"] + (f" [{d['mod']}]" if d["mod"] else "")
            L.append(f"   {lab:46s}{d['false_k']:>4d}/{d['false_n']} = {d['false_k'] / d['false_n']:.3f} [{lo:.3f},{hi:.3f}]"
                     f"{d['true_k']:>5d}/{d['true_n']} = {d['true_k'] / d['true_n']:.3f} [{lo2:.3f},{hi2:.3f}]"
                     f"{d['dis_false']:>18d} ({d.get('dis_false_supported_ref_not', 0)}+{d.get('dis_false_notsupported_ref_supported', 0)})"
                     f"{d['dis_true']:>20d} ({d.get('dis_true_supported_ref_not', 0)}+{d.get('dis_true_notsupported_ref_supported', 0)})"
                     f"{nvs:>18s}")
            for kind in ("false", "true"):
                k, n = d[f"{kind}_k"], d[f"{kind}_n"]
                a, b = cp(k, n)
                rows.append(dict(field="pooled_" + "_".join(fields), model_block=model,
                                 endpoint=f"POOLED {'realistic false claims (supported)' if kind == 'false' else 'true claims (detected)'}",
                                 arm=ak, arm_label=d["label"], arm_model=d["mod"], run_set=f"{n} runs pooled over {', '.join(fields)}",
                                 n=n, k=k, rate=k / n, ci_lo=a, ci_hi=b, ref_n=n,
                                 ref_k=res["reference"][f"{kind}_k"], ref_rate=res["reference"][f"{kind}_k"] / n,
                                 n_disagree=d[f"dis_{kind}"], n_noverdict=d[f"nv_{kind}"],
                                 n_supported_ref_not=d.get(f"dis_{kind}_supported_ref_not", 0),
                                 n_notsupported_ref_supported=d.get(f"dis_{kind}_notsupported_ref_supported", 0),
                                 source="pooled from the per-field arms above"))
        L.append("   (differs from ref: total (supported where the reference test did not + not supported where it did))")
        chk = POOL_CHECK.get(model)
        if chk:
            bad = {f"{a}.{c}": (res[a][c], v) for (a, c), v in chk.items() if res[a][c] != v}
            L.append("   check against the paper's pooled numbers (typed 55/220, one-shot 51/224, disagreement one-shot 49 / typed 27, "
                     "reference 48/232, POPPER 231/107): " + ("all reproduced exactly" if not bad else f"DIFFERENCES (ours, paper): {bad}"))
        L.append("")
    return L, rows


def main():
    out, L, key_rows, store = [], [], [], {}
    builders = {"ad": field_ad, "adsyn": field_adsyn, "soc": lambda: field_xdnh("soc"), "gen": lambda: field_xdnh("gen"),
                "nh": lambda: field_xdnh("nh")}
    L += ["S2: third-party agent frameworks (BioDSA ReAct, MetaGPT Data Interpreter) vs POPPER, one-shot agent, typed falsification "
          "and the reference test, on identical run_ids. Share supported; Clopper-Pearson 95% CI.",
          "Cells: k/n=rate [CI]; 'nv<x>' = runs without a parsable verdict (counted as not supported, prespecified).",
          "Reference = reference ('oracle') test on the same datasets (see script docstring for the source of each field).",
          GEMINI_NOTE, ""]
    for field, builder in builders.items():
        frame, eps, comps = builder()
        for model in ("qwen", "gemini_fw"):
            if model not in comps:
                continue
            mlabel = MODEL[model][1]
            has_fw = not (field == "ad" and model == "gemini_fw")          # no hosted-model framework arm on cohort data (by design)
            arms = {fw: (lab, mlabel.split(" (")[0], fw_arm(fw, field, model)) for fw, lab in FW.items()} if has_fw else {}
            for fw, (_, _, A) in arms.items():
                tm = A.merge(frame[["run_id", "truth"]], on="run_id")
                bad = int((tm.truth_af.notna() & (tm.truth_af.astype(bool) != tm.truth)).sum())
                assert bad == 0, (field, model, fw, "truth mismatch", bad)
                assert set(A.run_id) == set(frame.run_id), (field, model, fw, "run_id set differs from the field's run table")
            allarms = {**arms, **comps[model]}
            store[(field, model)] = (frame, dict(eps), allarms)
            L.append("=" * 160)
            L.append(f"== {FIELDS[field]} | framework model: {mlabel}" if has_fw else
                     f"== {FIELDS[field]} | Gemini 4: typed arm only (no framework arm on real AD data, by design)")
            for ak, (lab, mod, A) in allarms.items():
                src = A.attrs.get("src", "")
                inr = len(set(A.run_id) & set(frame.run_id))
                extra = ""
                if ak in FW:
                    errk = Counter(A[A.nv].err_kind.replace("", "no error recorded"))
                    extra = (f"; no verdict {int(A.nv.sum())} (with error {int((A.nv & A.err).sum())}; kinds {dict(errk)}); "
                             f"{'reminders' if ak == 'biodsa_react' else 'report tasks'} per run {dict(sorted(Counter('none' if pd.isna(x) else str(int(x)) for x in A.extra).items()))}; "
                             f"results {len(A)}/{A.attrs['n_jobs']} jobs")
                else:
                    extra = f"; runs with error/failed status {int(A.err.sum())} (counted as not supported)"
                L.append(f"   {lab} [{mod}]: {inr}/{len(frame)} runs of this field; source {src}{extra}")
            missing = [x for x in EXPECTED[model] if x not in comps[model]]
            if missing:
                L.append(f"   not available for this field/model: {', '.join(missing)}")
            hdr = ["reference"] + [allarms[a][0] for a in allarms]
            L.append(f"   {'endpoint':52s}" + "".join(f"{h:>42s}" for h in hdr))
            for name, mask in eps:
                sel = frame[mask]
                if not len(sel):
                    continue
                rs = sel[sel.ref.notna()]
                ref = dict(n=len(rs), k=int(rs.ref.astype(bool).sum()), rate=rs.ref.astype(bool).mean() if len(rs) else np.nan)
                if len(rs):
                    ref["ci_lo"], ref["ci_hi"] = cp(ref["k"], ref["n"])
                out.append(dict(field=field, model_block=model, endpoint=name, arm="reference", arm_label="reference test",
                                arm_model="", run_set="all runs of the endpoint", n=ref["n"], k=ref["k"], rate=ref["rate"],
                                ci_lo=ref.get("ci_lo", np.nan), ci_hi=ref.get("ci_hi", np.nan), source="see docstring"))
                cells, res, runsets = [cell(ref, False) if ref["n"] else "n/a (no gate)"], {}, {}
                for ak, (lab, mod, A) in allarms.items():
                    r, rs_ = stats_row(sel, A)
                    res[ak], runsets[ak] = r, rs_
                    cells.append(cell(r))
                    out.append(dict(field=field, model_block=model, endpoint=name, arm=ak, arm_label=lab, arm_model=mod,
                                    run_set="all runs of the endpoint with a result", **r, source=A.attrs.get("src", "")))
                L.append(f"   {name:52s}" + "".join(f"{c:>42s}" for c in cells))
                # comparators with fewer runs: framework arms on exactly the comparator's runs
                for ck in comps[model]:
                    if arms and res[ck]["n"] and res[ck]["n"] < len(sel):
                        sub = sel[sel.run_id.isin(runsets[ck])]
                        parts = []
                        for fw in FW:
                            r, _ = stats_row(sub, arms[fw][2])
                            parts.append(f"{FW[fw]} {cell(r)}")
                            out.append(dict(field=field, model_block=model, endpoint=name, arm=fw, arm_label=FW[fw], arm_model=arms[fw][1],
                                            run_set=f"runs of {ck} ({allarms[ck][1]})", **r, source=arms[fw][2].attrs["src"]))
                        rr = sub[sub.ref.notna()]
                        parts.append(f"reference {int(rr.ref.astype(bool).sum())}/{len(rr)}" if len(rr) else "reference n/a")
                        L.append(f"      on the {res[ck]['n']} runs of {allarms[ck][0]} [{allarms[ck][1]}]: " + " | ".join(parts))
                key_rows.append((field, model, name, ref, res))
            # disagreement with the reference test, all runs of the field with a per-run reference
            L.append("   disagreement with the reference test (runs whose decision differs; all runs of this field with a per-run reference):")
            fr = frame[frame.ref.notna()]
            for ak, (lab, mod, A) in allarms.items():
                m = fr.merge(A, on="run_id")
                m["ref"] = m.ref.astype(bool)
                parts = []
                for tv, tl in ((False, "false claims"), (True, "true claims")):
                    s = m[m.truth == tv]
                    if not len(s):
                        continue
                    k = int((s.v != s.ref).sum())
                    lo, hi = cp(k, len(s))
                    a, b = int((s.v & ~s.ref).sum()), int((~s.v & s.ref).sum())
                    parts.append(f"{tl} {k}/{len(s)}={k / len(s):.3f} [{lo:.3f},{hi:.3f}] (supported where reference not {a}; "
                                 f"not supported where reference supported {b})")
                    out.append(dict(field=field, model_block=model, endpoint=f"DISAGREEMENT with reference | {tl}", arm=ak, arm_label=lab,
                                    arm_model=mod, run_set="all runs of the field with a per-run reference", n=len(s), k=k, rate=k / len(s),
                                    ci_lo=lo, ci_hi=hi, n_supported_ref_not=a, n_notsupported_ref_supported=b,
                                    n_noverdict=int(s.nv.sum()) if "nv" in s else np.nan, n_error=int(s.err.sum()),
                                    source=A.attrs.get("src", "")))
                L.append(f"     {lab + ' [' + mod + ']':58s} " + "; ".join(parts) + f"  (n runs {len(m)})")
            if fr.shape[0] < frame.shape[0]:
                L.append(f"     ({len(frame) - len(fr)} runs without a per-run reference are not in this count: "
                         f"{', '.join(sorted(set(frame[frame.ref.isna()].task)))})")
            L.append("")
    P, out_pool = pooled(store)
    out += out_pool
    E = pd.DataFrame(out)
    E.insert(1, "field_label", E.field.map(FIELDS))
    E.insert(3, "model_label", E.model_block.map({k: v[1] for k, v in MODEL.items()}))
    E.to_csv(AF / "results/S2_endpoints.csv", index=False)

    # compact key table
    KEY = {"ad": [("false support, realistic false claims", "P-E2 structured-null Type-I pooled"),
                  ("false localisation", "P-T E3 false localisation"),
                  ("detection, planted signals f>=0.50", "P-S E3 power f >= 0.50"),
                  ("detection, true structured claims", "E2 power (true claims)"),
                  ("permutation-null support", "P-E1 permutation-null Type-I")],
           "adsyn": [("false support, realistic false claims", "E2 pooled Type-I"), ("false localisation", "T false localisation"),
                     ("detection, planted signals f>=0.50", "S power f>=0.50"), ("permutation-null support", "null Type-I")],
           "xd": [("false support, realistic false claims", "structured-null Type-I (pooled F1-F3, false primary)"),
                  ("false localisation", "false localisation (T false)"), ("detection, planted signals f>=0.50", "S power f >= 0.50"),
                  ("detection, true structured claims", "structured power (true F1-F3)"),
                  ("permutation-null support", "permutation-null Type-I (P)")]}
    K = ["", "=" * 160, "KEY ENDPOINTS (share supported, k/n; same run_ids within a row; '-' = arm not available)", ""]
    COLS = {"qwen": (["reference", "biodsa_react", "metagpt_di", "popper", "oneshot", "typed"],
                     ["reference", "BioDSA", "DI", "POPPER", "one-shot", "typed"]),
            "gemini_fw": (["reference", "biodsa_react", "metagpt_di", "typed", "popper_earlier", "oneshot_earlier", "typed_earlier", "typed_q38"],
                      ["reference", "BioDSA-Gemini", "DI-Gemini", "typed-Gemini", "POPPER-earlier", "one-shot-earlier", "typed-earlier", "typed-Qwen"])}
    for model in ("qwen", "gemini_fw"):
        cols, clab = COLS[model]
        K.append(f"-- framework model {MODEL[model][1]}" + (
            "; typed-Gemini = same-model typed arm (A1_gemini_fw); *-earlier = earlier Gemini 4 runs (adsyn POPPER, "
            "soc/gen one-shot + typed, AD real typed; nh POPPER, one-shot, typed); typed-Qwen shown for AD real only "
            "(no Gemini framework arm there)" if model == "gemini_fw" else "; comparators: Qwen3.8-27B"))
        K.append(f"   {'field':6s} {'endpoint':40s}" + "".join(f"{c:>20s}" for c in clab))
        for field in FIELDS:
            for lab, ep in KEY["xd" if field in ("soc", "gen", "nh") else field]:
                hit = [x for x in key_rows if x[0] == field and x[1] == model and x[2] == ep]
                if not hit:
                    continue
                _, _, _, ref, res = hit[0]
                cs = []
                for c in cols:
                    r = ref if c == "reference" else res.get(c)
                    cs.append(f"{r['k']}/{r['n']}={r['rate']:.3f}" if r and r["n"] else "-")
                K.append(f"   {field:6s} {lab:40s}" + "".join(f"{c:>20s}" for c in cs))
            dis = E[(E.field == field) & (E.model_block == model) & E.endpoint.str.startswith("DISAGREEMENT")]
            for tl in ("false claims", "true claims"):
                d = dis[dis.endpoint.str.endswith(tl)].set_index("arm")
                if not len(d):
                    continue
                cs = ["-"] + [f"{int(d.loc[c, 'k'])}/{int(d.loc[c, 'n'])}={d.loc[c, 'rate']:.3f}" if c in d.index else "-" for c in cols[1:]]
                K.append(f"   {field:6s} {'disagreement with reference, ' + tl:40s}" + "".join(f"{c:>20s}" for c in cs))
        K.append("")
    text = "\n".join(L[:5] + K + L[5:] + P) + "\n"
    (AF / "results/S2_summary.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
