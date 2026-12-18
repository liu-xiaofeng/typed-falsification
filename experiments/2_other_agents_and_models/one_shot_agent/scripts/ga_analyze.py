#!/usr/bin/env python3
"""GA analysis (prespecified_GA.txt sections 4-6). Run-level aggregates only.
GA = generic code agent (experiments/2_other_agents_and_models/one_shot_agent/results/ga_q38_e{1,2,3}); comparator = the Fig 1 POPPER run with the same run_id
(experiments/1_sequential_agent/imaging_test_beds/results/<src_exp>/<run_id>.json, field res; read only); oracle = gng2 e2_gate.csv / e3_gate.csv.
Endpoints with Clopper-Pearson 95% CI; GA - POPPER paired on identical run_ids, cluster bootstrap by template (B 2000,
seed 20261118). Readings G1/G2/G3 as written. Secondary decision rule: reported p < 0.10 (res_p).
-> experiments/2_other_agents_and_models/one_shot_agent/results/GA_summary.txt, GA_endpoints.csv"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

GA = Path(__file__).resolve().parents[1]
G2 = GA.parents[2] / "experiments/1_sequential_agent/imaging_test_beds"
B, SEED = 2000, 20261118
EXPS = {"ga_q38_e1": "adni_rc1_q38", "ga_q38_e2": "e2_q38", "ga_q38_e3": "e3_q38"}


def cp(k, n):
    return (stats.beta.ppf(.025, k, n - k + 1) if k else 0.0, stats.beta.ppf(.975, k + 1, n - k) if k < n else 1.0)


def load():
    T2 = {t["tpl_id"]: t for t in json.load(open(G2 / "scripts/e2/hypotheses_e2.json"))}
    T3 = {t["tpl_id"]: t for t in json.load(open(G2 / "scripts/e3/hypotheses_e3.json"))}
    rows = []
    for exp, src in EXPS.items():
        for l in open(GA / "results" / exp / "jobs.jsonl"):
            j = json.loads(l)
            fg, fp = Path(j["out_json"]), G2 / "results" / src / f"{j['run_id']}.json"
            g = json.load(open(fg)) if fg.exists() else None
            p = json.load(open(fp)) if fp.exists() else None
            r = {"exp": exp, "run_id": j["run_id"], "task": j["task"], "done": g is not None,
                 "ga": bool(g["res"]) if g else np.nan, "ga_p": bool(g.get("res_p")) if g else np.nan,
                 "ga_err": bool(g.get("error")) if g else np.nan, "ga_tools": g.get("n_tool_calls") if g else np.nan,
                 "popper": bool(p["res"]) if p else np.nan}
            if j["task"] == "adni":
                r.update(cluster=j["hyp_id"], family="null", truth=False, primary=True)
            elif j["task"] == "e2":
                t = T2[j["tpl_id"]]
                r.update(cluster=j["tpl_id"], family=t["family"], truth=bool(t["truth"]), primary=bool(t["primary"]),
                         wording=t["wording_by_seed"][str(int(j["perm"]))])
            else:
                t = T3[j["tpl_id"]]
                r.update(cluster=j["tpl_id"], family=t["family"], truth=bool(t["truth"]), f=float(t["f"]), primary=True)
            rows.append(r)
    return pd.DataFrame(rows)


def boot_diff(d, rng):
    g = d.assign(dd=d.ga.astype(float) - d.popper.astype(float)).groupby("cluster").dd.agg(["sum", "count"])
    ii = rng.integers(0, len(g), (B, len(g)))
    bs = g["sum"].to_numpy()[ii].sum(1) / g["count"].to_numpy()[ii].sum(1)
    return float((d.ga.astype(float) - d.popper.astype(float)).mean()), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def main():
    D = load()
    G2g = pd.read_csv(G2 / "results/e2_gate.csv")
    G3g = pd.read_csv(G2 / "results/e3_gate.csv")
    eps = [("P-E1 permutation-null Type-I", D.task.eq("adni"), np.nan)]
    for fam in ("F1", "F2", "F3"):
        g = G2g[(G2g.family == fam) & ~G2g.truth & G2g.primary]
        eps.append((f"P-E2 structured-null Type-I {fam}", D.task.eq("e2") & D.family.eq(fam) & ~D.truth & D.primary,
                    (g.p_oracle < 0.1).mean()))
    eps.append(("P-E2 structured-null Type-I pooled", D.task.eq("e2") & ~D.truth & D.primary,
                (G2g[~G2g.truth & G2g.primary].p_oracle < 0.1).mean()))
    for w in ("explicit", "implicit"):
        eps.append((f"E2 Type-I pooled | {w}", D.task.eq("e2") & ~D.truth & D.primary & D.wording.eq(w), np.nan))
    eps.append(("E2 power (true claims)", D.task.eq("e2") & D.truth, np.nan))
    tf = G3g[G3g.family.eq("T") & ~G3g.truth]
    eps.append(("P-T E3 false localisation", D.task.eq("e3") & D.family.eq("T") & ~D.truth, (tf.p_oracle <= 0.1).mean()))
    tt = G3g[G3g.family.eq("T") & G3g.truth]
    eps.append(("E3 T power (true localisation)", D.task.eq("e3") & D.family.eq("T") & D.truth, (tt.p_oracle <= 0.1).mean()))
    rr = G3g[G3g.family.eq("R")]
    eps.append(("E3 R Type-I (remote region)", D.task.eq("e3") & D.family.eq("R"), (rr.p_oracle <= 0.1).mean()))
    for fv in (0.10, 0.25, 0.50, 0.75):
        eps.append((f"E3 S power f = {fv:.2f}", D.task.eq("e3") & D.family.eq("S") & D.f.eq(fv), np.nan))
    so = G3g[G3g.family.eq("S") & (G3g.f >= 0.5)] if "f" in G3g.columns else None
    eps.append(("P-S E3 power f >= 0.50", D.task.eq("e3") & D.family.eq("S") & (D.f >= 0.5),
                (so.p_oracle <= 0.1).mean() if so is not None else np.nan))
    rng = np.random.default_rng(SEED)
    out, lines = [], ["GA (generic code agent, Qwen3.8-27B) vs POPPER (same model, same runs) - share validated", ""]
    lines.append(f"runs: {int(D.done.sum())}/{len(D)} with a GA result; GA runs with an error / no verdict: "
                 f"{int(D.ga_err.fillna(False).sum())}; median tool calls {D.ga_tools.median():.0f}")
    lines.append("")
    for name, m, orc in eps:
        d = D[m & D.done & D.popper.notna()]
        k, n = int(d.ga.sum()), len(d)
        lo, hi = cp(k, n) if n else (np.nan, np.nan)
        kp = int(d.popper.sum())
        dd, dlo, dhi = boot_diff(d, rng) if n else (np.nan,) * 3
        kq = int(d.ga_p.sum())
        out.append(dict(endpoint=name, n=n, ga_k=k, ga=k / n if n else np.nan, ga_lo=lo, ga_hi=hi, popper=kp / n if n else np.nan,
                        diff=dd, diff_lo=dlo, diff_hi=dhi, oracle=orc, ga_p_rule=kq / n if n else np.nan))
        lines.append(f"{name:38s} GA {k}/{n} = {k / n:.3f} [{lo:.3f}, {hi:.3f}] | POPPER {kp / n:.3f} | GA-POPPER {dd:+.3f} "
                     f"[{dlo:+.3f}, {dhi:+.3f}] | oracle {orc:.3f} | GA (p<0.10 rule) {kq / n:.3f}" if n else f"{name}: n/a")
    E = pd.DataFrame(out)
    E.to_csv(GA / "results/GA_endpoints.csv", index=False)
    e2 = E[E.endpoint == "P-E2 structured-null Type-I pooled"].iloc[0]
    t = E[E.endpoint == "P-T E3 false localisation"].iloc[0]
    g1 = (e2.ga > 0.15 and e2.ga_lo > 0.10) or (t.ga > 0.12 and t.ga_lo > 0.10)
    g2 = e2.ga <= 0.12 and t.ga <= 0.12
    lines += ["", "READING (prespecified section 5): " + ("G1 - not specific to POPPER: a generic agent translating the claim fails too"
                                                      if g1 else "G2 - POPPER adds the failure; a generic agent is closer to calibrated"
                                                      if g2 else "G3 - intermediate; no headline claim")]
    (GA / "results/GA_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
