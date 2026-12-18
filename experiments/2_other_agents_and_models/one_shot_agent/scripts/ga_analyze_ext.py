#!/usr/bin/env python3
"""GA-B analyses (prespecified_GA.txt amendment GA-B). Run-level aggregates only.
GA-W: generic agent with Qwen3-30B (experiments/2_other_agents_and_models/one_shot_agent/results/ga_w30_e{1,2,3}) vs POPPER with Qwen3-30B on the same Fig 1 runs
      (gng2 results adni_rc1_w30 / e2_w30 / e3_w30); endpoint definitions IDENTICAL to ga_analyze.py (imported unchanged).
GA-R: generic agent with Qwen3.8 on E3b (outcome re-coded; experiments/2_other_agents_and_models/one_shot_agent/results/ga_q38_e3b) vs the same agent on the matching
      E3 dataset (ga_q38_e3, matched on src_tpl + seed): share of identical verdicts (typed system: 144/144; POPPER 0.604);
      E3b S power (f >= 0.50) and T false localisation, GA vs POPPER e3b_q38.
-> experiments/2_other_agents_and_models/one_shot_agent/results/GA_W_summary.txt / GA_W_endpoints.csv, GA_R_summary.txt"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ga_analyze as ga  # noqa: E402

GA = ga.GA
G2 = ga.G2


def ga_w():
    ga.EXPS = {"ga_w30_e1": "adni_rc1_w30", "ga_w30_e2": "e2_w30", "ga_w30_e3": "e3_w30"}
    # reuse ga.main's computation, redirecting its outputs
    orig_write = Path.write_text
    out_txt = GA / "results/GA_W_summary.txt"

    def write_text(self, data, *a, **k):
        if self.name == "GA_summary.txt":
            self = out_txt
            data = data.replace("GA (generic code agent, Qwen3.8-27B) vs POPPER", "GA-W (generic code agent, Qwen3-30B instruct) vs POPPER")
            data = data.replace("READING (prespecified section 5): G1", "READING GA-W (prespecified GA-B): W2 capability-dependent [G1 rule]")
            data = data.replace("READING (prespecified section 5): G2", "READING GA-W (prespecified GA-B): W1 calibration holds for the weaker model [G2 rule]")
            data = data.replace("READING (prespecified section 5): G3", "READING GA-W (prespecified GA-B): W3 intermediate [G3 rule]")
        return orig_write(self, data, *a, **k)
    orig_csv = pd.DataFrame.to_csv

    def to_csv(self, path, *a, **k):
        if str(path).endswith("GA_endpoints.csv"):
            path = GA / "results/GA_W_endpoints.csv"
        return orig_csv(self, path, *a, **k)
    Path.write_text, pd.DataFrame.to_csv = write_text, to_csv
    try:
        ga.main()
    finally:
        Path.write_text, pd.DataFrame.to_csv = orig_write, orig_csv


def ga_r():
    T3b = {t["tpl_id"]: t for t in json.load(open(G2 / "scripts/e3b/hypotheses_e3b.json"))}
    e3 = {}
    for l in open(GA / "results/ga_q38_e3/jobs.jsonl"):
        j = json.loads(l)
        p = Path(j["out_json"])
        if p.exists():
            e3[(j["tpl_id"], int(j["seed"]))] = bool(json.load(open(p))["res"])
    rows = []
    for l in open(GA / "results/ga_q38_e3b/jobs.jsonl"):
        j = json.loads(l)
        t = T3b[j["tpl_id"]]
        p, pp = Path(j["out_json"]), G2 / "results/e3b_q38" / f"{j['run_id']}.json"
        if not p.exists():
            continue
        rows.append(dict(run_id=j["run_id"], src=t["src_tpl"], seed=int(j["seed"]), family=t["family"], truth=bool(t["truth"]),
                         f=float(t["f"]), ga=bool(json.load(open(p))["res"]), popper=bool(json.load(open(pp))["res"]) if pp.exists() else np.nan,
                         ga_e3=e3.get((t["src_tpl"], int(j["seed"])))))
    D = pd.DataFrame(rows)
    m = D.ga_e3.notna()
    same = (D[m].ga == D[m].ga_e3.astype(bool))
    k, n = int(same.sum()), int(m.sum())
    lo, hi = ga.cp(k, n)
    lines = ["GA-R: generic code agent (Qwen3.8) on E3b (outcome re-coded) vs the same agent on the matching E3 data", "",
             f"runs: {len(D)}/144 with a GA E3b result; matched to a GA E3 run: {n}",
             f"same verdict E3 vs E3b: {k}/{n} = {k / n:.3f} [{lo:.3f}, {hi:.3f}]  (typed system 144/144 = 1.000; POPPER 0.604)"]
    for lab, mm in (("E3b S power f >= 0.50", D.family.eq("S") & (D.f >= 0.5)), ("E3b T false localisation", D.family.eq("T") & ~D.truth),
                    ("E3b T power (true)", D.family.eq("T") & D.truth)):
        d = D[mm]
        kk, nn = int(d.ga.sum()), len(d)
        a, b = ga.cp(kk, nn) if nn else (np.nan, np.nan)
        lines.append(f"{lab:28s} GA {kk}/{nn} = {kk / nn:.3f} [{a:.3f}, {b:.3f}] | POPPER {d.popper.mean():.3f}" if nn else f"{lab}: n/a")
    lines += ["", "READING GA-R (prespecified GA-B): " + ("R-a reproducible (same verdict >= 0.95)" if n and k / n >= 0.95 else
                                                         "R-b not reproducible (< 0.95): typed claims add reproducibility")]
    (GA / "results/GA_R_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    which = sys.argv[1:] or ["w", "r"]
    if "w" in which:
        ga_w()
        print()
    if "r" in which:
        ga_r()
