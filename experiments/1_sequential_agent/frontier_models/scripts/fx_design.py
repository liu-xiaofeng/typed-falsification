#!/usr/bin/env python3
"""FX-P design (fixed before any FX-P result): job lists for POPPER on the synthetic benchmarks, taken from the Qwen
real-data job lists of Fig 1 (same run_id = same template x seed x wording, so every synthetic run has a real-data
Qwen comparator), task mapped to its synthetic counterpart:
  e2syn   first 40 false primary runs per family (F1, F2, F3) in the pass order of results/e2_q38/jobs.jsonl  -> 120
  e3syn   S (true) claims at f 0.50 / 0.75: first 36 in pass order; T false (localisation): all 32           ->  68
  nullsyn first 40 runs of results/adni_rc1_q38/jobs.jsonl (relevance checker on, as the Fig 1 primary arm)  ->  40
Written for two models: gemini (Gemini 4) and q38 (local-qwen3.8-27b, bridge).
Each exp is ordered so that an interrupted run (e.g. at the budget cap) leaves balanced parts."""
import json
import os
from pathlib import Path

P3 = Path(__file__).resolve().parents[4]
G, FX = P3 / "experiments/1_sequential_agent/imaging_test_beds", P3 / "experiments/1_sequential_agent/frontier_models"
H2 = {t["tpl_id"]: t for t in json.load(open(G / "scripts/e2/hypotheses_e2.json"))}
H3 = {t["tpl_id"]: t for t in json.load(open(G / "scripts/e3/hypotheses_e3.json"))}
jl = lambda p: [json.loads(x) for x in open(p)]  # noqa: E731

e2 = []
for fam in ("F1", "F2", "F3"):
    e2 += [j for j in jl(G / "results/e2_q38/jobs.jsonl")
           if H2[j["tpl_id"]]["family"] == fam and not H2[j["tpl_id"]]["truth"] and H2[j["tpl_id"]]["primary"]][:40]
e3 = [j for j in jl(G / "results/e3_q38/jobs.jsonl") if j["family"] == "S" and j["f"] in (0.5, 0.75)][:36]
e3 += [j for j in jl(G / "results/e3_q38/jobs.jsonl") if j["family"] == "T" and not j["truth"]]
nl = jl(G / "results/adni_rc1_q38/jobs.jsonl")[:40]
parts = {"e2syn": e2, "e3syn": e3, "nullsyn": nl}
models = {"gemini": "Gemini 4", "q38": "local-qwen3.8-27b"}
rows = []
for m, mname in models.items():
    for task, J in parts.items():
        exp = f"fx_{m}_{task}"
        d = FX / "results" / exp
        d.mkdir(parents=True, exist_ok=True)
        # interleave families / parts round-robin so a truncated run stays balanced
        key = (lambda j: H2[j["tpl_id"]]["family"]) if task == "e2syn" else (lambda j: j.get("family", "null"))
        groups = {}
        for j in J:
            groups.setdefault(key(j), []).append(j)
        order = [v[i] for i in range(max(len(v) for v in groups.values())) for v in groups.values() if i < len(v)]
        with open(d / "jobs.jsonl", "w") as f:
            for j in order:
                real = j["out_json"]
                j = {**j, "task": task, "model": mname, "out_json": str(d / (j["run_id"] + ".json")),
                     "logdir": str(FX / "logs" / exp / j["run_id"])}
                f.write(json.dumps(j) + "\n")
                rows.append({"exp": exp, "run_id": j["run_id"], "real_comparator": real})
        print(exp, len(order), {k: len(v) for k, v in groups.items()})
with open(FX / "results/fx_design.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
