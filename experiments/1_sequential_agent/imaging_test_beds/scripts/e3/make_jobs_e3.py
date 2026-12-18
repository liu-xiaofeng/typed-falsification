#!/usr/bin/env python3
"""E3 job lists: every template x its seeds, ordered by seed rank (pass k = k-th seed of every template), so an
interrupted run leaves balanced passes. Templates the validity gate dropped (results/e3_gate_decision.json, T pairs)
are excluded. usage: make_jobs_e3.py --exp e3_q38 --model local-qwen3.8-27b"""
import argparse, json, os
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap = argparse.ArgumentParser(); ap.add_argument("--exp", required=True); ap.add_argument("--model", required=True)
ap.add_argument("--relevance", type=int, default=1)
a = ap.parse_args()
T = json.load(open(os.path.join(ROOT, "scripts/e3/hypotheses_e3.json")))
dec = json.load(open(os.path.join(ROOT, "results/e3_gate_decision.json")))
T = [t for t in T if t["family"] != "T" or dec["T_keep"].get(t["world"], False)]
exp_dir = os.path.join(ROOT, "results", a.exp); os.makedirs(exp_dir, exist_ok=True)
jobs = []
for k in range(max(len(t["seeds"]) for t in T)):
    for t in T:
        if k >= len(t["seeds"]):
            continue
        s = t["seeds"][k]; rid = f"{t['tpl_id']}_s{s}"
        jobs.append({"run_id": rid, "relevance": a.relevance, "model": a.model, "task": "e3", "tpl_id": t["tpl_id"],
                     "hyp_id": t["tpl_id"], "dataset": f"{t['world']}_f{int(round(100 * t['f'])):02d}_s{s}", "seed": s, "perm": s,
                     "wording": t["wording_by_seed"][str(s)], "pass_idx": k, "family": t["family"], "f": t["f"],
                     "target": t["target"], "truth": t["truth"],
                     "out_json": os.path.join(exp_dir, rid + ".json"), "logdir": os.path.join(ROOT, "logs", a.exp, rid)})
with open(os.path.join(exp_dir, "jobs.jsonl"), "w") as f:
    for j in jobs: f.write(json.dumps(j) + "\n")
print(a.exp, len(jobs), "jobs", {fam: sum(j["family"] == fam for j in jobs) for fam in ("S", "T", "R")})
