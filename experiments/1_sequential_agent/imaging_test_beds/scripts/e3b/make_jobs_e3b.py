#!/usr/bin/env python3
"""E3b job lists (same ordering rule as E3: by seed rank). usage:
  make_jobs_e3b.py --exp e3b_q38 --model local-qwen3.8-27b [--smoke e3b006,e3b016,e3b018 --seed 1]"""
import argparse, json, os
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap = argparse.ArgumentParser(); ap.add_argument("--exp", required=True); ap.add_argument("--model", required=True)
ap.add_argument("--relevance", type=int, default=1); ap.add_argument("--smoke", default=""); ap.add_argument("--seed", type=int, default=1)
a = ap.parse_args()
T = json.load(open(os.path.join(ROOT, "scripts/e3b/hypotheses_e3b.json")))
if a.smoke:
    keep = a.smoke.split(",")
    T = [dict(t, seeds=[a.seed]) for t in T if t["tpl_id"] in keep]
    assert len(T) == len(keep)
exp_dir = os.path.join(ROOT, "results", a.exp); os.makedirs(exp_dir, exist_ok=True)
jobs = []
for k in range(max(len(t["seeds"]) for t in T)):
    for t in T:
        if k >= len(t["seeds"]):
            continue
        s = t["seeds"][k]; rid = f"{t['tpl_id']}_s{s}"
        jobs.append({"run_id": rid, "relevance": a.relevance, "model": a.model, "task": "e3b", "tpl_id": t["tpl_id"],
                     "hyp_id": t["tpl_id"], "src_tpl": t["src_tpl"], "dataset": f"{t['world']}_f{int(round(100 * t['f'])):02d}_s{s}",
                     "seed": s, "perm": s, "wording": t["wording_by_seed"][str(s)], "pass_idx": k, "family": t["family"],
                     "f": t["f"], "target": t["target"], "truth": t["truth"],
                     "out_json": os.path.join(exp_dir, rid + ".json"), "logdir": os.path.join(ROOT, "logs", a.exp, rid)})
with open(os.path.join(exp_dir, "jobs.jsonl"), "w") as f:
    for j in jobs: f.write(json.dumps(j) + "\n")
print(a.exp, len(jobs), "jobs", {fam: sum(j["family"] == fam for j in jobs) for fam in ("S", "T")})
