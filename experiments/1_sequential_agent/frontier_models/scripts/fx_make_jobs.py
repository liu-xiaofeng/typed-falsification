#!/usr/bin/env python3
"""FX POPPER job lists (same ordering logic as experiments/1_sequential_agent/imaging_test_beds/scripts/e2/make_jobs_e2.py; synthetic tasks only).
usage: fx_make_jobs.py --exp NAME --task e2syn|nullsyn --model Gemini 4 [--smoke] [--tpl id1,id2] [--max-seeds K]
  --smoke   one false primary template of F2 and of F3, first seed each (cost / latency probe)"""
import argparse
import json
import os

FX = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(FX))), "experiments/1_sequential_agent/imaging_test_beds")
ap = argparse.ArgumentParser()
ap.add_argument("--exp", required=True)
ap.add_argument("--task", required=True, choices=["e2syn", "nullsyn"])
ap.add_argument("--model", required=True)
ap.add_argument("--relevance", type=int, default=1)
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--tpl", default="")
ap.add_argument("--max-seeds", type=int, default=0)
a = ap.parse_args()
exp_dir = os.path.join(FX, "results", a.exp)
os.makedirs(exp_dir, exist_ok=True)
jobs = []
if a.task == "e2syn":
    T = json.load(open(os.path.join(G, "scripts/e2/hypotheses_e2.json")))
    if a.smoke:
        T = [next(t for t in T if t["family"] == f and not t["truth"] and t["primary"]) for f in ("F2", "F3")]
        T = [{**t, "seeds": t["seeds"][:1]} for t in T]
    if a.tpl:
        keep = set(a.tpl.split(","))
        T = [t for t in T if t["tpl_id"] in keep]
    if a.max_seeds:
        T = [{**t, "seeds": t["seeds"][:a.max_seeds]} for t in T]
    for k in range(max(len(t["seeds"]) for t in T)):
        for t in T:
            if k >= len(t["seeds"]):
                continue
            s = t["seeds"][k]
            rid = f"{t['tpl_id']}_s{s}"
            jobs.append({"run_id": rid, "relevance": a.relevance, "model": a.model, "task": "e2syn", "tpl_id": t["tpl_id"],
                         "hyp_id": t["tpl_id"], "dataset": f"{t['world']}_s{s}", "seed": s, "perm": s,
                         "wording": t["wording_by_seed"][str(s)], "pass_idx": k,
                         "out_json": os.path.join(exp_dir, rid + ".json"), "logdir": os.path.join(FX, "logs", a.exp, rid)})
else:
    raise SystemExit("nullsyn job lists are written after the smoke test (design in the FX preregistration)")
with open(os.path.join(exp_dir, "jobs.jsonl"), "w") as f:
    for j in jobs:
        f.write(json.dumps(j) + "\n")
print(a.exp, len(jobs), "jobs:", [j["run_id"] for j in jobs][:10])
