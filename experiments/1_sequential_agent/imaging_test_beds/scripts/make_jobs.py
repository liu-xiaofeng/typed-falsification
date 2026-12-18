#!/usr/bin/env python3
"""Write results/<exp>/jobs.jsonl.

  make_jobs.py calib  --exp calib_db_rc1 --relevance 1 --n-neg 40 --n-pos 20
  make_jobs.py adni   --exp adni_rc1 --relevance 1 --perms 1 2 3 4 5 [--design rotate|full]

DiscoveryBench order: POPPER's own examples (each hypothesis paired with a column-wise permuted copy of its data),
shuffled once with random.Random(1234) (scripts/discoverybench_order.json); negatives (permuted) come first.
ADNI design 'rotate': hypothesis i runs on null table perm[(i-1) % P] (one run per hypothesis);
'full': every hypothesis on every listed permutation (runs ordered so that each completed pass is balanced).
"""
from __future__ import annotations

import argparse
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["calib", "adni"])
    ap.add_argument("--exp", required=True)
    ap.add_argument("--relevance", type=int, default=1)
    ap.add_argument("--n-neg", type=int, default=40)
    ap.add_argument("--n-pos", type=int, default=0)
    ap.add_argument("--perms", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--design", default="full", choices=["rotate", "full"])
    ap.add_argument("--model", default="local-qwen3.8-27b")
    a = ap.parse_args()
    exp_dir = os.path.join(ROOT, "results", a.exp)
    os.makedirs(exp_dir, exist_ok=True)
    jobs = []

    def add(run_id, **kw):
        jobs.append({"run_id": run_id, "relevance": a.relevance, "model": a.model,
                     "out_json": os.path.join(exp_dir, f"{run_id}.json"),
                     "logdir": os.path.join(ROOT, "logs", a.exp, run_id), **kw})

    if a.task == "calib":
        order = json.load(open(os.path.join(ROOT, "scripts/discoverybench_order.json")))
        for k, i in enumerate(order["neg"][: a.n_neg]):
            add(f"db_neg{k:03d}_ex{i:03d}", task="discoverybench", db_index=i, hyp_id=f"db{i}", perm=0)
        for k, i in enumerate(order["pos"][: a.n_pos]):
            add(f"db_pos{k:03d}_ex{i:03d}", task="discoverybench", db_index=i, hyp_id=f"db{i}", perm=0)
    else:
        hyps = json.load(open(os.path.join(ROOT, "scripts/hypotheses_adni.json")))
        if a.design == "rotate":
            for n, h in enumerate(hyps):
                p = a.perms[n % len(a.perms)]
                add(f"{h['hyp_id']}_perm{p:02d}", task="adni", hyp_id=h["hyp_id"], perm=p)
        else:
            for r in range(len(a.perms)):  # pass r: hypothesis n on perm[(n + r) % P]
                for n, h in enumerate(hyps):
                    p = a.perms[(n + r) % len(a.perms)]
                    add(f"{h['hyp_id']}_perm{p:02d}", task="adni", hyp_id=h["hyp_id"], perm=p)
    with open(os.path.join(exp_dir, "jobs.jsonl"), "w") as f:
        for j in jobs:
            f.write(json.dumps(j) + "\n")
    print(f"{a.exp}: {len(jobs)} jobs -> {exp_dir}/jobs.jsonl")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
