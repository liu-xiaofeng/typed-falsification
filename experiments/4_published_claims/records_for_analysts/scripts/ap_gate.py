#!/usr/bin/env python3
"""Smoke gate for ap_worker.sbatch: every smoke run has a result, none ended in a runner exception (traceback / wall-clock
limit), and at least one final answer was parsed. Prints aggregates only; exit 0 = pass."""
import json, os, sys
from pathlib import Path
AP = Path(__file__).resolve().parents[1]
R, missing = [], 0
for e in sys.argv[1:]:
    for l in open(AP / "results" / e / "jobs.jsonl"):
        j = json.loads(l)
        if os.path.exists(j["out_json"]):
            R.append(json.load(open(j["out_json"])))
        else:
            missing += 1
exc = sum(1 for r in R if r.get("error") and ("Traceback" in r["error"] or "wall-clock" in r["error"]))
parsed = sum(1 for r in R if r.get("parsed"))
print(f"smoke gate: {len(R)} results, {missing} missing, {exc} runner exceptions, {parsed} parsed, "
      f"tool calls {[r.get('n_tool_calls') for r in R]}")
sys.exit(0 if (missing == 0 and exc == 0 and parsed >= 1) else 1)
