#!/usr/bin/env python3
"""experiments/4_published_claims/records_for_analysts (A+) job lists: results/ap_<condition>_<model key>/jobs.jsonl, one job per claim (80 units).
usage: ap_make_jobs.py <condition A|B|C> [model keys ...]   (default: the six analysts of PLAN.md); '--smoke' adds 2-claim lists."""
import json, sys
from pathlib import Path
AP = Path(__file__).resolve().parents[1]
KEYS = ["q38", "q4_35b", "gemma4", "g4_26b", "g4_e4b", "glimmer"]
args = [a for a in sys.argv[1:] if a != "--smoke"]
cond, keys = args[0], (args[1:] or KEYS)
units = [json.loads(l) for l in open(AP / "units/ap_units.jsonl")]
for key in keys:
    for exp, us in ([(f"ap_{cond}_{key}", units)] + ([(f"ap_{cond}_{key}_smoke", units[:2])] if "--smoke" in sys.argv else [])):
        d = AP / "results" / exp
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "jobs.jsonl", "w") as f:
            for u in us:
                f.write(json.dumps({"exp": exp, "claim_id": u["claim_id"], "condition": cond, "model_key": key,
                                    "model": f"local-{key}", "out_json": str(d / f"{u['claim_id']}.json"),
                                    "logdir": str(AP / "logs" / exp / u["claim_id"])}) + "\n")
        print(exp, len(us))
