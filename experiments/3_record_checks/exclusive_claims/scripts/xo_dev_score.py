#!/usr/bin/env python3
"""XO prompt development: score the typing of the development sentences (experiments/3_record_checks/exclusive_claims/dev/dev_units.jsonl; made-up cardiovascular
dictionary, no data, no test-bed claim) for one prompt version. A sentence is typed as intended if the canonical key of its
record is one of the keys of its intended records. usage: xo_dev_score.py <exp, e.g. dev_A1x_v1>"""
import json
import sys
from pathlib import Path

XO = Path(__file__).resolve().parents[1]
U = [json.loads(l) for l in open(XO / "dev/dev_units.jsonl")]
exp = sys.argv[1]
ok = 0
for u in U:
    f = XO / "typed/runs" / exp / f"{u['unit_id']}.json"
    if not f.exists():
        print(u["unit_id"], "MISSING")
        continue
    r = json.load(open(f))
    hit = r["status"] == "ok" and r["spec_key"] in u["gold_keys"]
    ok += hit
    rec = r["record"] if isinstance(r["record"], dict) else {}
    print(f"{u['unit_id']}  intended {u['gold'][0]['type']:13s} typed {str(rec.get('type')):24s} status {r['status']:9s} "
          f"attempts {r['n_attempts']}  {'OK' if hit else 'DIFFERENT: ' + json.dumps(rec)[:260]}")
print(f"{exp}: {ok} of {len(U)} development sentences typed as intended")
