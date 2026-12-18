#!/usr/bin/env python3
"""EXPLORATORY (not pre-registered): list q38 A1 failures on T claims (public text + model output on public text; no
data). usage: explore_L2_errors.py <exp> -> stdout"""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import lit_gold as lg  # noqa: E402
from typed_core import compile_record  # noqa: E402

exp = sys.argv[1]
C = [json.loads(l) for s in ("test", "enriched") for l in open(ROOT / f"lit/claims_{s}.jsonl")]
for c in C:
    if c["class"] != "T":
        continue
    r = json.load(open(ROOT / "runs" / exp / f"{c['claim_id']}.json"))
    v = "untypable" if r["status"] != "ok" else lg.match(compile_record(r["record"], r["arm"], lg.COLUMNS), c)
    if v in ("exact", "adjust_superset", "unnamed_ok"):
        continue
    def short(g):
        s = json.dumps(g, separators=(",", ":"))
        return s.replace('"type":', "").replace('"column":', "").replace('"direction":', "d:")
    print(f"### {c['claim_id']} [{v}] flags={c['flags']}")
    print(f"  claim: {c['claim']}")
    print(f"  gold : {short(c['gold'][0])}" + (f"  (+{len(c['gold']) - 1} alt)" if len(c["gold"]) > 1 else ""))
    if r["status"] == "ok":
        print(f"  typed: {short(r['record'])}")
    else:
        print(f"  typed: {r['status']}: {((r.get('record') or {}).get('reason') or r.get('error') or '')[:220]}")
