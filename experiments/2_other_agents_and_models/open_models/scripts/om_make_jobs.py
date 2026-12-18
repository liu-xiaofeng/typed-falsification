#!/usr/bin/env python3
"""OM job lists for one model key: the Fig 1 Qwen3.8 job lists (same run_ids, datasets, claim templates and wording; read only from
experiments/1_sequential_agent/imaging_test_beds/results/<exp>/jobs.jsonl) for the one-shot agent (runner 'oneshot') and the sequential agent (runner 'popper').
  om_<key>_os_{e1,e2,e3}  one-shot agent      om_<key>_pp_{e1,e2,e3}  sequential agent (POPPER settings exactly as Fig 1)
  om_<key>_os_smoke       3 runs (h01_perm01, e2t001_s1, e3t031_s1), infrastructure gate only
usage: om_make_jobs.py <key> [tool_parser]"""
import json
import sys
from pathlib import Path

OM = Path(__file__).resolve().parents[1]
G2 = OM.parents[2] / "experiments/1_sequential_agent/imaging_test_beds/results"
SRC = {"e1": "adni_rc1_q38", "e2": "e2_q38", "e3": "e3_q38"}
key = sys.argv[1]
parser = sys.argv[2] if len(sys.argv) > 2 else None
smoke = []
for runner, tag in (("oneshot", "os"), ("popper", "pp")):
    for bed, src in SRC.items():
        exp = f"om_{key}_{tag}_{bed}"
        d = OM / "results" / exp
        d.mkdir(parents=True, exist_ok=True)
        J = [json.loads(l) for l in open(G2 / src / "jobs.jsonl")]
        out = [{**j, "model": f"local-{key}", "runner": runner, "src_exp": src, "tool_parser": parser,
                "out_json": str(d / f"{j['run_id']}.json"), "logdir": str(OM / "logs" / exp / j["run_id"])} for j in J]
        (d / "jobs.jsonl").write_text("".join(json.dumps(j) + "\n" for j in out))
        print(exp, len(out))
        if runner == "oneshot":
            smoke += [o for o in out if o["run_id"] in ("h01_perm01", "e2t001_s1", "e3t031_s1")]
d = OM / "results" / f"om_{key}_os_smoke"
d.mkdir(parents=True, exist_ok=True)
smoke = [{**j, "out_json": str(d / f"{j['run_id']}.json"), "logdir": str(OM / "logs" / d.name / j["run_id"])} for j in smoke]
(d / "jobs.jsonl").write_text("".join(json.dumps(j) + "\n" for j in smoke))
print(d.name, len(smoke))
