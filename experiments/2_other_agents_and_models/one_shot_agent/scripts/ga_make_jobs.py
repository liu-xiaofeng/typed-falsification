#!/usr/bin/env python3
"""GA job lists = the Fig 1 Qwen3.8 POPPER job lists with the same run_ids, datasets, hypotheses and wording (read from
experiments/1_sequential_agent/imaging_test_beds/results/<exp>/jobs.jsonl, read only); only out_json / logdir point to experiments/2_other_agents_and_models/one_shot_agent.
  adni_rc1_q38 -> ga_q38_e1 (permutation nulls, 250), e2_q38 -> ga_q38_e2 (structured nulls, 352), e3_q38 -> ga_q38_e3 (PET spike-in, 276)
usage: ga_make_jobs.py [--set q38|w30|e3b] [--smoke]   (smoke: first run of each list)"""
import json
import sys
from pathlib import Path

GA = Path(__file__).resolve().parents[1]
G2 = GA.parents[2] / "experiments/1_sequential_agent/imaging_test_beds/results"
SETS = {"q38": ({"adni_rc1_q38": "ga_q38_e1", "e2_q38": "ga_q38_e2", "e3_q38": "ga_q38_e3"}, "local-qwen3.8-27b", "ga_smoke"),
        # GA-B (2026-11-18): weak model on its own Fig 1 runs; and Qwen3.8 on the outcome-re-coded E3b runs
        "w30": ({"adni_rc1_w30": "ga_w30_e1", "e2_w30": "ga_w30_e2", "e3_w30": "ga_w30_e3"}, "local-qwen3-30b-a3b-instruct-2507", "ga_w30_smoke"),
        "e3b": ({"e3b_q38": "ga_q38_e3b"}, "local-qwen3.8-27b", None)}
SET = sys.argv[sys.argv.index("--set") + 1] if "--set" in sys.argv else "q38"
MAP, MODEL, SMOKE_EXP = SETS[SET]
smoke = "--smoke" in sys.argv
rows = []
for src, dst in MAP.items():
    exp = SMOKE_EXP if smoke else dst
    d = GA / "results" / exp
    d.mkdir(parents=True, exist_ok=True)
    J = [json.loads(l) for l in open(G2 / src / "jobs.jsonl")]
    if smoke:
        J = J[:1] if not src.startswith("e3_") else [j for j in J if j.get("family") == "T"][:1]
    out = [{**j, "model": MODEL, "src_exp": src, "out_json": str(d / f"{j['run_id']}.json"),
            "logdir": str(GA / "logs" / exp / j["run_id"])} for j in J]
    rows += out
    if not smoke:
        (d / "jobs.jsonl").write_text("".join(json.dumps(j) + "\n" for j in out))
        print(dst, len(out))
if smoke:
    (GA / "results" / SMOKE_EXP / "jobs.jsonl").write_text("".join(json.dumps(j) + "\n" for j in rows))
    print(SMOKE_EXP, len(rows), [r["run_id"] for r in rows])
