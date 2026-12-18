#!/usr/bin/env python3
"""experiments/2_other_agents_and_models/agent_frameworks job lists = the Fig 1 Qwen3.8 job lists (experiments/1_sequential_agent/imaging_test_beds/results/<src>/jobs.jsonl, read only; the same run_ids,
datasets, hypotheses and wording as POPPER and the one-shot arm), one list per framework and experiment.
usage: af_make_jobs.py [--smoke]   (smoke: first run of each list; E3 smoke = first false-localization run)"""
import json, sys
from pathlib import Path
AF = Path(__file__).resolve().parents[1]
G2 = AF.parents[2] / "experiments/1_sequential_agent/imaging_test_beds/results"
SRC = {"adni_rc1_q38": "e1", "e2_q38": "e2", "e3_q38": "e3", "xd:soc": "soc", "xd:gen": "gen"}   # 12-16: + social science, genetics (public data)
FW = ("biodsa_react", "metagpt_di")
smoke = "--smoke" in sys.argv
for fw in FW:
    for src, tag in SRC.items():
        exp = f"{fw}_{tag}" + ("_smoke" if smoke else "")
        d = AF / "results" / exp; d.mkdir(parents=True, exist_ok=True)
        J = [json.loads(l) for l in open(G2 / src / "jobs.jsonl")] if not src.startswith("xd:") else \
            [json.loads(l) for l in open(AF.parents[2] / "experiments/1_sequential_agent/social_science_and_genetics/typed/results" / f"jobs_{src[3:]}.jsonl")]
        if smoke:
            J = J[:1] if tag != "e3" else [j for j in J if j.get("family") == "T"][:1]
        with open(d / "jobs.jsonl", "w") as f:
            for j in J:
                f.write(json.dumps({**j, "framework": fw, "src_exp": src, "model": "local-qwen3.8-27b",
                                    "out_json": str(d / f"{j['run_id']}.json"), "logdir": str(AF / "logs" / exp / j["run_id"])}) + "\n")
        print(exp, len(J))
