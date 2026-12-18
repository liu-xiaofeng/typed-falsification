#!/usr/bin/env python3
"""Create the SX runner copies from the frozen XD runners (which already carry the Fig 1 AD branches unchanged).
Only change: the spec block of the job (job["spec_block"], written by sx_make_jobs.py from experiments/1_sequential_agent/intended_analysis/specs/specs.jsonl) is
appended to the hypothesis text that the agent receives; the result JSON also records the original hypothesis, the
spec key and the arm. Everything else (POPPER settings, GA prompt and limits, network guard, logging) is byte-identical.
usage: make_runner_copies.py   (overwrites experiments/1_sequential_agent/intended_analysis/scripts/popper_runner_sx.py and ga_runner_sx.py)"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
P3 = Path("")
OUT = P3 / "experiments/1_sequential_agent/intended_analysis/scripts"


def patch(src, dst, reps):
    s = src.read_text()
    for old, new in reps:
        assert s.count(old) == 1, (dst.name, old[:70])
        s = s.replace(old, new)
    dst.write_text(s)
    print("wrote", dst)


TAG = ("# [SX copy of experiments/1_sequential_agent/social_science_and_genetics/scripts/{0}, 2026-11-19] identical except: the job's spec block (gold typed record rendered at "
       "column level,\n# experiments/1_sequential_agent/intended_analysis/scripts/sx_spec.py) is appended to the hypothesis text; the result records arm, spec key and "
       "the original hypothesis.\n")

patch(P3 / "experiments/1_sequential_agent/social_science_and_genetics/scripts/popper_runner_xd.py", OUT / "popper_runner_sx.py", [
    ("# [XD copy of experiments/1_sequential_agent/imaging_test_beds/scripts/popper_runner.py, 2026-11-19]",
     TAG.format("popper_runner_xd.py") + "# [XD copy of experiments/1_sequential_agent/imaging_test_beds/scripts/popper_runner.py, 2026-11-19]"),
    ("    agent = SequentialFalsificationTest(llm=model, is_local=True, port=port, api_key=\"EMPTY\")",
     "    hypothesis_original = hypothesis\n"
     "    hypothesis = hypothesis + \"\\n\\n\" + job[\"spec_block\"]   # SX: the specification travels with the hypothesis\n"
     "    agent = SequentialFalsificationTest(llm=model, is_local=True, port=port, api_key=\"EMPTY\")"),
    ("    out = {**job, **meta, \"hypothesis\": hypothesis, \"domain\": domain, \"truth\": truth, \"model\": model,",
     "    out = {**job, **meta, \"arm\": \"SX-seq\", \"hypothesis\": hypothesis, \"hypothesis_original\": hypothesis_original,\n"
     "           \"domain\": domain, \"truth\": truth, \"model\": model,"),
])

patch(P3 / "experiments/1_sequential_agent/social_science_and_genetics/scripts/ga_runner_xd.py", OUT / "ga_runner_sx.py", [
    ("# [XD copy of experiments/2_other_agents_and_models/one_shot_agent/scripts/ga_runner.py, 2026-11-19]",
     TAG.format("ga_runner_xd.py") + "# [XD copy of experiments/2_other_agents_and_models/one_shot_agent/scripts/ga_runner.py, 2026-11-19]"),
    ("    loader, hypothesis, domain, truth, meta = load_task(job)\n",
     "    loader, hypothesis, domain, truth, meta = load_task(job)\n"
     "    hypothesis_original = hypothesis\n"
     "    hypothesis = hypothesis + \"\\n\\n\" + job[\"spec_block\"]   # SX: the specification travels with the hypothesis\n"),
    ("    out = {**job, **meta, \"arm\": \"GA\", \"hypothesis\": hypothesis, \"domain\": domain, \"truth\": truth,",
     "    out = {**job, **meta, \"arm\": \"SX-one\", \"hypothesis\": hypothesis, \"hypothesis_original\": hypothesis_original,\n"
     "           \"domain\": domain, \"truth\": truth,"),
])
