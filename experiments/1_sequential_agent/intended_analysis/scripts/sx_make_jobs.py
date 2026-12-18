#!/usr/bin/env python3
"""SX job lists (prespecified_SX): the SAME runs as the no-spec arms, each carrying its spec block.
  sx_q38_seq_<s>  sequential agent (POPPER, settings as Fig 1)  runner popper_sx  = experiments/1_sequential_agent/intended_analysis/scripts/popper_runner_sx.py
  sx_q38_one_<s>  one-shot generic agent (GA prompt / limits)   runner oneshot_sx = experiments/1_sequential_agent/intended_analysis/scripts/ga_runner_sx.py
  settings s: soc, gen (experiments/1_sequential_agent/social_science_and_genetics/typed/results/jobs_<dom>.jsonl), e1, e2, e3 (AD Fig 1 runs = experiments/2_other_agents_and_models/one_shot_agent/results/ga_q38_<e>/jobs.jsonl)
  sx_q38_{seq,one}_smoke: 3 XD runs each (first soc F1 false primary, first gen T false, first soc P) - infrastructure only.
Spec blocks from experiments/1_sequential_agent/intended_analysis/specs/specs.jsonl (sx_build_specs.py). usage: sx_make_jobs.py"""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
P3 = Path("")
SX = P3 / "experiments/1_sequential_agent/intended_analysis"
MODEL = "local-qwen3.8-27b"
SPEC = {(r["setting"], r["run_id"]): r for r in map(json.loads, open(SX / "specs/specs.jsonl"))}
DROP = ("out_json", "logdir", "model", "runner", "port")


def source(s):
    if s in ("soc", "gen"):
        return [json.loads(l) for l in open(P3 / "experiments/1_sequential_agent/social_science_and_genetics/typed/results" / f"jobs_{s}.jsonl")], s
    return [json.loads(l) for l in open(P3 / "experiments/2_other_agents_and_models/one_shot_agent/results" / f"ga_q38_{s}/jobs.jsonl")], "ad"


def main():
    units = {u["run_id"]: u for u in map(json.loads, open(P3 / "experiments/1_sequential_agent/social_science_and_genetics/typed/units/units.jsonl"))}
    lists = {}
    for arm, runner in (("seq", "popper_sx"), ("one", "oneshot_sx")):
        for s in ("soc", "gen", "e1", "e2", "e3"):
            J, setting = source(s)
            exp = f"sx_q38_{arm}_{s}"
            d = SX / "results" / exp
            d.mkdir(parents=True, exist_ok=True)
            out = []
            for j in J:
                sp = SPEC[(setting, j["run_id"])]
                out.append({**{k: v for k, v in j.items() if k not in DROP}, "model": MODEL, "runner": runner, "arm": f"SX-{arm}",
                            "setting": s, "spec_key": sp["spec_key"], "spec_block": sp["block"],
                            "out_json": str(d / f"{j['run_id']}.json"), "logdir": str(SX / "logs" / exp / j["run_id"])})
            (d / "jobs.jsonl").write_text("".join(json.dumps(x) + "\n" for x in out))
            lists[exp] = out
            print(exp, len(out))
        smoke, seen = [], set()
        for s, fam_ok in (("soc", lambda u: u["family"] == "F1" and not u["truth"] and u["primary"]),
                          ("gen", lambda u: u["family"] == "T" and not u["truth"]),
                          ("soc", lambda u: u["family"] == "P")):
            for j in lists[f"sx_q38_{arm}_{s}"]:
                u = units[j["run_id"]]
                if fam_ok(u) and j["run_id"] not in seen:
                    seen.add(j["run_id"])
                    smoke.append(j)
                    break
        d = SX / "results" / f"sx_q38_{arm}_smoke"
        d.mkdir(parents=True, exist_ok=True)
        smoke = [{**j, "out_json": str(d / f"{j['run_id']}.json"), "logdir": str(SX / "logs" / d.name / j["run_id"])} for j in smoke]
        (d / "jobs.jsonl").write_text("".join(json.dumps(x) + "\n" for x in smoke))
        print(d.name, len(smoke), [j["run_id"] for j in smoke])


if __name__ == "__main__":
    main()
