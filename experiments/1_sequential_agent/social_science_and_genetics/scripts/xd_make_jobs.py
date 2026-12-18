#!/usr/bin/env python3
"""XD job lists for one model key, from the shared run lists experiments/1_sequential_agent/social_science_and_genetics/typed/results/jobs_{soc,gen}.jsonl (identical runs for
every arm and model):
  xd_<key>_os_<dom>   one-shot agent (runner 'oneshot' = experiments/1_sequential_agent/social_science_and_genetics/scripts/ga_runner_xd.py)
  xd_<key>_pp_<dom>   sequential agent (runner 'popper' = experiments/1_sequential_agent/social_science_and_genetics/scripts/popper_runner_xd.py; POPPER settings as Fig 1)
  xd_<key>_os_smoke   3 one-shot runs per domain (first run of P, F2 and T), infrastructure gate only
usage: xd_make_jobs.py <key> [--model NAME] [--only os|pp]     (local keys default to model name local-<key>)"""
import argparse
import json
from pathlib import Path

XD = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("key")
ap.add_argument("--model", default=None)
ap.add_argument("--only", choices=["os", "pp"], default=None)
a = ap.parse_args()
model = a.model or f"local-{a.key}"
smoke = []
for runner, tag in (("oneshot", "os"), ("popper", "pp")):
    if a.only and tag != a.only:
        continue
    for dom in ("soc", "gen"):
        exp = f"xd_{a.key}_{tag}_{dom}"
        d = XD / "results" / exp
        d.mkdir(parents=True, exist_ok=True)
        J = [json.loads(l) for l in open(XD / "typed/results" / f"jobs_{dom}.jsonl")]
        out = [{**j, "model": model, "runner": runner, "out_json": str(d / f"{j['run_id']}.json"),
                "logdir": str(XD / "logs" / exp / j["run_id"])} for j in J]
        (d / "jobs.jsonl").write_text("".join(json.dumps(j) + "\n" for j in out))
        print(exp, len(out))
        if runner == "oneshot":   # smoke: the first run of families P, F2 and T in each domain
            fam = {t["tpl_id"]: t["family"] for t in json.load(open(XD / dom / "scripts" / f"hypotheses_{dom}.json"))}
            seen = set()
            for o in out:
                f = fam[o["tpl_id"]]
                if f in ("P", "F2", "T") and f not in seen:
                    seen.add(f)
                    smoke.append(o)
if smoke:
    d = XD / "results" / f"xd_{a.key}_os_smoke"
    d.mkdir(parents=True, exist_ok=True)
    smoke = [{**j, "out_json": str(d / f"{j['run_id']}.json"), "logdir": str(XD / "logs" / d.name / j["run_id"])} for j in smoke]
    (d / "jobs.jsonl").write_text("".join(json.dumps(j) + "\n" for j in smoke))
    print(d.name, len(smoke))
