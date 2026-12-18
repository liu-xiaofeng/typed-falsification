#!/usr/bin/env python3
"""[NH copy of experiments/1_sequential_agent/social_science_and_genetics/scripts/xd_make_jobs.py, 2026-11-19: one domain (experiments/1_sequential_agent/health_survey/typed/results/jobs_nh.jsonl).]
NH job lists for one model key, from the shared run list experiments/1_sequential_agent/health_survey/typed/results/jobs_nh.jsonl (identical runs for every arm
and model):
  nh_<key>_os         one-shot agent (runner 'oneshot' = experiments/1_sequential_agent/health_survey/scripts/ga_runner_nh.py)
  nh_<key>_pp         sequential agent (runner 'popper' = experiments/1_sequential_agent/health_survey/scripts/popper_runner_nh.py; POPPER settings as Fig 1)
  nh_<key>_os_smoke   3 one-shot runs (first run of P, F2 and T), infrastructure gate only
  nh_<key>_pp_smoke   3 sequential runs (same runs), infrastructure check only (results are copied nowhere)
usage: nh_make_jobs.py <key> [--model NAME] [--only os|pp]     (local keys default to model name local-<key>)"""
import argparse
import json
from pathlib import Path

NH = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("key")
ap.add_argument("--model", default=None)
ap.add_argument("--only", choices=["os", "pp"], default=None)
a = ap.parse_args()
model = a.model or f"local-{a.key}"
fam = {t["tpl_id"]: t["family"] for t in json.load(open(NH / "scripts" / "hypotheses_nh.json"))}
J = [json.loads(l) for l in open(NH / "typed/results" / "jobs_nh.jsonl")]
for runner, tag in (("oneshot", "os"), ("popper", "pp")):
    if a.only and tag != a.only:
        continue
    exp = f"nh_{a.key}_{tag}"
    d = NH / "results" / exp
    d.mkdir(parents=True, exist_ok=True)
    out = [{**j, "model": model, "runner": runner, "out_json": str(d / f"{j['run_id']}.json"),
            "logdir": str(NH / "logs" / exp / j["run_id"])} for j in J]
    (d / "jobs.jsonl").write_text("".join(json.dumps(j) + "\n" for j in out))
    print(exp, len(out))
    seen, smoke = set(), []          # smoke: the first run of families P, F2 and T
    for o in out:
        f = fam[o["tpl_id"]]
        if f in ("P", "F2", "T") and f not in seen:
            seen.add(f)
            smoke.append(o)
    ds = NH / "results" / f"{exp}_smoke"
    ds.mkdir(parents=True, exist_ok=True)
    smoke = [{**j, "out_json": str(ds / f"{j['run_id']}.json"), "logdir": str(NH / "logs" / ds.name / j["run_id"])} for j in smoke]
    (ds / "jobs.jsonl").write_text("".join(json.dumps(j) + "\n" for j in smoke))
    print(ds.name, len(smoke))
