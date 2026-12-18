#!/usr/bin/env python3
"""experiments/2_other_agents_and_models/agent_frameworks (S2): export one Fig 1 task for a third-party agent framework.
Loads the task exactly as the one-shot arm does (experiments/2_other_agents_and_models/one_shot_agent/scripts/ga_runner.load_task: POPPER's DiscoveryBenchDataLoader,
same hypothesis text, tables and data description) and writes, into a node-local run directory:
  tables/<name>.csv   one CSV per table (the DataFrame names used by POPPER and the one-shot agent, without 'df_')
  task.json           hypothesis, domain, data description, truth and run metadata
The run directory lives in node-local scratch and is deleted by the batch driver after the run (individual-level data
are not copied into the project tree). Loopback-only network guard as in ga_runner.
usage: export_task.py --job '<json>' --out DIR"""
import argparse
import json
import os
import sys

FIG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(FIG))), "experiments/2_other_agents_and_models/one_shot_agent", "scripts"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(FIG))), "experiments/1_sequential_agent/social_science_and_genetics", "scripts"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(FIG))), "experiments/1_sequential_agent/health_survey", "scripts"))   # 12-17: NHANES (task nh), experiments/1_sequential_agent/health_survey/scripts/ga_runner_nh.py
# Alzheimer's imaging tasks: the one-shot arm's loader (experiments/2_other_agents_and_models/one_shot_agent); social science and genetics (task xd_soc / xd_gen): the
# XD copy of the same loader (experiments/1_sequential_agent/social_science_and_genetics/scripts/ga_runner_xd.py), as the one-shot and sequential runs of those fields.


def load_syn(job):
    """12-17: SYNTHETIC counterparts of the Alzheimer's imaging tasks, loaded exactly as experiments/1_sequential_agent/frontier_models/scripts/fx_popper_runner.py
    (the frontier-model arm of Fig 1), with its DUA path guard: the dataset must lie under experiments/1_sequential_agent/frontier_models/data."""
    P3 = os.path.dirname(os.path.dirname(os.path.dirname(FIG)))
    ROOT, FX = os.path.join(P3, "experiments/1_sequential_agent/imaging_test_beds"), os.path.join(P3, "experiments/1_sequential_agent/frontier_models")
    sys.path.insert(0, os.path.join(ROOT, "POPPER"))
    from popper.utils import DiscoveryBenchDataLoader
    if job["task"] in ("e2syn", "e3syn"):
        sub = {"e2syn": (os.path.join(ROOT, "scripts/e2/hypotheses_e2.json"), os.path.join(FX, "data/plasmode_E2syn")),
               "e3syn": (os.path.join(FX, "scripts/hypotheses_e3syn.json"), os.path.join(FX, "data/plasmode_E3syn"))}[job["task"]]
        h = {t["tpl_id"]: t for t in json.load(open(sub[0]))}[job["tpl_id"]]
        pdir = os.path.join(sub[1], job["dataset"])
        hypothesis_key, truth = job["wording"], bool(h["truth"])
        meta = {"family": h["family"], "world": h["world"], "seed": job["seed"], "wording": job["wording"],
                "tpl_id": h["tpl_id"], "primary": h["primary"], "kind": h["family"]}
        if job["task"] == "e3syn":
            meta.update(f=h["f"], target=h["target"], tracer=h["tracer"], dataset=job["dataset"])
    else:
        h = next(x for x in json.load(open(os.path.join(ROOT, "scripts/hypotheses_adni.json"))) if x["hyp_id"] == job["hyp_id"])
        pdir = os.path.join(FX, "data/null_tables_syn", f"perm_{job['perm']:02d}")
        hypothesis_key, truth = "hypothesis", False
        meta = {"kind": h["kind"], "perm": job["perm"]}
    assert os.path.realpath(pdir).startswith(os.path.join(os.path.realpath(FX), "data") + os.sep), pdir
    md = json.load(open(os.path.join(pdir, "metadata.json")))
    return DiscoveryBenchDataLoader(pdir, md), h[hypothesis_key], md["domain"], truth, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    job = json.loads(a.job)
    if str(job.get("task", "")).startswith("xd_"):
        import ga_runner_xd as G  # noqa: E402  (also installs the loopback-only network guard)
    elif job.get("task") == "nh":
        import ga_runner_nh as G  # noqa: E402  (NHANES one-shot arm's loader; same guard)
    elif job.get("task") in ("e2syn", "e3syn", "nullsyn"):
        import ga_runner as G  # noqa: E402  (network guard only; the loader below is experiments/1_sequential_agent/frontier_models/scripts/fx_popper_runner.py's)
        G.load_task = load_syn
    else:
        import ga_runner as G  # noqa: E402
    loader, hypothesis, domain, truth, meta = G.load_task(job)
    os.makedirs(os.path.join(a.out, "tables"), exist_ok=True)
    names = {}
    for k, df in loader.table_dict.items():
        n = k[3:] if k.startswith("df_") else k
        df.to_csv(os.path.join(a.out, "tables", f"{n}.csv"), index=False)
        names[k] = f"{n}.csv"
    json.dump({"run_id": job["run_id"], "hypothesis": hypothesis, "domain": domain, "truth": truth, "meta": meta,
               "tables": names, "data_desc": loader.data_desc}, open(os.path.join(a.out, "task.json"), "w"), default=str)


if __name__ == "__main__":
    main()
