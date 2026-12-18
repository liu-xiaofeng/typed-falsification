#!/usr/bin/env python3
"""[NH copy of experiments/1_sequential_agent/social_science_and_genetics/typed/scripts/xd_build_units.py, 2026-11-19: one domain "nh" = NHANES test bed
experiments/1_sequential_agent/health_survey; templates experiments/1_sequential_agent/health_survey/scripts/hypotheses_nh.json, datasets experiments/1_sequential_agent/health_survey/data/<ds>, gate p experiments/1_sequential_agent/health_survey/results/gate_runs.csv,
task "nh"; otherwise unchanged.]
XD typed-claims units and the shared job lists of all agent arms (XD plan, experiments/1_sequential_agent/social_science_and_genetics/PLAN_XD_domains_20261119.md).

One unit per run of each XD domain (soc = NLSY79, gen = 1000 Genomes): every template x seed of
experiments/1_sequential_agent/social_science_and_genetics/<dom>/scripts/hypotheses_<dom>.json. The claim text is exactly what the agent runners show
(template[wording_by_seed[seed]]); the dataset is template["dataset_by_seed"][seed]. Gold records = template["gold"]
(A1 grammar), compiled with the domain's own typed_core copy (soc: experiments/1_sequential_agent/social_science_and_genetics/soc/scripts/typed_core.py,
gen: experiments/1_sequential_agent/social_science_and_genetics/gen/scripts/typed_core_gen.py); every gold record must compile.

run_id = f"{tpl_id}_s{seed}" (deterministic); unit_id = f"{dom}_{run_id}".
Also writes results/jobs_<dom>.jsonl: the base job list for the POPPER / one-shot runners
(experiments/1_sequential_agent/social_science_and_genetics/scripts/popper_runner_xd.py, ga_runner_xd.py read task, tpl_id, dataset, wording, seed), so every arm sees the
same runs. Per-model fields (out_json, logdir, model, port, runner) are added by the job maker of each arm.
The oracle p of every run is copied from the domain's gate file (soc: results/gate_runs.csv; gen:
results/gen_gate_production.csv) for the dry test. Reads templates / metadata / gate CSVs only; prints counts only.
usage: xd_build_units.py
"""
import hashlib
import importlib.util
import json
from collections import Counter
from pathlib import Path

import pandas as pd

TY = Path(__file__).resolve().parents[1]          # experiments/1_sequential_agent/health_survey/typed
XD = TY.parent                                     # experiments/1_sequential_agent/health_survey
CORES = {"nh": XD / "scripts/typed_core_nh.py"}             # NH copy: one domain (experiments/1_sequential_agent/health_survey)
GATES = {"nh": XD / "results/gate_runs.csv"}
META_KEYS = ("family", "world", "truth", "primary", "f", "ftag", "r2", "target", "wave", "locus", "neighbour", "remote",
             "a", "b", "m", "kind", "wording_kind", "ld_r2")


def load_core(dom):
    spec = importlib.util.spec_from_file_location(f"typed_core_{dom}", CORES[dom])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    all_units = []
    for dom in ("nh",):
        core = load_core(dom)
        T = json.load(open(XD / "scripts" / f"hypotheses_{dom}.json"))
        gate = pd.read_csv(GATES[dom])
        gate_p = {(r.tpl_id, int(r.seed)): float(r.p_oracle) for r in gate.itertuples()}
        units, jobs, dict_ids = [], [], {}
        for t in T:
            for s in t["seeds"]:
                ds_name = t["dataset_by_seed"][str(s)]
                wording = t["wording_by_seed"][str(s)]
                ds = XD / "data" / ds_name
                cols = core.dictionary_columns(ds)
                mh = hashlib.sha256(open(ds / "metadata.json", "rb").read()).hexdigest()[:12]
                dict_ids.setdefault(mh, ds_name)
                gold = t["gold"] if isinstance(t["gold"], list) else [t["gold"]]
                keys = [core.spec_key(core.compile_record(g, "A1", cols)) for g in gold]
                run_id = f"{t['tpl_id']}_s{s}"
                u = dict(unit_id=f"{dom}_{run_id}", dom=dom, run_id=run_id, tpl_id=t["tpl_id"], seed=int(s),
                         wording=wording, claim=t[wording], dataset=f"data/{ds_name}", dataset_name=ds_name,
                         dict_id=mh, gold=gold, gold_keys=keys, p_oracle=gate_p.get((t["tpl_id"], int(s))))
                for k in META_KEYS:
                    if k in t:
                        u[k] = t[k]
                units.append(u)
                jobs.append(dict(run_id=run_id, task=dom, tpl_id=t["tpl_id"], hyp_id=t["tpl_id"], dataset=ds_name,
                                 seed=int(s), wording=wording, relevance=1))
        miss = [u["unit_id"] for u in units if u["p_oracle"] is None]
        assert not miss, f"{dom}: {len(miss)} units without a gate p (e.g. {miss[:3]})"
        assert len({u["unit_id"] for u in units}) == len(units), f"{dom}: duplicate unit ids"
        with open(TY / "results" / f"jobs_{dom}.jsonl", "w") as fh:
            for j in jobs:
                fh.write(json.dumps(j) + "\n")
        fam = Counter(u["family"] for u in units)
        fam_truth = Counter((u["family"], "true" if u["truth"] else "false") for u in units)
        print(f"== {dom}: {len(units)} units / jobs; by family {dict(sorted(fam.items()))}")
        print("   by family x truth:", dict(sorted(fam_truth.items())))
        print("   wording:", dict(Counter(u["wording"] for u in units)), "; primary:", dict(Counter(bool(u.get("primary")) for u in units)))
        print("   dictionaries (metadata hashes):", len(dict_ids),
              "; unique typing inputs (claim x dictionary):", len({(u["claim"], u["dict_id"]) for u in units}))
        print("   gold types:", dict(Counter(u["gold"][0]["type"] for u in units)),
              "; units with >1 gold alternative:", sum(len(u["gold"]) > 1 for u in units))
        all_units += units
    with open(TY / "units" / "units.jsonl", "w") as fh:
        for u in all_units:
            fh.write(json.dumps(u) + "\n")
    print(f"total units: {len(all_units)} -> {TY / 'units/units.jsonl'}; job lists -> {TY / 'results'}/jobs_<dom>.jsonl")


if __name__ == "__main__":
    main()
