#!/usr/bin/env python3
"""FR job lists (prespecified_FR): the SAME runs as the Fig 1 / XD / SX arms (run_ids, datasets, claim wording, spec blocks
read from experiments/1_sequential_agent/intended_analysis/results/sx_q38_one_<s>/jobs.jsonl, read only; these lists are the Fig 1 and XD lists plus the spec block).
  exp name fr_<model>_<arm>_<s>:  model fisher14 | coder14;  arm c (claim only) | s (claim + specification);
  s = e1 (AD permutation nulls, 250), e2 (AD structured nulls, 352), e3 (AD PET spike-ins, 276), soc (388), gen (404).
  fr_<model>_smoke: 3 runs x 2 arms (infrastructure only).
usage: fr_make_jobs.py"""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
P3 = Path("")
FR, SX = P3 / "experiments/2_other_agents_and_models/trained_agent", P3 / "experiments/1_sequential_agent/intended_analysis"
W = Path("<WEIGHTS>")
MODELS = {m["key"]: m for m in json.load(open(FR / "provenance/models_selected.json"))}
KEEP = ("run_id", "task", "tpl_id", "hyp_id", "dataset", "seed", "perm", "wording", "pass_idx", "relevance", "setting", "spec_key", "spec_block")
SMOKE = [("e2", "e2t001_s1"), ("e3", None), ("soc", "soc_p001_s1")]      # e3: first T-family run (as the GA smoke)


def main():
    T3 = {t["tpl_id"]: t for t in json.load(open(P3 / "experiments/1_sequential_agent/imaging_test_beds/scripts/e3/hypotheses_e3.json"))}
    for key, m in MODELS.items():
        path = W / m["repo"].split("/")[-1]
        assert (path / "DONE").exists() and (path / "REVISION.txt").read_text().strip() == m["revision"], f"weights of {key} not at the pinned revision"
        smoke = []
        for arm in ("c", "s"):
            for s in ("e1", "e2", "e3", "soc", "gen"):
                J = [json.loads(l) for l in open(SX / "results" / f"sx_q38_one_{s}/jobs.jsonl")]
                exp = f"fr_{key}_{arm}_{s}"
                d = FR / "results" / exp
                d.mkdir(parents=True, exist_ok=True)
                out = [{**{k: j[k] for k in KEEP if k in j}, "arm": arm.upper(), "model_key": key, "model": f"local-{key}",
                        "model_path": str(path), "model_revision": m["revision"], "exp": exp,
                        "out_json": str(d / f"{j['run_id']}.json"), "logdir": str(FR / "logs" / exp / j["run_id"])} for j in J]
                if arm == "c":
                    out = [{k: v for k, v in j.items() if k != "spec_block"} for j in out]      # the claim-only arm never sees the block
                (d / "jobs.jsonl").write_text("".join(json.dumps(x) + "\n" for x in out))
                print(exp, len(out))
                for ss, rid in SMOKE:
                    if ss == s:
                        pick = next(j for j in out if (j["run_id"] == rid if rid else T3[j["tpl_id"]]["family"] == "T"))
                        smoke.append(pick)
        d = FR / "results" / f"fr_{key}_smoke"
        d.mkdir(parents=True, exist_ok=True)
        smoke = [{**j, "exp": d.name, "out_json": str(d / f"{j['arm']}_{j['run_id']}.json"),
                  "logdir": str(FR / "logs" / d.name / f"{j['arm']}_{j['run_id']}")} for j in smoke]
        (d / "jobs.jsonl").write_text("".join(json.dumps(x) + "\n" for x in smoke))
        print(d.name, len(smoke), [(j["arm"], j["run_id"]) for j in smoke])


if __name__ == "__main__":
    main()
