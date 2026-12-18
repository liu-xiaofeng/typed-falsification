#!/usr/bin/env python3
"""NI arms G and S: job lists for the agent runners (prespecified_NI.txt section 6).

Each NI unit becomes one job: the Fig 1 job of its template run (experiments/1_sequential_agent/imaging_test_beds/results/e2_q38|e3_q38/jobs.jsonl, read
only: task, template, dataset, seed, relevance checker) with run_id = the NI unit id, wording = "ni_written", ni_claim =
the unit's claim, and the model of the key. Never prints a claim.
  <tag>_<key>_os          one-shot agent, every unit (all keys except medgemma15: no tool-call format)
  <tag>_<key>_os_smoke    3 units (first unit of strata F1-false, T-false and S-true): infrastructure gate
  <tag>_q38_pp            sequential agent (POPPER, Fig 1 settings), every unit; only for key q38
  <tag>_q38_pp_smoke      the same 3 units
usage: ni_make_jobs.py <tag> <units.jsonl> <key> [<key> ...]      e.g. ni_make_jobs.py ni units/ni_units.jsonl q38 w30 gemma4
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

NI = Path(__file__).resolve().parents[1]
G2 = NI.parents[2] / "experiments/1_sequential_agent/imaging_test_beds/results"
MODEL = {"q38": "local-qwen3.8-27b", "w30": "local-qwen3-30b-a3b-instruct-2507"}
NO_TOOLS = {"medgemma15"}
SMOKE_STRATA = ("F1-false", "T-false", "S-true")


def main():
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    tag, units_file, keys = sys.argv[1], Path(sys.argv[2]), sys.argv[3:]
    U = [json.loads(l) for l in open(units_file)]
    F1 = {}
    for src in ("e2_q38", "e3_q38"):
        for j in map(json.loads, open(G2 / src / "jobs.jsonl")):
            F1[j["run_id"]] = (src, j)
    smoke_ids = [sorted(u["unit_id"] for u in U if u["stratum"] == s)[0] for s in SMOKE_STRATA]
    for key in keys:
        lists = []
        if key not in NO_TOOLS:
            lists += [("oneshot", f"{tag}_{key}_os")]
        if key == "q38":
            lists += [("popper", f"{tag}_q38_pp")]
        for runner, exp in lists:
            for name, sel in ((exp, U), (f"{exp}_smoke", [u for u in U if u["unit_id"] in smoke_ids])):
                d = NI / "results" / name
                d.mkdir(parents=True, exist_ok=True)
                out = []
                for u in sel:
                    src, j = F1[u["template_run_id"]]
                    assert j["tpl_id"] == u["tpl_id"] and j["seed"] == u["seed"] and u["dataset"].endswith("/" + j["dataset"])
                    out.append({**j, "run_id": u["unit_id"], "model": MODEL.get(key, f"local-{key}"), "runner": runner,
                                "src_exp": src, "wording": "ni_written", "ni_claim": u["claim"], "writer": u["writer"],
                                "brief_id": u["brief_id"], "stratum": u["stratum"],
                                "template_run_id": u["template_run_id"], "template_wording": j["wording"],
                                "out_json": str(d / f"{u['unit_id']}.json"), "logdir": str(NI / "logs" / name / u["unit_id"])})
                (d / "jobs.jsonl").write_text("".join(json.dumps(x) + "\n" for x in out))
                print(f"{name}: {len(out)} jobs")


if __name__ == "__main__":
    main()
