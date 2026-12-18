#!/usr/bin/env python3
"""MS CPU arms (experiments/1_sequential_agent/same_claims_shuffled/provenance/prespecified_MS.txt): on each unit's shuffled copy (experiments/1_sequential_agent/same_claims_shuffled/data/<field>/<unit_id>/)
  typed   : the EXISTING Qwen3.8-27B record of the unit (typed_falsification/runs/A1_q38, experiments/1_sequential_agent/social_science_and_genetics/typed/runs/A1_q38,
            experiments/1_sequential_agent/health_survey/typed/runs/A1_q38; no new model call), compiled and executed by the field's frozen typed_core with the
            decision rules of execute_runs.py / xd_execute.py / nh_execute.py (untypable or invalid -> not validated;
            not estimable -> status not_estimable, not validated; reject = p < 0.10);
  correct : the unit's gold-standard record (gold[0]) compiled and executed by the same core (reject = p < 0.10).
Gate (before use): the gold record on the ORIGINAL table must reproduce the stored correct-test P value of every unit
(Alzheimer's: compiler_gate.csv p_oracle, else p_gold; other fields: units p_oracle): |log10 p diff| < 1e-8 and the same
decision at 0.10. Writes experiments/1_sequential_agent/same_claims_shuffled/results/cpu_arms.csv (unit ids, statuses, P values, decisions; no data). Prints counts
only (statuses, gate), never decision rates.
usage: ms_cpu_arms.py
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

P3 = Path(__file__).resolve().parents[4]
MS = P3 / "experiments/1_sequential_agent/same_claims_shuffled"
sys.path.insert(0, str(MS / "scripts"))
from ms_build import SRC_BASE, select  # noqa: E402

ALPHA = 0.10
CORES = {"ad": P3 / "typed_falsification/scripts/typed_core.py", "soc": P3 / "experiments/1_sequential_agent/social_science_and_genetics/soc/scripts/typed_core.py",
         "gen": P3 / "experiments/1_sequential_agent/social_science_and_genetics/gen/scripts/typed_core_gen.py", "nh": P3 / "experiments/1_sequential_agent/health_survey/scripts/typed_core_nh.py"}
RUNS = {"ad": P3 / "typed_falsification/runs/A1_q38", "soc": P3 / "experiments/1_sequential_agent/social_science_and_genetics/typed/runs/A1_q38", "gen": P3 / "experiments/1_sequential_agent/social_science_and_genetics/typed/runs/A1_q38",
        "nh": P3 / "experiments/1_sequential_agent/health_survey/typed/runs/A1_q38"}
_C = {}


def core(field):
    if field not in _C:
        spec = importlib.util.spec_from_file_location(f"typed_core_{field}", CORES[field])
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _C[field] = mod
    return _C[field]


def main():
    gate = pd.read_csv(P3 / "typed_falsification/results/compiler_gate.csv").set_index("unit_id")
    rows = []
    for field in ("ad", "soc", "gen", "nh"):
        c = core(field)
        pf, loc = select(field)
        for u in pf + loc:
            src = SRC_BASE[field] / u["dataset"]
            dst = MS / "data" / field / u["unit_id"]
            cols = c.dictionary_columns(dst)
            assert cols == c.dictionary_columns(src)
            d_src, d_ms = c.load_dataset(src), c.load_dataset(dst)
            row = dict(field=field, unit_id=u["unit_id"], run_id=u["run_id"], tpl_id=u["tpl_id"], family=u["family"],
                       wording=u.get("wording"), seed=u.get("seed"))
            # gate: gold on the original table reproduces the stored correct-test P
            g = c.compile_record(u["gold"][0], "A1", cols)
            p_src = c.execute(g, d_src)["p"]
            if field == "ad":
                gr = gate.loc[u["unit_id"]]
                p_ref = gr.p_oracle if pd.notna(gr.p_oracle) else gr.p_gold
            else:
                p_ref = u["p_oracle"]
            row.update(p_correct_original=p_src, p_correct_stored=p_ref,
                       gate_ok=bool(abs(np.log10(p_src) - np.log10(p_ref)) < 1e-8 and (p_src < ALPHA) == (p_ref < ALPHA)))
            # correct test on the shuffled copy
            try:
                r = c.execute(g, d_ms)
                row.update(status_correct="ok", p_correct=r["p"], n_correct=r["n"])
            except c.NotEstimable:
                row.update(status_correct="not_estimable", p_correct=np.nan, n_correct=np.nan)
            row["reject_correct"] = bool(row["p_correct"] < ALPHA) if row["status_correct"] == "ok" else False
            # typed: the existing record of Qwen3.8-27B
            rec = json.load(open(RUNS[field] / f"{u['unit_id']}.json"))
            row.update(status_typed=rec["status"], p_typed=np.nan, n_typed=np.nan)
            if rec["status"] == "ok":
                spec = c.compile_record(rec["record"], rec["arm"], cols)
                try:
                    r = c.execute(spec, d_ms)
                    row.update(p_typed=r["p"], n_typed=r["n"])
                except c.NotEstimable:
                    row["status_typed"] = "not_estimable"
            row["reject_typed"] = bool(row["p_typed"] < ALPHA) if row["status_typed"] == "ok" else False
            rows.append(row)
    D = pd.DataFrame(rows)
    D.to_csv(MS / "results/cpu_arms.csv", index=False)
    print("units:", D.groupby("field").size().to_dict())
    print("gate (gold reproduces stored correct-test P on the original table):", D.groupby("field").gate_ok.sum().to_dict())
    print("correct-test status:", D.groupby(["field", "status_correct"]).size().to_dict())
    print("typed status:", D.groupby(["field", "status_typed"]).size().to_dict())


if __name__ == "__main__":
    main()
