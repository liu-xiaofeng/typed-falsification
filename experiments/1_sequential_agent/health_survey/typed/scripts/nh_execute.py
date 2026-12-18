#!/usr/bin/env python3
"""[NH copy of experiments/1_sequential_agent/social_science_and_genetics/typed/scripts/xd_execute.py, 2026-11-19: one domain "nh" (experiments/1_sequential_agent/health_survey; compiler
experiments/1_sequential_agent/health_survey/scripts/typed_core_nh.py); otherwise unchanged.]
XD copy of typed_falsification/scripts/execute_runs.py (2026-11-19): identical decision rules; the compiler / executor is the
unit's domain typed_core (soc / gen), datasets are relative to experiments/1_sequential_agent/social_science_and_genetics, and the gate oracle p of every unit is carried
along for comparison. Execute the compiled test of every typed record on its own dataset (system side; the agent never
sees data). Untypable or invalid (after the retry) -> NOT validated (p = NaN, reject = False). A compiled record whose
test is not estimable on its dataset -> status "not_estimable", NOT validated (AD Addendum A). Missing run files are an
error unless --partial.
usage: xd_execute.py <exp> [<exp> ...] [--partial] [--units ...]  -> experiments/1_sequential_agent/social_science_and_genetics/typed/results/exec_<exp>.csv
       (unit id, status, p, decisions, oracle p; no data); prints counts and, per domain x family, validation rates
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

TY = Path(__file__).resolve().parents[1]
XD = TY.parent
CORES = {"nh": XD / "scripts/typed_core_nh.py"}             # NH copy: one domain (experiments/1_sequential_agent/health_survey)
ALPHA, P_E = 0.10, 0.0025
KEEP = ("unit_id", "dom", "run_id", "tpl_id", "seed", "family", "world", "truth", "primary", "f", "target", "wave", "locus",
        "wording", "wording_kind", "claim", "dict_id", "dataset", "p_oracle")
_CORE = {}


def core(dom):
    if dom not in _CORE:
        spec = importlib.util.spec_from_file_location(f"typed_core_{dom}", CORES[dom])
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _CORE[dom] = mod
    return _CORE[dom]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exps", nargs="+")
    ap.add_argument("--units", default=str(TY / "units/units.jsonl"))
    ap.add_argument("--partial", action="store_true", help="execute what exists (monitoring only; not for endpoints)")
    a = ap.parse_args()
    U = [json.loads(l) for l in open(a.units)]
    for exp in a.exps:
        missing = [u["unit_id"] for u in U if not (TY / "runs" / exp / f"{u['unit_id']}.json").exists()]
        if missing and not a.partial:
            raise SystemExit(f"{exp}: {len(missing)} units have no run file (e.g. {missing[:3]}); arm incomplete")
        rows, cache = [], {}
        for u in sorted(U, key=lambda x: x["dataset"]):
            f = TY / "runs" / exp / f"{u['unit_id']}.json"
            if not f.exists():
                continue
            c = core(u["dom"])
            r = json.load(open(f))
            row = {k: u.get(k) for k in KEEP}
            row.update(status=r["status"], n_attempts=r["n_attempts"], p=np.nan, n=np.nan)
            if r["status"] == "ok":
                if u["dataset"] not in cache:
                    cache = {u["dataset"]: c.load_dataset(XD / u["dataset"])}
                spec = c.compile_record(r["record"], r["arm"], c.dictionary_columns(XD / u["dataset"]))
                try:
                    res = c.execute(spec, cache[u["dataset"]])
                    row.update(p=res["p"], n=res["n"])
                except c.NotEstimable:
                    row["status"] = "not_estimable"
            row["reject"] = bool(row["p"] < ALPHA) if row["status"] == "ok" else False
            row["reject_e"] = bool(row["p"] <= P_E) if row["status"] == "ok" else False
            row["reject_oracle"] = bool(u["p_oracle"] < ALPHA)
            rows.append(row)
        D = pd.DataFrame(rows)
        D.to_csv(TY / "results" / f"exec_{exp}.csv", index=False)
        print(f"{exp}: {len(D)} units; status {D.status.value_counts().to_dict()}; executed {int(D.p.notna().sum())}")
        T = D.groupby(["dom", "family", "truth"]).agg(n=("reject", "size"), typed=("reject", "mean"), oracle=("reject_oracle", "mean"))
        print(T.round(3).to_string())


if __name__ == "__main__":
    main()
