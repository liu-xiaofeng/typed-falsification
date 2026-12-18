#!/usr/bin/env python3
"""Execute the compiled test of every typed record on its own dataset (system side; the agent never sees data).
A unit whose record did not compile (invalid after the retry) or that the agent called untypable is NOT validated
(p = NaN, reject = False): conservative for Type-I, costs power; reported separately.
Addendum A (2026-11-15, after typing, before any endpoint): a compiled record whose test is not estimable on its dataset
(exposure / modifier / outcome constant in the analysis sample) gets status "not_estimable" and is NOT validated, too.
Missing run files are an error (the arm must be complete before execution).
usage: execute_runs.py <exp> [<exp> ...]   -> results/exec_<exp>.csv (unit id, status, p, decisions; no data)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
G = ROOT.parent / "experiments/1_sequential_agent/imaging_test_beds"
sys.path.insert(0, str(ROOT / "scripts"))
from typed_core import NotEstimable, compile_record, dictionary_columns, execute, load_dataset  # noqa: E402

ALPHA, P_E = 0.10, 0.0025
KEEP = ("unit_id", "bench", "tpl_id", "seed", "perm", "src_tpl", "family", "world", "truth", "primary", "f", "target",
        "wording", "wording_kind", "claim", "dict_id", "dataset")


def main(exps, units_file=ROOT / "units/units.jsonl"):
    U = [json.loads(l) for l in open(units_file)]
    for exp in exps:
        missing = [u["unit_id"] for u in U if not (ROOT / "runs" / exp / f"{u['unit_id']}.json").exists()]
        if missing:
            raise SystemExit(f"{exp}: {len(missing)} units have no run file (e.g. {missing[:3]}); arm incomplete")
        rows, cache = [], {}
        for u in sorted(U, key=lambda x: x["dataset"]):
            r = json.load(open(ROOT / "runs" / exp / f"{u['unit_id']}.json"))
            row = {k: u.get(k) for k in KEEP}
            row.update(status=r["status"], n_attempts=r["n_attempts"], p=np.nan, n=np.nan)
            if r["status"] == "ok":
                if u["dataset"] not in cache:
                    cache = {u["dataset"]: load_dataset(G / u["dataset"])}
                spec = compile_record(r["record"], r["arm"], dictionary_columns(G / u["dataset"]))
                try:
                    res = execute(spec, cache[u["dataset"]])
                    row.update(p=res["p"], n=res["n"])
                except NotEstimable:
                    row["status"] = "not_estimable"
            row["reject"] = bool(row["p"] < ALPHA) if row["status"] == "ok" else False
            row["reject_e"] = bool(row["p"] <= P_E) if row["status"] == "ok" else False
            rows.append(row)
        D = pd.DataFrame(rows)
        D.to_csv(ROOT / f"results/exec_{exp}.csv", index=False)
        print(f"{exp}: {len(D)} units; status {D.status.value_counts().to_dict()}; executed {int(D.p.notna().sum())}")


if __name__ == "__main__":
    main(sys.argv[1:])
