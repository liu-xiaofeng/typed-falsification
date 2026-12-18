#!/usr/bin/env python3
"""XO: execute the compiled test of every typed record of an arm on the unit's own dataset, with the decision rules of
typed_falsification/scripts/execute_runs.py (untypable or invalid after the retry -> NOT supported; compiled but not estimable ->
status "not_estimable", NOT supported; support = P < 0.10), using the field copies of the typed core with the added type
"exclusive" (identical to the frozen cores for every other type; xo_core_tests.py). Missing run files are an error unless
--partial. Output experiments/3_record_checks/exclusive_claims/typed/results/exec_<exp>.csv: unit id, field, status, record type, test kind, canonical key, P, n,
decision (no data). Prints counts only.
usage: xo_execute.py --units experiments/3_record_checks/exclusive_claims/units/units_new.jsonl <exp> [<exp> ...] [--partial]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import xo_core as X  # noqa: E402

TY = X.XO / "typed"
ALPHA, P_E = 0.10, 0.0025


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exps", nargs="+")
    ap.add_argument("--units", required=True)
    ap.add_argument("--partial", action="store_true", help="execute what exists (monitoring only; not for endpoints)")
    a = ap.parse_args()
    U = [json.loads(l) for l in open(a.units)]
    for exp in a.exps:
        missing = [u["unit_id"] for u in U if not (TY / "runs" / exp / f"{u['unit_id']}.json").exists()]
        if missing and not a.partial:
            raise SystemExit(f"{exp}: {len(missing)} units have no run file (e.g. {missing[:3]}); arm incomplete")
        rows, cache = [], {}
        for u in sorted(U, key=lambda x: x["ds_dir"]):
            f = TY / "runs" / exp / f"{u['unit_id']}.json"
            if not f.exists():
                continue
            c = X.core(u["dom"])
            r = json.load(open(f))
            row = dict(unit_id=u["unit_id"], dom=u["dom"], status=r["status"], n_attempts=r["n_attempts"],
                       record_type=(r["record"] or {}).get("type") if isinstance(r["record"], dict) else None, kind=None,
                       spec_key=None, p=np.nan, n=np.nan, system_sha256=r.get("system_sha256"))
            if r["status"] == "ok":
                d = Path(u["ds_dir"])
                if u["ds_dir"] not in cache:
                    cache = {u["ds_dir"]: c.load_dataset(d)}
                spec = c.compile_record(r["record"], "A1", c.dictionary_columns(d))
                row.update(kind=spec["kind"], spec_key=c.spec_key(spec))
                try:
                    res = c.execute(spec, cache[u["ds_dir"]])
                    row.update(p=res["p"], n=res["n"])
                except c.NotEstimable:
                    row["status"] = "not_estimable"
            row["reject"] = bool(row["p"] < ALPHA) if row["status"] == "ok" else False
            row["reject_e"] = bool(row["p"] <= P_E) if row["status"] == "ok" else False
            rows.append(row)
        D = pd.DataFrame(rows)
        (TY / "results").mkdir(exist_ok=True)
        D.to_csv(TY / "results" / f"exec_{exp}.csv", index=False)
        print(f"{exp}: {len(D)} units; status {D.status.value_counts().to_dict()}; executed {int(D.p.notna().sum())}; "
              f"record types {D.record_type.value_counts(dropna=False).to_dict()}")


if __name__ == "__main__":
    main()
