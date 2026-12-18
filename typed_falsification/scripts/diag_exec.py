"""Diagnose execution failures: per failing unit print exp, unit id, compiled spec key, error, and which design
columns are non-finite (counts only). No data values."""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path("typed_falsification")
G = ROOT.parent / "experiments/1_sequential_agent/imaging_test_beds"
sys.path.insert(0, str(ROOT / "scripts"))
import typed_core as tc  # noqa: E402

cap = {}


def wrap(f):
    def g(y, X, *a, **k):
        cap["bad"] = {c: int((~np.isfinite(X[c].astype(float))).sum()) for c in X if (~np.isfinite(X[c].astype(float))).any()}
        cap["n"] = len(X)
        cap["y_levels"] = int(y.nunique())
        return f(y, X, *a, **k)
    return g


tc.sm.OLS, tc.sm.Logit = wrap(tc.sm.OLS), wrap(tc.sm.Logit)
U = [json.loads(l) for l in open(ROOT / "units/units.jsonl")]
for exp in sys.argv[1:]:
    fails, cache = Counter(), {}
    for u in sorted(U, key=lambda x: x["dataset"]):
        r = json.load(open(ROOT / "runs" / exp / f"{u['unit_id']}.json"))
        if r["status"] != "ok":
            continue
        if u["dataset"] not in cache:
            cache = {u["dataset"]: tc.load_dataset(G / u["dataset"])}
        spec = tc.compile_record(r["record"], r["arm"], tc.dictionary_columns(G / u["dataset"]))
        cap.clear()
        try:
            tc.execute(spec, cache[u["dataset"]])
        except Exception as e:  # noqa: BLE001
            fails[type(e).__name__] += 1
            print(f"{exp} {u['unit_id']} | {tc.spec_key(spec)} | {type(e).__name__}: {str(e)[:80]} | n {cap.get('n')} "
                  f"y_levels {cap.get('y_levels')} nonfinite {cap.get('bad')}")
    print(f"== {exp}: failures {dict(fails)}")
