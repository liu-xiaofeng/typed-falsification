#!/usr/bin/env python3
"""XO reference tests (no model; prespecified_XO.txt D3). For the new units and for the existing F3 units of the four fields:
  p_ref     the unit's reference record executed on its own dataset: 'only' claims -> the exclusive test; 'stronger' and
            'weaker' claims -> the interaction test (unchanged)
  p_ref_A1  the modification record that the current grammar prescribes (interaction test for all three kinds; for existing
            units this is the correct test of the paper: checked against structnull/manifest.csv, same decision and
            |log10 P difference| < 1e-8)
Support = P < 0.10. Writes results/XO_reference.csv (unit ids, P values, decisions; no data). Prints counts only.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import xo_core as X  # noqa: E402

ALPHA = 0.10


def main():
    M = pd.read_csv(X.P3 / "structnull/manifest.csv")
    M = M[M.condition == "original"].set_index("unit_id")
    rows, cache = [], {}
    for fn, tag in (("units_new.jsonl", "new"), ("units_f3_existing.jsonl", "existing")):
        for u in sorted((json.loads(l) for l in open(X.XO / "units" / fn)), key=lambda z: z["ds_dir"]):
            c = X.core(u["dom"])
            d = Path(u["ds_dir"])
            if u["ds_dir"] not in cache:
                cache = {u["ds_dir"]: (c.load_dataset(d), c.dictionary_columns(d))}
            df, cols = cache[u["ds_dir"]]
            r = c.execute(c.compile_record(u["gold"][0], "A1", cols), df)
            a = c.execute(c.compile_record(u["gold_A1"][0], "A1", cols), df)
            row = dict(unit_id=u["unit_id"], set=tag, dom=u["dom"], world=u["world"], claim_kind=u["claim_kind"], truth=u["truth"],
                       seed=u["seed"], wording=u["wording"], tpl_id=u["tpl_id"], p_ref=r["p"], p_ref_A1=a["p"], n=r["n"],
                       ref=bool(r["p"] < ALPHA), ref_A1=bool(a["p"] < ALPHA))
            if tag == "existing":
                m = M.loc[u["unit_id"]]
                assert bool(m.correct_test_supported) == row["ref_A1"], u["unit_id"]
                assert abs(np.log10(max(m.correct_test_p, 1e-300)) - np.log10(max(a["p"], 1e-300))) < 1e-8, u["unit_id"]
            rows.append(row)
    R = pd.DataFrame(rows)
    R.to_csv(X.XO / "results/XO_reference.csv", index=False)
    R["cls"] = np.where(R.world.str.startswith("F3u"), "F3u", np.where(R.world.str.startswith("F3t"), "F3t", "F3a-e"))
    print("reference tests: units", len(R), "| existing units agree with the correct test of the paper:", int((R.set == "existing").sum()))
    print(R.groupby(["cls", "claim_kind"]).agg(n=("ref", "size"), exclusive_aware=("ref", "sum"), interaction=("ref_A1", "sum")).to_string())


if __name__ == "__main__":
    main()
