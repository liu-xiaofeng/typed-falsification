#!/usr/bin/env python3
"""Typed falsification in a few lines: compile a typed record into one test and run it.

No language model and no cohort data are needed. The record below is written by hand, as a model would return it for
the claim "Tau in the entorhinal cortex is more strongly associated with memory decline than tau in the hippocampus".
It is compiled by the fixed code of the paper (scripts/typed_core.py) and run on the public synthetic replica of the
imaging table, which was built from aggregate statistics only.
usage: python typed_falsification/quickstart.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "scripts"))
import typed_core as tc  # noqa: E402

DATA = HERE.parent / "experiments/1_sequential_agent/frontier_models/data/synth_D"
ALPHA = 0.10

record = {
    "type": "comparison",
    "exposures": [{"column": "tau_suvr_entorhinal", "direction": "higher"},
                  {"column": "tau_suvr_hippocampus", "direction": "higher"}],
    "stronger": 0,                                    # the first exposure is claimed to be more strongly associated
    "outcome": {"column": "mmse_slope_per_year", "direction": "worse"},
}


def run(rec, table, columns):
    spec = tc.compile_record(rec, "A1", columns)      # validation, sign from the polarity table, one test
    res = tc.execute(spec, table)                     # one-sided P value in the claimed direction
    return spec, res


def main():
    table = tc.load_dataset(DATA)
    columns = tc.dictionary_columns(DATA)
    spec, res = run(record, table, columns)
    print("record   ", json.dumps(record))
    print("test     ", spec["kind"], "of", [t[1] for t in spec["x"]], "on", spec["y"], "| signs", spec["s"])
    print(f"result    n = {res['n']}, one-sided P = {res['p']:.3g} ->", "supported" if res["p"] < ALPHA else "not supported")
    # the reversed sentence ("... hippocampus ... than ... entorhinal cortex") swaps the claimed region only
    reversed_record = dict(record, stronger=1)
    spec_r, res_r = run(reversed_record, table, columns)
    print(f"reversed  one-sided P = {res_r['p']:.3g} ->", "supported" if res_r["p"] < ALPHA else "not supported")
    print("the two records compile to opposite contrasts of the same model:", tc.spec_key(spec) != tc.spec_key(spec_r),
          f"(P values sum to {res['p'] + res_r['p']:.3f})")


if __name__ == "__main__":
    main()
