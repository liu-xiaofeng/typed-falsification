"""Engine validation input (D4): build the NCHS Data Brief 303 analytic files with OUR builder (lib/nh_table.py) so the
R check validates engine + builder together. Writes rcheck/work/db303_<label>.csv (individual rows, never printed) and
prints builder metadata only. usage: python -I -B rcheck/make_builder_tables.py   (from experiments/1_sequential_agent/health_survey/audit)"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib"))
import nh_table as T  # noqa: E402

os.makedirs("rcheck/work", exist_ok=True)
specs = {"2013_2016": [2013, 2015]}
specs.update({str(y): [y] for y in (2007, 2009, 2011, 2013, 2015)})
for label, cycles in specs.items():
    df, m = T.build_table({"paper_id": f"DB303_{label}", "cycles": cycles, "derived": ["depression_phq9"],
                           "population": {"age_min": 20}})
    T.write_for_r(df, ["RIAGENDR", "RIDAGEYR", "depression_phq9"], f"rcheck/work/db303_{label}.csv")
    print(label, json.dumps({"family": m["weight"]["family"],
                             "components": [(c["label"], c["col"], c["factor"]) for c in m["weight"]["components"]]}))
