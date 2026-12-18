"""O3 validation input: NHSR 158 (Stierman et al. 2021) Table 8 - total diabetes, adults >= 20, 2017-March 2020
pre-pandemic files, fasting subsample. Builds the analytic file with OUR builder (weight family must come out as the
fasting weight WTSAFPRP) and writes rcheck/work/nhsr158.csv (never printed). usage: python -I -B rcheck/make_nhsr158_table.py"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib"))
import nh_table as T  # noqa: E402

df, m = T.build_table({"paper_id": "NHSR158", "cycles": ["2017-2020"],
                       "raw_vars": ["DIQ010", "LBXGLU", "LBXGH", "RIDEXPRG", "PHAFSTHR"], "population": {"age_min": 20}})
T.write_for_r(df, ["RIAGENDR", "RIDAGEYR", "RIDEXPRG", "DIQ010", "LBXGLU", "LBXGH", "PHAFSTHR"], "rcheck/work/nhsr158.csv")
print(json.dumps({"family": m["weight"]["family"], "components": [(c["label"], c["col"], c["factor"])
                                                                   for c in m["weight"]["components"]]}))
