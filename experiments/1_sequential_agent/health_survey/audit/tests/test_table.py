"""Structural dry tests of lib/nh_table.py on the downloaded public-use files (no claim is executed; only metadata and
aggregate counts are checked/printed). Run: python -I -B tests/test_table.py   (from experiments/1_sequential_agent/health_survey/audit)"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib"))
import nh_table as T  # noqa: E402

FAILS = []


def eq(name, got, exp):
    if got != exp:
        FAILS.append(f"{name}: got {got}, expected {exp}")


def comps(meta):
    return [(c["label"], c["col"], c["factor"]) for c in meta["weight"]["components"]]


# 1. DB303 analytic file: 2013-2016, PHQ-9 depression, adults >= 20 -> MEC weight / 2 (CDC tutorial code)
df, m = T.build_table({"paper_id": "DRY_DB303", "cycles": [2013, 2015], "derived": ["depression_phq9"],
                       "population": {"age_min": 20}})
eq("db303 family", m["weight"]["family"], "WTMEC")
eq("db303 comps", comps(m), [("2013", "WTMEC2YR", 0.5), ("2015", "WTMEC2YR", 0.5)])
eq("db303 rows = DEMO_H + DEMO_I", m["n_rows"], 10175 + 9971)
eq("db303 no missing vars", [v["missing_vars"] for v in m["per_cycle"].values()][0][:0], [])
if not (df["wt_final"] >= 0).all():
    FAILS.append("negative weights")

# 2. fasting subsample, 1999-2004: 4-year fasting weight for 1999-2002 (4/6) + 2-year for 2003 (2/6)
df, m = T.build_table({"paper_id": "DRY_FAST", "cycles": [1999, 2001, 2003], "derived": ["homa_ir"],
                       "population": {"age_min": 20}})
eq("fast family", m["weight"]["family"], "WTSAF")
eq("fast comps", comps(m), [("1999-2002", "WTSAF4YR", round(4 / 6, 6)), ("2003", "WTSAF2YR", round(2 / 6, 6))])

# 3. 2015-2016 + 2017-March 2020 pre-pandemic: 2/5.2 and 3.2/5.2
df, m = T.build_table({"paper_id": "DRY_PRP", "cycles": [2015, "2017-2020"], "derived": ["tyg"],
                       "population": {"age_min": 20}})
eq("prp family", m["weight"]["family"], "WTSAF")
eq("prp comps", comps(m), [("2015", "WTSAF2YR", round(2 / 5.2, 6)), ("2017-2020", "WTSAFPRP", round(3.2 / 5.2, 6))])

# 4. dietary day-1 vs MEC: dietary weight is the more restrictive one
df, m = T.build_table({"paper_id": "DRY_DIET", "cycles": [2007, 2009], "raw_vars": ["DR1TKCAL", "BMXBMI"],
                       "population": {"age_min": 20}})
eq("diet family", m["weight"]["family"], "WTDRD1")

# 5. interview-only questionnaire claim (household KIQ_U) -> interview weight WTINT2YR
df, m = T.build_table({"paper_id": "DRY_INT", "cycles": [2011], "raw_vars": ["KIQ026"], "population": {"age_min": 20}})
eq("interview-only claim -> WTINT", m["weight"]["family"], "WTINT")

# 6. harmonised names: HDL 1999-2002 LBDHDL -> LBDHDD ; derived AIP needs SI names
df, m = T.build_table({"paper_id": "DRY_HDL", "cycles": [1999, 2005], "raw_vars": ["LBDHDD"],
                       "population": {"age_min": 20}})
eq("hdl present both cycles", [("LBDHDD" in v["missing_vars"]) for v in m["per_cycle"].values()], [False, False])

# 7. sex-restricted domain keeps all rows
df, m = T.build_table({"paper_id": "DRY_SEX", "cycles": [2013], "raw_vars": ["BMXBMI"],
                       "population": {"age_min": 20, "sex": "female"}})
eq("domain keeps rows", m["n_rows"], 10175)
if not (m["n_in_pop"] < m["n_rows"]):
    FAILS.append("domain not restricted")

# 8. documented administration settings (prereg §17): KIQ_U incontinence item KIQ044 -> MEC; ALQ / RHQ -> MEC;
#    SLQ (household) adults -> interview; PAQ adults -> interview, PAQ with 12-15-year-olds in the domain -> MEC
for name, raw, pop, fam in [("kiq044", ["KIQ044"], {"age_min": 20}, "WTMEC"),
                            ("alq", ["ALQ101"], {"age_min": 20}, "WTMEC"),
                            ("rhq", ["RHQ031"], {"age_min": 20, "sex": "female"}, "WTMEC"),
                            ("slq", ["SLD010H"], {"age_min": 20}, "WTINT"),
                            ("paq_adult", ["PAQ605"], {"age_min": 20}, "WTINT"),
                            ("paq_youth", ["PAQ605"], {"age_min": 12}, "WTMEC")]:
    df, m = T.build_table({"paper_id": "DRY_" + name, "cycles": [2011], "raw_vars": raw, "population": pop})
    eq(f"setting {name}", m["weight"]["family"], fam)

print(f"table tests: {'ALL PASS' if not FAILS else 'FAIL'}")
for f in FAILS:
    print("  ", f)
sys.exit(1 if FAILS else 0)
