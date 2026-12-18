"""Tests for lib/nh_covariates.py. Run: python -I -B tests/test_covariates.py (from experiments/1_sequential_agent/health_survey/audit)"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib"))
from nh_covariates import GENERIC, RULES, map_covariates  # noqa: E402
import nh_derive as D  # noqa: E402

FAILS = []


def eq(name, got, exp):
    if got != exp:
        FAILS.append(f"{name}: got {got}, expected {exp}")


# NH330 dry-test record: "demographic factors", "kidney function", "diabetes status"
m = map_covariates(["demographic factors", "kidney function", "diabetes status"])
eq("nh330 cols", m["columns"], GENERIC["demographic"] + ["egfr_ckdepi2021", "diabetes_ada"])
eq("nh330 expanded", m["expanded"], ["demographic"])
eq("nh330 unmatched", m["unmatched"], [])
m = map_covariates(["age", "sex", "race/ethnicity", "poverty income ratio", "education level", "smoking status",
                    "alcohol consumption", "BMI", "hypertension", "diabetes", "total cholesterol", "HDL cholesterol",
                    "energy intake", "physical activity", "eGFR"])
eq("long list", m["columns"], ["RIDAGEYR", "RIAGENDR", "RIDRETH1", "INDFMPIR", "education3", "smoking_status",
                               "alcohol_any", "BMXBMI", "hypertension_jnc7", "diabetes_ada", "LBXTC", "LBDHDD",
                               "DR1TKCAL", "pa_met_min_week", "egfr_ckdepi2021"])
eq("unmatched kept", map_covariates(["family history of gout"])["unmatched"], ["family history of gout"])
eq("prediabetes before diabetes", map_covariates(["prediabetes"])["columns"], ["prediabetes_ada"])
eq("ckd not egfr", map_covariates(["chronic kidney disease"])["columns"], ["ckd_kdigo"])
eq("dedup", map_covariates(["age", "age group"])["columns"], ["RIDAGEYR"])

# every derived target must exist in the derivation library or be a raw NHANES name / builder-provided column
BUILDER = {"marital", "alcohol_any", "crp", "cycle"}
for pat, tgt in RULES:
    tg = GENERIC[tgt.split(":")[1]] if isinstance(tgt, str) else tgt
    for c in tg:
        if c.islower() and c not in D.DERIVED and c not in BUILDER:
            FAILS.append(f"unknown derived target {c}")
print(f"covariate tests: {'ALL PASS' if not FAILS else 'FAIL'}; {len(RULES)} rules")
for f in FAILS:
    print("  ", f)
sys.exit(1 if FAILS else 0)
