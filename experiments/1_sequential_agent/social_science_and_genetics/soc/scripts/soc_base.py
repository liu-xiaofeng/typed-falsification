#!/usr/bin/env python3
"""XD-S base table: NLSY79 public-use data as packaged in DiscoveryBench (read-only), cleaned and renamed.

Sources (read-only):
  real/test/nls_raw/nls_raw.csv            12,686 respondents x 61 columns (CSV headers are the NLSY titles)
  real/test/nls_ses/nls_ses_processed.csv   8,773 respondents (CASE ID = NLSY ID#): SES composite, class percentile, BA
Base population = the 8,773 respondents of nls_ses (all of them link to nls_raw; checked in soc_columns_check.py).

Column meaning is taken from the CSV headers of nls_raw (the metadata_*.json column ORDER does not match the CSV, but the
CSV headers do; every column used here was verified from value ranges / exact agreement, see soc_columns_check.py and
README.md). Cleaning: highest grade 95 (= ungraded) -> NaN; weight > 500 lb -> NaN (code values); height 1981 is coded
feet*100 + inches -> inches. Negative wealth values are real (debt) and kept.

Agent-facing columns: EXPOSURES (real values in every dataset) and OUTCOMES (real values only in the permutation-null
tables, permuted jointly; regenerated in every plasmode dataset). No rows are printed anywhere.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DB = Path("experiments/1_sequential_agent/imaging_test_beds/popper_bench_data/"
          "benchmark/discoverybench/discoverybench/real/test")
ROOT = Path(__file__).resolve().parents[1]          # experiments/1_sequential_agent/social_science_and_genetics/soc
CSV_NAME = "soc_cohort.csv"

RAW = {  # new name: NLSY title (CSV header of nls_raw)
    "age": "Age of respondent, 1979",
    "mother_education_years": "Highest grade completed by respondent's mother, 1979",
    "father_education_years": "Highest grade completed by respondent's father, 1979",
    "education_years_1979": "Highest grade completed, 1979",
    "family_size_1979": "Family size, 1979",
    "family_income_1979": "Total net family income, previous calendar year, 1979",
    "height_1981": "Height of respondent, 1981",
    "weight_1981": "Weight of respondent, 1981",
    "asvab_arithmetic": "ASVAB - Arithmetic Reasoning Z Score (rounded), 1981",
    "asvab_word_knowledge": "ASVAB - Word Knowledge Z Score (rounded), 1981",
    "asvab_paragraph_comprehension": "ASVAB - Paragraph Comprehension Z Score (rounded), 1981",
    "asvab_math_knowledge": "ASVAB - Mathematics Knowledge Z Score (rounded), 1981",
    "family_income_1985": "Total net family income, previous calendar year, 1985",
    "net_wealth_1985": "Family net wealth, 1985",
    "home_value_1985": "Market value of residential property respondent/spouse own, 1985",
    "weight_1989": "Weight of respondent, 1989",
    "family_income_1989": "Total net family income, previous calendar year, 1989",
    "net_wealth_1990": "Family net wealth, 1990",
    "home_value_1990": "Market value of residential property respondent/spouse own, 1990",
    "weight_1992": "Weight of respondent, 1992",
    # outcome donors (1996)
    "net_wealth_1996": "Family net wealth, 1996 (key data point)",
    "home_value_1996": "Market value of residential property respondent/spouse own, 1996",
    "vehicle_value_1996": "Market Value of vehicles respondent/spouse own, 96",
}
SEX = "Sex of respondent, 1979"          # 1 = male, 2 = female (verified: exact agreement with nls_ses SAMPLE_SEX)
RACE = "Racial/ethnic cohort, 1979"      # 1 = Hispanic, 2 = Black, 3 = non-Black non-Hispanic (exact agreement with nls_ses)
RACE_LEVELS = ["Hispanic", "Black", "Non-Hispanic non-Black"]

DESC = {
    "person_code": "Pseudonymous respondent code (one row per respondent of a national longitudinal survey of youth first "
                   "interviewed in 1979)",
    "age": "Age in years at the 1979 interview (14-22)",
    "sex": "Sex (Female / Male)",
    "race": "Racial/ethnic sample cohort (Hispanic / Black / Non-Hispanic non-Black)",
    "mother_education_years": "Highest grade completed by the respondent's mother, years of schooling (0-20), reported in 1979",
    "father_education_years": "Highest grade completed by the respondent's father, years of schooling (0-20), reported in 1979",
    "education_years_1979": "Highest grade completed by the respondent by 1979, years of schooling",
    "family_size_1979": "Number of people in the respondent's family in 1979",
    "family_income_1979": "Total net family income in the previous calendar year, US dollars, reported in 1979 (top-coded)",
    "ses_index": "Socioeconomic status of the family of origin: standardised composite of parental education and family "
                 "income (higher = higher status)",
    "class_percentile_1981": "Percentile rank in the respondent's school class in the last year attended (0-100, higher = "
                             "better rank), reported in 1981",
    "height_1981": "Height in inches, 1981",
    "weight_1981": "Weight in pounds, 1981",
    "asvab_arithmetic": "Armed Services Vocational Aptitude Battery: arithmetic reasoning standard score, 1981 (higher = better)",
    "asvab_word_knowledge": "Armed Services Vocational Aptitude Battery: word knowledge standard score, 1981 (higher = better)",
    "asvab_paragraph_comprehension": "Armed Services Vocational Aptitude Battery: paragraph comprehension standard score, 1981 "
                                     "(higher = better)",
    "asvab_math_knowledge": "Armed Services Vocational Aptitude Battery: mathematics knowledge standard score, 1981 "
                            "(higher = better)",
    "ability_composite": "Cognitive ability composite: sum of the four aptitude standard scores above, 1981",
    "family_income_1985": "Total net family income in the previous calendar year, US dollars, reported in 1985 (top-coded)",
    "net_wealth_1985": "Family net wealth (assets minus debts), US dollars, 1985; negative = net debt",
    "home_value_1985": "Market value of residential property owned by the respondent or spouse, US dollars, 1985 "
                       "(missing if none owned)",
    "weight_1989": "Weight in pounds, 1989",
    "family_income_1989": "Total net family income in the previous calendar year, US dollars, reported in 1989",
    "net_wealth_1990": "Family net wealth (assets minus debts), US dollars, 1990; negative = net debt",
    "home_value_1990": "Market value of residential property owned by the respondent or spouse, US dollars, 1990 "
                       "(missing if none owned)",
    "weight_1992": "Weight in pounds, 1992",
    "net_wealth_1996": "Family net wealth (assets minus debts), US dollars, 1996; negative = net debt",
    "negative_net_wealth_1996": "1 if family net wealth in 1996 was below zero (net debt), else 0",
    "home_value_1996": "Market value of residential property owned by the respondent or spouse, US dollars, 1996 "
                       "(missing if none owned)",
    "vehicle_value_1996": "Market value of vehicles owned by the respondent or spouse, US dollars, 1996",
    "ba_degree": "1 if the respondent completed a bachelor's (BA) degree by the end of follow-up, else 0",
}
EXPOSURES = ["age", "sex", "race", "mother_education_years", "father_education_years", "education_years_1979",
             "family_size_1979", "family_income_1979", "ses_index", "class_percentile_1981", "height_1981", "weight_1981",
             "asvab_arithmetic", "asvab_word_knowledge", "asvab_paragraph_comprehension", "asvab_math_knowledge",
             "ability_composite", "family_income_1985", "net_wealth_1985", "home_value_1985", "weight_1989",
             "family_income_1989", "net_wealth_1990", "home_value_1990", "weight_1992"]
OUTCOMES = ["net_wealth_1996", "negative_net_wealth_1996", "home_value_1996", "vehicle_value_1996", "ba_degree"]
COLUMNS = ["person_code"] + EXPOSURES + OUTCOMES
DATASET_DESC = ("One row per respondent of a national longitudinal survey of American youth first interviewed in 1979 at "
                "ages 14-22: demographics, family background, aptitude test scores and school rank, height and weight in "
                "several survey years, family income and wealth in several survey years, and economic and educational "
                "attainment by 1996.")


def load_base() -> pd.DataFrame:
    """Real base table (8,773 x COLUMNS), cleaned. Row order = nls_ses order."""
    raw = pd.read_csv(DB / "nls_raw/nls_raw.csv")
    ses = pd.read_csv(DB / "nls_ses/nls_ses_processed.csv")
    m = ses.merge(raw, left_on="CASE ID", right_on="ID# (range 1-12686) 1979", how="left", validate="one_to_one")
    d = pd.DataFrame(index=m.index)
    d["person_code"] = [f"P{i + 1:05d}" for i in range(len(m))]
    for new, old in RAW.items():
        d[new] = m[old].astype(float)
    d.loc[d.education_years_1979 > 20, "education_years_1979"] = np.nan          # 95 = ungraded
    h = d.height_1981
    d["height_1981"] = np.where(h.notna(), (h // 100) * 12 + (h % 100), np.nan)   # 507 -> 5 ft 7 in -> 67 in
    for c in ("weight_1981", "weight_1989", "weight_1992"):
        d.loc[d[c] > 500, c] = np.nan
    d["sex"] = m[SEX].map({1: "Male", 2: "Female"})
    d["race"] = m[RACE].map({1: RACE_LEVELS[0], 2: RACE_LEVELS[1], 3: RACE_LEVELS[2]})
    d["ses_index"] = m["SES"].astype(float)
    d["class_percentile_1981"] = m["PERCENTILE IN CLASS"].astype(float)
    d["ability_composite"] = d[["asvab_arithmetic", "asvab_word_knowledge", "asvab_paragraph_comprehension",
                                "asvab_math_knowledge"]].sum(axis=1, min_count=4)
    d["ba_degree"] = m["BA DEGREE COMPLETED"].astype(float)
    d["negative_net_wealth_1996"] = np.where(d.net_wealth_1996.notna(), (d.net_wealth_1996 < 0).astype(float), np.nan)
    return d[COLUMNS].copy()


def metadata(desc_extra: str = "") -> dict:
    return {"domain": "sociology",
            "datasets": [{"name": CSV_NAME, "description": DATASET_DESC + desc_extra,
                          "columns": {"raw": [{"name": c, "description": DESC[c]} for c in COLUMNS]}}]}


if __name__ == "__main__":
    b = load_base()
    print("base:", b.shape)
    num = b.drop(columns=["person_code", "sex", "race"])
    print(pd.DataFrame({"miss": num.isna().mean().round(2), "mean": num.mean().round(1), "sd": num.std().round(1),
                        "skew": num.skew().round(2)}).to_string())
    print("sex", b.sex.value_counts().to_dict(), "race", b.race.value_counts().to_dict())
