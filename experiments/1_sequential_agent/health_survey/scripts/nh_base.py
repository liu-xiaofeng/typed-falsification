#!/usr/bin/env python3
"""NH base table: NHANES public-use data, cycles 2007-2008 .. 2017-2018 (suffixes E-J), adults >= 20 years who completed
the MEC examination (RIDSTATR == 2). Built from experiments/1_sequential_agent/health_survey/data/raw/*.xpt (downloaded by nh_download.py; MANIFEST.tsv holds the
URLs and sha256). Mirrors experiments/1_sequential_agent/social_science_and_genetics/soc/scripts/soc_base.py (agent-facing EXPOSURES are real in every dataset; OUTCOMES are
real only in the permutation-null tables, permuted jointly, and regenerated in every plasmode dataset). No rows are
printed anywhere; the cached base table lives in experiments/1_sequential_agent/health_survey/data/base/ (our own directory).

Derivations (all from the NHANES codebooks; refused / don't know codes -> NaN):
  survey_cycle            from the file suffix
  age                     RIDAGEYR (top-coded at 80)
  sex                     RIAGENDR 1 Male / 2 Female
  race_ethnicity          RIDRETH1 (the only race variable defined in all six cycles): 1 Mexican American, 2 Other
                          Hispanic, 3 Non-Hispanic White, 4 Non-Hispanic Black, 5 Other or multiracial
  education               DMDEDUC2 1..5 (7, 9 -> NaN)
  income_poverty_ratio    INDFMPIR (0-5, top-coded at 5)
  smoking_status          SMQ020 == 2 -> Never; SMQ020 == 1 and SMQ040 == 3 -> Former; SMQ040 in (1, 2) -> Current
  serum_cotinine          LBXCOT (ng/mL)
  physical_activity       GPAQ MET-minutes per week: 8 x vigorous work + 4 x moderate work + 4 x walking/cycling for
                          transport + 8 x vigorous recreational + 4 x moderate recreational (days x minutes per day);
                          a domain answered "no" counts 0; any unanswered gate question or refused / don't know -> NaN
  sleep_hours             weekday / workday sleep: SLD010H (2007-2014), SLD012 (2015-2018)
  bmi, waist_circumference BMXBMI, BMXWAIST (cm)
  hba1c                   LBXGH (%)
  fasting_glucose         LBXGLU (mg/dL; morning fasting subsample only)
  total_cholesterol, hdl_cholesterol  LBXTC, LBDHDD (mg/dL)
  triglycerides           LBXTR (mg/dL; morning fasting subsample only)
  uric_acid, serum_creatinine, alt, ast, albumin   LBXSUA (mg/dL), LBXSCR (mg/dL), LBXSATSI, LBXSASSI (U/L), LBXSAL (g/dL)
  white_blood_cell_count  LBXWBCSI (1000 cells/uL); neutrophil_lymphocyte_ratio = LBDNENO / LBDLYMNO; platelet_count LBXPLTSI
  vitamin_d               LBXVIDMS, serum 25-hydroxyvitamin D (nmol/L)
  diagnosed_diabetes      DIQ010 1 Yes / 2 No / 3 Borderline
  systolic_bp, diastolic_bp  mean of the available readings BPXSY1-4 / BPXDI1-4 (a diastolic reading of 0 -> missing)
  hypertension            1 if systolic_bp >= 140 or diastolic_bp >= 90 (measured at the examination), else 0
  phq9_score              sum of DPQ010-DPQ090 (each 0-3; all nine items required)
  depression              1 if phq9_score >= 10, else 0
Alcohol (ALQ) was downloaded but is not used: the questionnaire changed in 2017-2018 (ALQ101/110 -> ALQ111/121), so a
consistent drinks-per-day variable for non-drinkers cannot be built across all six cycles without extra assumptions.
Row order: one fixed random permutation (seed 20261119); person_code P00001.. follows that order (no SEQN in the table).
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]          # experiments/1_sequential_agent/health_survey
RAW = ROOT / "data" / "raw"
CACHE = ROOT / "data" / "base" / "nh_base.csv.gz"
CSV_NAME = "nh_cohort.csv"
CYCLES = {"E": "2007-2008", "F": "2009-2010", "G": "2011-2012", "H": "2013-2014", "I": "2015-2016", "J": "2017-2018"}
RACE = {1: "Mexican American", 2: "Other Hispanic", 3: "Non-Hispanic White", 4: "Non-Hispanic Black", 5: "Other or multiracial"}
EDU = {1: "Less than 9th grade", 2: "9-11th grade", 3: "High school or GED", 4: "Some college or AA degree",
       5: "College graduate or above"}

DESC = {
    "person_code": "Pseudonymous participant code (one row per participant)",
    "survey_cycle": "Two-year survey cycle in which the participant was examined (2007-2008 ... 2017-2018)",
    "age": "Age in years at screening (participants aged 80 or older are recorded as 80)",
    "sex": "Sex (Female / Male)",
    "race_ethnicity": "Race and Hispanic origin (Mexican American / Other Hispanic / Non-Hispanic White / Non-Hispanic Black "
                      "/ Other or multiracial)",
    "education": "Highest level of education completed (Less than 9th grade / 9-11th grade / High school or GED / Some "
                 "college or AA degree / College graduate or above)",
    "income_poverty_ratio": "Ratio of family income to the federal poverty threshold (0-5; values above 5 recorded as 5; "
                            "higher = more income)",
    "smoking_status": "Cigarette smoking status (Never: fewer than 100 cigarettes in life / Former / Current)",
    "serum_cotinine": "Serum cotinine, a nicotine metabolite marking tobacco smoke exposure (ng/mL)",
    "physical_activity": "Self-reported physical activity at work, for transport and in leisure time, MET-minutes per week",
    "sleep_hours": "Usual hours of sleep on weekdays or workdays (self-reported)",
    "bmi": "Body mass index (kg/m2), measured",
    "waist_circumference": "Waist circumference (cm), measured",
    "hba1c": "Glycated haemoglobin, HbA1c (%)",
    "fasting_glucose": "Fasting plasma glucose (mg/dL); measured only in the morning fasting subsample",
    "total_cholesterol": "Serum total cholesterol (mg/dL)",
    "hdl_cholesterol": "Serum HDL cholesterol (mg/dL)",
    "triglycerides": "Serum triglycerides (mg/dL); measured only in the morning fasting subsample",
    "uric_acid": "Serum uric acid (mg/dL)",
    "serum_creatinine": "Serum creatinine (mg/dL)",
    "alt": "Alanine aminotransferase, ALT (U/L)",
    "ast": "Aspartate aminotransferase, AST (U/L)",
    "albumin": "Serum albumin (g/dL)",
    "white_blood_cell_count": "White blood cell count (1000 cells/uL)",
    "neutrophil_lymphocyte_ratio": "Neutrophil-to-lymphocyte ratio (neutrophil count / lymphocyte count)",
    "platelet_count": "Platelet count (1000 cells/uL)",
    "vitamin_d": "Serum 25-hydroxyvitamin D (nmol/L)",
    "diagnosed_diabetes": "Ever told by a doctor that they have diabetes (Yes / No / Borderline)",
    "systolic_bp": "Systolic blood pressure (mmHg), mean of the readings taken at the examination",
    "diastolic_bp": "Diastolic blood pressure (mmHg), mean of the readings taken at the examination",
    "hypertension": "1 if measured systolic blood pressure >= 140 mmHg or diastolic >= 90 mmHg at the examination, else 0",
    "phq9_score": "Depressive symptoms: Patient Health Questionnaire-9 total score (0-27; higher = more symptoms)",
    "depression": "1 if the PHQ-9 total score is 10 or higher (clinically relevant depressive symptoms), else 0",
}
EXPOSURES = ["survey_cycle", "age", "sex", "race_ethnicity", "education", "income_poverty_ratio", "smoking_status",
             "serum_cotinine", "physical_activity", "sleep_hours", "bmi", "waist_circumference", "hba1c", "fasting_glucose",
             "total_cholesterol", "hdl_cholesterol", "triglycerides", "uric_acid", "serum_creatinine", "alt", "ast", "albumin",
             "white_blood_cell_count", "neutrophil_lymphocyte_ratio", "platelet_count", "vitamin_d", "diagnosed_diabetes"]
OUTCOMES = ["systolic_bp", "diastolic_bp", "hypertension", "phq9_score", "depression"]
COLUMNS = ["person_code"] + EXPOSURES + OUTCOMES
CATEGORICAL = {"survey_cycle": list(CYCLES.values()), "sex": ["Female", "Male"], "race_ethnicity": list(RACE.values()),
               "education": list(EDU.values()), "smoking_status": ["Never", "Former", "Current"],
               "diagnosed_diabetes": ["Yes", "No", "Borderline"]}
DATASET_DESC = ("One row per adult (aged 20 or older) who completed the physical examination in a US national health and "
                "nutrition examination survey; six two-year cycles, 2007-2008 to 2017-2018, pooled. Demographics, "
                "socioeconomic status, smoking, physical activity, sleep, body measurements, laboratory biomarkers "
                "(glycaemia, lipids, kidney and liver function, blood counts, vitamin D), blood pressure and depressive "
                "symptoms. Survey design variables (sampling weights, strata, primary sampling units) are not included; "
                "each row counts once.")


def _read(stem, suf):
    f = RAW / f"{stem}_{suf}.xpt"
    if not f.exists():
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = pd.read_sas(f, format="xport", encoding=None)
    num = d.select_dtypes("number").columns
    d[num] = d[num].mask(d[num].abs() < 1e-30, 0.0)      # SAS XPORT stores 0 as 5.4e-79
    return d


def _clean(s, bad):
    s = s.astype(float)
    return s.where(~s.isin(bad))


def _pa(p):
    """GPAQ MET-min/week; NaN unless all five gate questions are answered (1 yes / 2 no)"""
    out = pd.Series(0.0, index=p.index)
    ok = pd.Series(True, index=p.index)
    for gate, days, mins, met in (("PAQ605", "PAQ610", "PAD615", 8), ("PAQ620", "PAQ625", "PAD630", 4),
                                  ("PAQ635", "PAQ640", "PAD645", 4), ("PAQ650", "PAQ655", "PAD660", 8),
                                  ("PAQ665", "PAQ670", "PAD675", 4)):
        g = p[gate]
        ok &= g.isin([1, 2])
        d = _clean(p[days], [77, 99])
        m = _clean(p[mins], [7777, 9999])
        val = (d * m * met).where(g == 1, 0.0)
        ok &= ~((g == 1) & val.isna())
        out = out + val.fillna(0.0)
    return out.where(ok)


def build_cycle(suf):
    d = _read("DEMO", suf)
    d = d[(d.RIDSTATR == 2) & (d.RIDAGEYR >= 20)].set_index("SEQN")
    out = pd.DataFrame(index=d.index)
    out["survey_cycle"] = CYCLES[suf]
    out["age"] = d.RIDAGEYR.astype(float)
    out["sex"] = d.RIAGENDR.map({1: "Male", 2: "Female"})
    out["race_ethnicity"] = d.RIDRETH1.map(RACE)
    out["education"] = d.DMDEDUC2.map(EDU)
    out["income_poverty_ratio"] = d.INDFMPIR.astype(float)

    def mod(stem):
        x = _read(stem, suf)
        return x.set_index("SEQN").reindex(out.index)

    s = mod("SMQ")
    sm_ = pd.Series(np.nan, index=out.index, dtype=object)
    sm_[s.SMQ020 == 2] = "Never"
    sm_[(s.SMQ020 == 1) & (s.SMQ040 == 3)] = "Former"
    sm_[(s.SMQ020 == 1) & s.SMQ040.isin([1, 2])] = "Current"
    out["smoking_status"] = sm_
    cot = _read("COT", suf)
    cot = (cot if cot is not None else _read("COTNAL", suf)).set_index("SEQN").reindex(out.index)
    out["serum_cotinine"] = cot.LBXCOT.astype(float)
    out["physical_activity"] = _pa(mod("PAQ"))
    sl = mod("SLQ")
    out["sleep_hours"] = _clean(sl.SLD010H, [77, 99]) if "SLD010H" in sl else _clean(sl.SLD012, [77, 99])
    b = mod("BMX")
    out["bmi"], out["waist_circumference"] = b.BMXBMI.astype(float), b.BMXWAIST.astype(float)
    out["hba1c"] = mod("GHB").LBXGH.astype(float)
    out["fasting_glucose"] = mod("GLU").LBXGLU.astype(float)
    out["total_cholesterol"] = mod("TCHOL").LBXTC.astype(float)
    out["hdl_cholesterol"] = mod("HDL").LBDHDD.astype(float)
    out["triglycerides"] = mod("TRIGLY").LBXTR.astype(float)
    bp_ = mod("BIOPRO")
    for c, v in (("uric_acid", "LBXSUA"), ("serum_creatinine", "LBXSCR"), ("alt", "LBXSATSI"), ("ast", "LBXSASSI"),
                 ("albumin", "LBXSAL")):
        out[c] = bp_[v].astype(float)
    cb = mod("CBC")
    out["white_blood_cell_count"] = cb.LBXWBCSI.astype(float)
    lym = cb.LBDLYMNO.astype(float)
    out["neutrophil_lymphocyte_ratio"] = (cb.LBDNENO.astype(float) / lym).where(lym > 0)
    out["platelet_count"] = cb.LBXPLTSI.astype(float)
    out["vitamin_d"] = mod("VID").LBXVIDMS.astype(float)
    out["diagnosed_diabetes"] = mod("DIQ").DIQ010.map({1: "Yes", 2: "No", 3: "Borderline"})
    bp = mod("BPX")
    sy = bp[[c for c in ("BPXSY1", "BPXSY2", "BPXSY3", "BPXSY4") if c in bp]].astype(float)
    di = bp[[c for c in ("BPXDI1", "BPXDI2", "BPXDI3", "BPXDI4") if c in bp]].astype(float)
    di = di.where(di > 0)
    out["systolic_bp"], out["diastolic_bp"] = sy.mean(axis=1), di.mean(axis=1)
    hyp_def = out.systolic_bp.notna() & out.diastolic_bp.notna()
    out["hypertension"] = np.where(hyp_def, ((out.systolic_bp >= 140) | (out.diastolic_bp >= 90)).astype(float), np.nan)
    dp = mod("DPQ")
    items = dp[[f"DPQ0{k}0" for k in range(1, 10)]].astype(float)
    items = items.where(items.isin([0, 1, 2, 3]))
    out["phq9_score"] = items.sum(axis=1, min_count=9)
    out["depression"] = np.where(out.phq9_score.notna(), (out.phq9_score >= 10).astype(float), np.nan)
    return out


def load_base(rebuild: bool = False) -> pd.DataFrame:
    """Real base table (adults >= 20 with MEC exam, six cycles) in the fixed random row order; COLUMNS only."""
    if CACHE.exists() and not rebuild:
        return pd.read_csv(CACHE, low_memory=False)
    d = pd.concat([build_cycle(s) for s in CYCLES], axis=0).reset_index(drop=True)
    perm = np.random.default_rng(20261119).permutation(len(d))
    d = d.iloc[perm].reset_index(drop=True)
    d.insert(0, "person_code", [f"P{i + 1:05d}" for i in range(len(d))])
    for c in ("systolic_bp", "diastolic_bp"):
        d[c] = d[c].round(1)
    d["neutrophil_lymphocyte_ratio"] = d["neutrophil_lymphocyte_ratio"].round(3)
    d = d[COLUMNS]
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(CACHE, index=False)
    return pd.read_csv(CACHE, low_memory=False)


def metadata(desc_extra: str = "") -> dict:
    return {"domain": "epidemiology",
            "datasets": [{"name": CSV_NAME, "description": DATASET_DESC + desc_extra,
                          "columns": {"raw": [{"name": c, "description": DESC[c]} for c in COLUMNS]}}]}


if __name__ == "__main__":
    import sys
    b = load_base(rebuild="--rebuild" in sys.argv)
    print("base:", b.shape)
    num = b.drop(columns=["person_code"] + list(CATEGORICAL))
    pd.set_option("display.width", 200)
    print(pd.DataFrame({"miss": num.isna().mean().round(3), "mean": num.mean().round(2), "sd": num.std().round(2),
                        "p01": num.quantile(0.01).round(2), "p99": num.quantile(0.99).round(2),
                        "skew": num.skew().round(2)}).to_string())
    for c in CATEGORICAL:
        print(c, b[c].value_counts(dropna=False).to_dict())
