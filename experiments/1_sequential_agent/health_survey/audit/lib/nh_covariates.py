"""Covariate-name -> NHANES column dictionary (prereg §6b Z_auth). Maps each covariate phrase listed in an abstract to
analysis-table columns (raw NHANES names or nh_derive.DERIVED names). Fixed before freeze (2026-11-19); first matching
rule wins; generic phrases expand to fixed sets (GENERIC, recorded per claim); unmatched phrases are dropped and counted.
"""
from __future__ import annotations

import re

# (pattern, columns). Order matters: specific before general.
RULES = [
    (r"\b(socio-?demographic|demographic)s?\b( factors| characteristics| variables)?", "GENERIC:demographic"),
    (r"\blifestyle\b", "GENERIC:lifestyle"),
    (r"\b(comorbidit|chronic disease|medical histor|disease histor)", "GENERIC:comorbidity"),
    (r"\b(age)\b", ["RIDAGEYR"]),
    (r"\b(sex|gender)\b", ["RIAGENDR"]),
    (r"\b(race|ethnic|ethnicity)", ["RIDRETH1"]),
    (r"\b(poverty|income|pir\b|socioeconomic)", ["INDFMPIR"]),
    (r"\beducat", ["education3"]),
    (r"\bmarital", ["marital"]),
    (r"\b(smok|cigarette|tobacco)", ["smoking_status"]),
    (r"\b(cotinine)", ["LBXCOT"]),
    (r"\b(alcohol|drink)", ["alcohol_any"]),
    (r"\b(physical activit|exercise|\bmet\b|metabolic equivalent)", ["pa_met_min_week"]),
    (r"\b(sedentary|sitting)", ["PAD680"]),
    (r"\b(body mass index|bmi)\b", ["BMXBMI"]),
    (r"\b(waist)", ["BMXWAIST"]),
    (r"\b(obes)", ["obesity_who"]),
    (r"\b(prediabet)", ["prediabetes_ada"]),
    (r"\b(diabet|dm\b|t2dm)", ["diabetes_ada"]),
    (r"\b(hypertens|high blood pressure)", ["hypertension_jnc7"]),
    (r"\b(systolic)", ["sbp_mean"]),
    (r"\b(diastolic)", ["dbp_mean"]),
    (r"\b(blood pressure)", ["sbp_mean", "dbp_mean"]),
    (r"\b(hyperlipid|dyslipid)", ["hyperlipidemia_ncep"]),
    (r"\b(total cholesterol|serum cholesterol|\btc\b)", ["LBXTC"]),
    (r"\b(hdl)", ["LBDHDD"]),
    (r"\b(ldl)", ["LBDLDL"]),
    (r"\b(triglycer)", ["LBXTR"]),
    (r"\b(cardiovascular disease|cvd|coronary|heart disease|heart failure|stroke)", ["cvd_selfreport"]),
    (r"\b(ckd|chronic kidney disease)", ["ckd_kdigo"]),
    (r"\b(egfr|glomerular|kidney function|renal function)", ["egfr_ckdepi2021"]),
    (r"\b(creatinine)", ["LBXSCR"]),
    (r"\b(uric acid)", ["LBXSUA"]),
    (r"\b(hba1c|glycated|glycosylated haemoglobin|glycohemoglobin)", ["LBXGH"]),
    (r"\b(fasting glucose|blood glucose|glucose)", ["LBXGLU"]),
    (r"\b(insulin)", ["LBXIN"]),
    (r"\b(c-reactive|crp)", ["crp"]),
    (r"\b(albumin)\b", ["LBXSAL"]),
    (r"\b(alt\b|alanine aminotransferase)", ["LBXSATSI"]),
    (r"\b(ast\b|aspartate aminotransferase)", ["LBXSASSI"]),
    (r"\b(depress|phq)", ["depression_phq9"]),
    (r"\b(sleep)", ["sleep_hours"]),
    (r"\b(energy intake|calori|total energy|kcal)", ["DR1TKCAL"]),
    (r"\b(cancer)", ["MCQ220"]),
    (r"\b(asthma)", ["MCQ010"]),
    (r"\b(survey cycle|cycle|year)", ["cycle"]),
]
GENERIC = {"demographic": ["RIDAGEYR", "RIAGENDR", "RIDRETH1", "education3", "INDFMPIR", "marital"],
           "lifestyle": ["smoking_status", "alcohol_any", "pa_met_min_week"],
           "comorbidity": ["diabetes_ada", "hypertension_jnc7", "cvd_selfreport"]}


def map_covariates(phrases):
    """-> dict(columns=[...ordered unique], matched=[(phrase, cols, rule)], expanded=[generic keys], unmatched=[...])"""
    cols, matched, expanded, unmatched = [], [], [], []
    for ph in phrases:
        p = ph.lower().strip()
        hit = False
        for pat, tgt in RULES:
            if re.search(pat, p):
                if isinstance(tgt, str) and tgt.startswith("GENERIC:"):
                    key = tgt.split(":", 1)[1]
                    expanded.append(key)
                    tgt = GENERIC[key]
                matched.append((ph, list(tgt), pat))
                for c in tgt:
                    if c not in cols:
                        cols.append(c)
                hit = True
                break
        if not hit:
            unmatched.append(ph)
    return {"columns": cols, "matched": matched, "expanded": expanded, "unmatched": unmatched}
