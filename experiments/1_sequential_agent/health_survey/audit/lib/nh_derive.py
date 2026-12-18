"""NH-AUDIT derivation library (prereg §5): standard derived variables from public-use NHANES columns.
Each entry of DERIVED: name -> (function(df) -> Series, required raw columns, reference, unit/coding).
Rules: NHANES special codes (7/77/777, 9/99/999 refused / don't know) -> NaN before use; every function returns NaN where
an input is missing; no imputation. Functions never look at the outcome of any claim. Written 2026-11-19 before freeze;
unit tests in tests/test_derive.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MALE, FEMALE = 1, 2  # RIAGENDR


def _num(df, col):
    return pd.to_numeric(df[col], errors="coerce") if col in df.columns else pd.Series(np.nan, index=df.index)


def _yn(df, col, refuse=(7, 9, 77, 99, 777, 999)):
    """NHANES yes/no item -> 1.0 yes, 0.0 no, NaN refused/don't know/missing."""
    s = _num(df, col)
    return s.map(lambda v: 1.0 if v == 1 else (0.0 if v == 2 else np.nan))


def _first(df, cols):
    """first available column among alternatives (cycle-specific names)."""
    for c in cols:
        if c in df.columns:
            return _num(df, c)
    return pd.Series(np.nan, index=df.index)


def _female(df):
    return _num(df, "RIAGENDR") == FEMALE


# ------------------------------------------------------------------ haematology / inflammation
def sii(df):
    return _num(df, "LBXPLTSI") * _num(df, "LBDNENO") / _num(df, "LBDLYMNO").replace(0, np.nan)


def nlr(df):
    return _num(df, "LBDNENO") / _num(df, "LBDLYMNO").replace(0, np.nan)


def plr(df):
    return _num(df, "LBXPLTSI") / _num(df, "LBDLYMNO").replace(0, np.nan)


def siri(df):
    return _num(df, "LBDNENO") * _num(df, "LBDMONO") / _num(df, "LBDLYMNO").replace(0, np.nan)


def rar(df):  # RDW (%) / albumin (g/dL)
    return _num(df, "LBXRDW") / _num(df, "LBXSAL").replace(0, np.nan)


def nhr(df):  # neutrophils (10^3/uL) / HDL (mmol/L)
    return _num(df, "LBDNENO") / _num(df, "LBDHDDSI").replace(0, np.nan)


def anemia_who(df):
    hb = _num(df, "LBXHGB")
    thr = np.where(_female(df), 12.0, 13.0)
    out = (hb < thr).astype(float)
    return out.where(hb.notna() & _num(df, "RIAGENDR").notna())


# ------------------------------------------------------------------ kidney
SCR_CAL = {1999: (1.013, 0.147), 2005: (0.978, -0.016)}  # Scr_std = a * Scr + b (NHANES BIOPRO documentation)


def scr_standardised(df):
    scr = _num(df, "LBXSCR")
    cyc = _num(df, "cycle_begin")
    out = scr.copy()
    for y, (a, b) in SCR_CAL.items():
        m = cyc == y
        out[m] = a * scr[m] + b
    return out


def egfr_ckdepi2021(df):
    scr = scr_standardised(df)
    age = _num(df, "RIDAGEYR")
    fem = _female(df)
    kappa = np.where(fem, 0.7, 0.9)
    alpha = np.where(fem, -0.241, -0.302)
    r = scr / kappa
    e = 142 * np.minimum(r, 1) ** alpha * np.maximum(r, 1) ** -1.200 * 0.9938 ** age * np.where(fem, 1.012, 1.0)
    return pd.Series(e, index=df.index).where(scr.notna() & age.notna() & _num(df, "RIAGENDR").notna())


def uacr(df):  # mg/g = urine albumin (mg/L) / urine creatinine (mg/dL) * 100
    return _num(df, "URXUMA") / _num(df, "URXUCR").replace(0, np.nan) * 100


def albuminuria(df):
    a = uacr(df)
    return (a >= 30).astype(float).where(a.notna())


def ckd_kdigo(df):
    e, a = egfr_ckdepi2021(df), uacr(df)
    out = ((e < 60) | (a >= 30)).astype(float)
    return out.where(e.notna() | a.notna()).where(~((e >= 60) & a.isna()))  # eGFR>=60 with missing ACR -> unknown


def ua_cr_ratio(df):
    return _num(df, "LBXSUA") / _num(df, "LBXSCR").replace(0, np.nan)


def hyperuricemia(df):
    ua = _num(df, "LBXSUA")
    thr = np.where(_female(df), 6.0, 7.0)
    return pd.Series((ua > thr).astype(float), index=df.index).where(ua.notna() & _num(df, "RIAGENDR").notna())


# ------------------------------------------------------------------ glucose / lipids
def homa_ir(df):  # fasting glucose mg/dL x fasting insulin uU/mL / 405
    return _num(df, "LBXGLU") * _num(df, "LBXIN") / 405.0


def tyg(df):  # ln(TG mg/dL x FPG mg/dL / 2)
    return np.log(_num(df, "LBXTR") * _num(df, "LBXGLU") / 2.0)


def tyg_bmi(df):
    return tyg(df) * _num(df, "BMXBMI")


def aip(df):  # log10(TG/HDL), mmol/L
    return np.log10(_num(df, "LBDTRSI") / _num(df, "LBDHDDSI"))


def non_hdl(df):  # mg/dL
    return _num(df, "LBXTC") - _num(df, "LBDHDD")


def nhhr(df):
    return non_hdl(df) / _num(df, "LBDHDD").replace(0, np.nan)


def mets_ir(df):  # ln(2*FPG + TG) * BMI / ln(HDL), mg/dL
    return np.log(2 * _num(df, "LBXGLU") + _num(df, "LBXTR")) * _num(df, "BMXBMI") / np.log(_num(df, "LBDHDD"))


def diabetes_ada(df):
    """self-report (DIQ010==1) or insulin (DIQ050==1) or pills (DIQ070==1) or HbA1c>=6.5 or fasting glucose>=126."""
    parts = [_yn(df, "DIQ010") == 1, _yn(df, "DIQ050") == 1, _yn(df, "DIQ070") == 1,
             _num(df, "LBXGH") >= 6.5, _num(df, "LBXGLU") >= 126]
    any_pos = np.logical_or.reduce(parts)
    known = _yn(df, "DIQ010").notna() | _num(df, "LBXGH").notna()
    return pd.Series(any_pos.astype(float), index=df.index).where(any_pos | known)


def prediabetes_ada(df):
    d = diabetes_ada(df)
    pre = ((_num(df, "LBXGH") >= 5.7) & (_num(df, "LBXGH") < 6.5)) | \
          ((_num(df, "LBXGLU") >= 100) & (_num(df, "LBXGLU") < 126)) | (_num(df, "DIQ010") == 3)
    out = pd.Series(np.where(d == 1, np.nan, pre.astype(float)), index=df.index)
    return out.where(_num(df, "LBXGH").notna() | _num(df, "LBXGLU").notna())


def hyperlipidemia_ncep(df):
    hdl_low = np.where(_female(df), _num(df, "LBDHDD") < 50, _num(df, "LBDHDD") < 40)
    parts = [_num(df, "LBXTC") >= 200, _num(df, "LBXTR") >= 150, hdl_low, _num(df, "LBDLDL") >= 130,
             _yn(df, "BPQ100D") == 1]
    any_pos = np.logical_or.reduce(parts)
    known = _num(df, "LBXTC").notna() | _num(df, "LBDHDD").notna()
    return pd.Series(any_pos.astype(float), index=df.index).where(any_pos | known)


# ------------------------------------------------------------------ blood pressure
def sbp_mean(df):
    cols = [c for c in ["BPXSY1", "BPXSY2", "BPXSY3", "BPXSY4", "BPXOSY1", "BPXOSY2", "BPXOSY3"] if c in df.columns]
    return df[cols].apply(pd.to_numeric, errors="coerce").replace(0, np.nan).mean(axis=1) if cols else _num(df, "_none")


def dbp_mean(df):
    cols = [c for c in ["BPXDI1", "BPXDI2", "BPXDI3", "BPXDI4", "BPXODI1", "BPXODI2", "BPXODI3"] if c in df.columns]
    return df[cols].apply(pd.to_numeric, errors="coerce").replace(0, np.nan).mean(axis=1) if cols else _num(df, "_none")


def hypertension_jnc7(df):
    """mean SBP>=140 or mean DBP>=90 or self-reported diagnosis (BPQ020) or current medication (BPQ050A)."""
    s, d = sbp_mean(df), dbp_mean(df)
    any_pos = (s >= 140) | (d >= 90) | (_yn(df, "BPQ020") == 1) | (_yn(df, "BPQ050A") == 1)
    known = s.notna() | _yn(df, "BPQ020").notna()
    return pd.Series(any_pos.astype(float), index=df.index).where(any_pos | known)


def epwv(df):  # Greve et al. 2016
    age, s, d = _num(df, "RIDAGEYR"), sbp_mean(df), dbp_mean(df)
    mbp = d + 0.4 * (s - d)
    return (9.587 - 0.402 * age + 4.560e-3 * age ** 2 - 2.621e-5 * age ** 2 * mbp + 3.176e-3 * age * mbp
            - 1.832e-2 * mbp)


# ------------------------------------------------------------------ anthropometry
def obesity_who(df):
    b = _num(df, "BMXBMI")
    return (b >= 30).astype(float).where(b.notna())


def wwi(df):  # waist (cm) / sqrt(weight kg)
    return _num(df, "BMXWAIST") / np.sqrt(_num(df, "BMXWT"))


def whtr(df):
    return _num(df, "BMXWAIST") / _num(df, "BMXHT")


def bri(df):  # Thomas et al. 2013; waist and height in the same unit
    wc, ht = _num(df, "BMXWAIST"), _num(df, "BMXHT")
    inner = 1 - (wc / (2 * np.pi)) ** 2 / (0.5 * ht) ** 2
    return 364.2 - 365.5 * np.sqrt(inner.clip(lower=0))


def absi(df):  # Krakauer & Krakauer 2012; waist and height in metres
    return (_num(df, "BMXWAIST") / 100) / (_num(df, "BMXBMI") ** (2 / 3) * (_num(df, "BMXHT") / 100) ** 0.5)


def lap(df):  # Kahn 2005; TG mmol/L
    off = np.where(_female(df), 58.0, 65.0)
    return (_num(df, "BMXWAIST") - off) * _num(df, "LBDTRSI")


def vai(df):  # Amato et al. 2010; TG, HDL mmol/L
    wc, bmi, tg, hdl = _num(df, "BMXWAIST"), _num(df, "BMXBMI"), _num(df, "LBDTRSI"), _num(df, "LBDHDDSI")
    male = (wc / (39.68 + 1.88 * bmi)) * (tg / 1.03) * (1.31 / hdl)
    female = (wc / (36.58 + 1.89 * bmi)) * (tg / 0.81) * (1.52 / hdl)
    return pd.Series(np.where(_female(df), female, male), index=df.index)


def cmi(df):  # Wakabayashi & Daimon 2015: TG/HDL (mmol/L) x WHtR
    return _num(df, "LBDTRSI") / _num(df, "LBDHDDSI") * whtr(df)


def gnri(df):  # Bouillanne 2005; albumin g/L; Lorentz ideal weight; ratio capped at 1
    ht = _num(df, "BMXHT")
    ideal = np.where(_female(df), ht - 100 - (ht - 150) / 2.5, ht - 100 - (ht - 150) / 4)
    ratio = (_num(df, "BMXWT") / ideal).clip(upper=1)
    return 1.489 * _num(df, "LBXSAL") * 10 + 41.7 * ratio


def metabolic_syndrome_atp3(df):
    """revised NCEP ATP III (Grundy 2005): >=3 of waist, TG, HDL, BP, glucose criteria (medication counts)."""
    fem = _female(df)
    c = [np.where(fem, _num(df, "BMXWAIST") > 88, _num(df, "BMXWAIST") > 102),
         (_num(df, "LBXTR") >= 150),
         np.where(fem, _num(df, "LBDHDD") < 50, _num(df, "LBDHDD") < 40),
         (sbp_mean(df) >= 130) | (dbp_mean(df) >= 85) | (_yn(df, "BPQ050A") == 1),
         (_num(df, "LBXGLU") >= 100) | (_yn(df, "DIQ050") == 1) | (_yn(df, "DIQ070") == 1)]
    k = np.sum(np.vstack([np.asarray(x, dtype=float) for x in c]), axis=0)
    known = _num(df, "BMXWAIST").notna() & _num(df, "LBXTR").notna() & _num(df, "LBDHDD").notna() & \
        sbp_mean(df).notna() & _num(df, "LBXGLU").notna()
    return pd.Series((k >= 3).astype(float), index=df.index).where(known | (k >= 3))


# ------------------------------------------------------------------ mental health, sleep, behaviour
DPQ_ITEMS = [f"DPQ0{i}0" for i in range(1, 10)]


def phq9_total(df):
    if not all(c in df.columns for c in DPQ_ITEMS):
        return _num(df, "_none")
    x = df[DPQ_ITEMS].apply(pd.to_numeric, errors="coerce")
    x = x.where(x <= 3)  # 7 refused / 9 don't know -> NaN
    return x.sum(axis=1, min_count=9)


def depression_phq9(df):
    t = phq9_total(df)
    return (t >= 10).astype(float).where(t.notna())


def smoking_status(df):
    """0 never (<100 cigarettes), 1 former, 2 current (SMQ020, SMQ040); adults."""
    s020, s040 = _num(df, "SMQ020"), _num(df, "SMQ040")
    out = pd.Series(np.nan, index=df.index)
    out[s020 == 2] = 0
    out[(s020 == 1) & (s040 == 3)] = 1
    out[(s020 == 1) & s040.isin([1, 2])] = 2
    return out


def education3(df):
    """0 < high school, 1 high school/GED, 2 > high school. Age >= 20: DMDEDUC2; age < 20: household reference
    person (DMDHREDU 1999-2016: 1-2/3/4-5; DMDHREDZ 2017+: 1/2/3)."""
    e2 = _num(df, "DMDEDUC2")
    out = pd.Series(np.nan, index=df.index)
    out[e2.isin([1, 2])] = 0
    out[e2 == 3] = 1
    out[e2.isin([4, 5])] = 2
    young = _num(df, "RIDAGEYR") < 20
    hr = _num(df, "DMDHREDU")
    hz = _num(df, "DMDHREDZ")
    out[young & hr.isin([1, 2])] = 0
    out[young & (hr == 3)] = 1
    out[young & hr.isin([4, 5])] = 2
    out[young & (hz == 1)] = 0
    out[young & (hz == 2)] = 1
    out[young & (hz == 3)] = 2
    return out


def sleep_hours(df):
    s = _first(df, ["SLD012", "SLD010H"])
    return s.where(s < 77)


def pa_met_min_week(df):
    """GPAQ items 2007+ (Questionnaire PAQ): MET-min/week = 8*vigorous + 4*moderate + 4*walk/bike (work + recreation).
    Days 7/9 codes and minutes 7777/9999 -> NaN; 1999-2006 PAQ items differ -> NaN."""
    def dm(days, mins, flag):
        f, d, m = _num(df, flag), _num(df, days), _num(df, mins)
        d, m = d.where(d <= 7), m.where(m < 7777)
        v = d * m
        return v.where(f == 1, np.where(f == 2, 0.0, np.nan))
    if "PAQ605" not in df.columns:
        return _num(df, "_none")
    vig = dm("PAQ610", "PAD615", "PAQ605") + dm("PAQ655", "PAD660", "PAQ650")
    mod = dm("PAQ625", "PAD630", "PAQ620") + dm("PAQ670", "PAD675", "PAQ665")
    walk = dm("PAQ640", "PAD645", "PAQ635")
    return 8 * vig + 4 * mod + 4 * walk


# ------------------------------------------------------------------ vitamin D, bone, muscle, liver, hearing
def vitd_nmol(df):  # LC-MS/MS (2007+) or LC-MS/MS-equivalent (2001-2006), nmol/L
    return _first(df, ["LBXVIDMS", "LBDVIDMS"])


def vitd_deficient(df):  # < 50 nmol/L (IOM 2011)
    v = vitd_nmol(df)
    return (v < 50).astype(float).where(v.notna())


def alm_bmi(df):  # appendicular lean mass (kg) / BMI; FNIH sarcopenia: < 0.789 men, < 0.512 women
    alm = sum(_num(df, c) for c in ["DXDLALE", "DXDRALE", "DXDLLLE", "DXDRLLE"]) / 1000.0
    return alm / _num(df, "BMXBMI")


def sarcopenia_fnih(df):
    r = alm_bmi(df)
    thr = np.where(_female(df), 0.512, 0.789)
    return pd.Series((r < thr).astype(float), index=df.index).where(r.notna())


def fib4(df):  # age x AST / (platelets x sqrt(ALT))
    return _num(df, "RIDAGEYR") * _num(df, "LBXSASSI") / (_num(df, "LBXPLTSI") * np.sqrt(_num(df, "LBXSATSI")))


def steatosis_cap(df, threshold=274.0):  # median CAP >= 274 dB/m (Eddowes 2019)
    c = _num(df, "LUXCAPM")
    return (c >= threshold).astype(float).where(c.notna())


def pta_better_ear(df):  # pure-tone average 0.5/1/2/4 kHz, better ear (dB HL)
    r = pd.concat([_num(df, c) for c in ["AUXU500R", "AUXU1K1R", "AUXU2KR", "AUXU4KR"]], axis=1)
    l_ = pd.concat([_num(df, c) for c in ["AUXU500L", "AUXU1K1L", "AUXU2KL", "AUXU4KL"]], axis=1)
    r, l_ = r.where(r < 666), l_.where(l_ < 666)  # 666/888 = no response / could not obtain
    return np.fmin(r.mean(axis=1, skipna=False), l_.mean(axis=1, skipna=False))


def hearing_loss(df, threshold=25.0):
    p = pta_better_ear(df)
    return (p > threshold).astype(float).where(p.notna())


# ------------------------------------------------------------------ self-reported conditions
def cvd_selfreport(df):  # CHF, CHD, angina, MI, stroke (MCQ160B-F)
    items = [_yn(df, c) for c in ["MCQ160B", "MCQ160C", "MCQ160D", "MCQ160E", "MCQ160F"]]
    m = pd.concat(items, axis=1)
    return m.max(axis=1).where(m.notna().any(axis=1))


def kidney_stones(df):
    return _yn(df, "KIQ026")


def stress_ui(df):
    return _yn(df, "KIQ042")


def urge_ui(df):
    return _yn(df, "KIQ044")


def any_ui(df):
    m = pd.concat([stress_ui(df), urge_ui(df), _yn(df, "KIQ046")], axis=1)
    return m.max(axis=1).where(m.notna().any(axis=1))


DERIVED = {
    "sii": (sii, ["LBXPLTSI", "LBDNENO", "LBDLYMNO"], "Hu B et al. Clin Cancer Res 2014;20:6212", "10^3/uL product"),
    "nlr": (nlr, ["LBDNENO", "LBDLYMNO"], "Zahorec R. Bratisl Lek Listy 2001;102:5", "ratio"),
    "plr": (plr, ["LBXPLTSI", "LBDLYMNO"], "standard CBC ratio", "ratio"),
    "siri": (siri, ["LBDNENO", "LBDMONO", "LBDLYMNO"], "Qi Q et al. Cancer 2016;122:2158", "10^3/uL"),
    "rar": (rar, ["LBXRDW", "LBXSAL"], "RDW (%) / albumin (g/dL)", "ratio"),
    "nhr": (nhr, ["LBDNENO", "LBDHDDSI"], "neutrophils / HDL-C (mmol/L)", "ratio"),
    "anemia_who": (anemia_who, ["LBXHGB", "RIAGENDR"], "WHO 2011: Hb < 13 g/dL men, < 12 women", "0/1"),
    "scr_standardised": (scr_standardised, ["LBXSCR", "cycle_begin"],
                         "NHANES BIOPRO docs: 1999-2000 Scr*1.013+0.147; 2005-2006 Scr*0.978-0.016 (Selvin 2007)",
                         "mg/dL"),
    "egfr_ckdepi2021": (egfr_ckdepi2021, ["LBXSCR", "RIDAGEYR", "RIAGENDR", "cycle_begin"],
                        "Inker LA et al. N Engl J Med 2021;385:1737 (race-free CKD-EPI 2021)", "mL/min/1.73m2"),
    "uacr": (uacr, ["URXUMA", "URXUCR"], "KDIGO 2012", "mg/g"),
    "albuminuria": (albuminuria, ["URXUMA", "URXUCR"], "KDIGO 2012: UACR >= 30 mg/g", "0/1"),
    "ckd_kdigo": (ckd_kdigo, ["LBXSCR", "RIDAGEYR", "RIAGENDR", "URXUMA", "URXUCR", "cycle_begin"],
                  "KDIGO 2012: eGFR < 60 or UACR >= 30", "0/1"),
    "ua_cr_ratio": (ua_cr_ratio, ["LBXSUA", "LBXSCR"], "serum uric acid / creatinine (mg/dL)", "ratio"),
    "hyperuricemia": (hyperuricemia, ["LBXSUA", "RIAGENDR"], "SUA > 7 mg/dL men, > 6 women", "0/1"),
    "homa_ir": (homa_ir, ["LBXGLU", "LBXIN"], "Matthews DR et al. Diabetologia 1985;28:412 (HOMA1)", "index"),
    "tyg": (tyg, ["LBXTR", "LBXGLU"], "Simental-Mendia LE et al. Metab Syndr Relat Disord 2008;6:299", "ln"),
    "tyg_bmi": (tyg_bmi, ["LBXTR", "LBXGLU", "BMXBMI"], "Er LK et al. PLoS One 2016;11:e0149731", "index"),
    "aip": (aip, ["LBDTRSI", "LBDHDDSI"], "Dobiasova M, Frohlich J. Clin Biochem 2001;34:583", "log10"),
    "non_hdl": (non_hdl, ["LBXTC", "LBDHDD"], "TC - HDL-C", "mg/dL"),
    "nhhr": (nhhr, ["LBXTC", "LBDHDD"], "(TC - HDL-C) / HDL-C", "ratio"),
    "mets_ir": (mets_ir, ["LBXGLU", "LBXTR", "BMXBMI", "LBDHDD"], "Bello-Chavolla OY et al. Eur J Endocrinol 2018;178:533",
                "index"),
    "diabetes_ada": (diabetes_ada, ["DIQ010", "DIQ050", "DIQ070", "LBXGH", "LBXGLU"],
                     "ADA Standards of Care: HbA1c >= 6.5% or FPG >= 126 mg/dL or diagnosis/treatment", "0/1"),
    "prediabetes_ada": (prediabetes_ada, ["DIQ010", "LBXGH", "LBXGLU"], "ADA: HbA1c 5.7-6.4% or FPG 100-125 mg/dL",
                        "0/1"),
    "hyperlipidemia_ncep": (hyperlipidemia_ncep, ["LBXTC", "LBXTR", "LBDHDD", "LBDLDL", "BPQ100D"],
                            "NCEP ATP III 2002 thresholds or lipid-lowering medication", "0/1"),
    "sbp_mean": (sbp_mean, ["BPXSY1|BPXOSY1"], "mean of available readings (0 -> missing)", "mmHg"),
    "dbp_mean": (dbp_mean, ["BPXDI1|BPXODI1"], "mean of available readings (0 -> missing)", "mmHg"),
    "hypertension_jnc7": (hypertension_jnc7, ["BPXSY1|BPXOSY1", "BPQ020", "BPQ050A"],
                          "JNC7 2003: >= 140/90 mmHg, diagnosis or medication", "0/1"),
    "epwv": (epwv, ["RIDAGEYR", "BPXSY1|BPXOSY1"], "Greve SV et al. Hypertension 2016;67:1225", "m/s"),
    "obesity_who": (obesity_who, ["BMXBMI"], "WHO: BMI >= 30 kg/m2", "0/1"),
    "wwi": (wwi, ["BMXWAIST", "BMXWT"], "Park Y et al. Sci Rep 2018;8:16753", "cm/sqrt(kg)"),
    "whtr": (whtr, ["BMXWAIST", "BMXHT"], "waist / height", "ratio"),
    "bri": (bri, ["BMXWAIST", "BMXHT"], "Thomas DM et al. Obesity 2013;21:2264", "index"),
    "absi": (absi, ["BMXWAIST", "BMXBMI", "BMXHT"], "Krakauer NY, Krakauer JC. PLoS One 2012;7:e39504", "m^(11/6) kg^(-2/3)"),
    "lap": (lap, ["BMXWAIST", "LBDTRSI", "RIAGENDR"], "Kahn HS. BMC Cardiovasc Disord 2005;5:26", "cm*mmol/L"),
    "vai": (vai, ["BMXWAIST", "BMXBMI", "LBDTRSI", "LBDHDDSI", "RIAGENDR"], "Amato MC et al. Diabetes Care 2010;33:920",
            "index"),
    "cmi": (cmi, ["LBDTRSI", "LBDHDDSI", "BMXWAIST", "BMXHT"], "Wakabayashi I, Daimon T. Clin Chim Acta 2015;438:274",
            "index"),
    "gnri": (gnri, ["LBXSAL", "BMXWT", "BMXHT", "RIAGENDR"], "Bouillanne O et al. Am J Clin Nutr 2005;82:777", "index"),
    "metabolic_syndrome_atp3": (metabolic_syndrome_atp3, ["BMXWAIST", "LBXTR", "LBDHDD", "BPXSY1|BPXOSY1", "LBXGLU"],
                                "Grundy SM et al. Circulation 2005;112:2735 (revised NCEP ATP III)", "0/1"),
    "phq9_total": (phq9_total, DPQ_ITEMS, "Kroenke K et al. J Gen Intern Med 2001;16:606; NCHS Data Brief 303", "0-27"),
    "depression_phq9": (depression_phq9, DPQ_ITEMS, "PHQ-9 >= 10 (NCHS Data Brief 303)", "0/1"),
    "smoking_status": (smoking_status, ["SMQ020", "SMQ040"], "NHIS/NHANES standard: 100 cigarettes + current use",
                       "0 never/1 former/2 current"),
    "education3": (education3, ["DMDEDUC2", "RIDAGEYR"], "DMDEDUC2 (adults) / household reference person (<20)",
                   "0/1/2"),
    "sleep_hours": (sleep_hours, ["SLD012|SLD010H"], "self-reported usual sleep (weekday from 2015)", "hours"),
    "pa_met_min_week": (pa_met_min_week, ["PAQ605"], "WHO GPAQ analysis guide (MET 8 vigorous, 4 moderate/walk)",
                        "MET-min/week"),
    "vitd_nmol": (vitd_nmol, ["LBXVIDMS|LBDVIDMS"], "CDC analytic note 2015: LC-MS/MS (equivalent) total 25(OH)D",
                  "nmol/L"),
    "vitd_deficient": (vitd_deficient, ["LBXVIDMS|LBDVIDMS"], "IOM 2011: 25(OH)D < 50 nmol/L", "0/1"),
    "alm_bmi": (alm_bmi, ["DXDLALE", "DXDRALE", "DXDLLLE", "DXDRLLE", "BMXBMI"], "Studenski SA et al. J Gerontol 2014;69:547",
                "kg/(kg/m2)"),
    "sarcopenia_fnih": (sarcopenia_fnih, ["DXDLALE", "DXDRALE", "DXDLLLE", "DXDRLLE", "BMXBMI", "RIAGENDR"],
                        "FNIH: ALM/BMI < 0.789 men, < 0.512 women", "0/1"),
    "fib4": (fib4, ["RIDAGEYR", "LBXSASSI", "LBXPLTSI", "LBXSATSI"], "Sterling RK et al. Hepatology 2006;43:1317", "index"),
    "steatosis_cap": (steatosis_cap, ["LUXCAPM"], "Eddowes PJ et al. Gastroenterology 2019;156:1717 (CAP >= 274)", "0/1"),
    "pta_better_ear": (pta_better_ear, ["AUXU500R", "AUXU500L"], "WHO 0.5/1/2/4 kHz pure-tone average, better ear",
                       "dB HL"),
    "hearing_loss": (hearing_loss, ["AUXU500R", "AUXU500L"], "PTA > 25 dB HL (WHO 1991 grades)", "0/1"),
    "cvd_selfreport": (cvd_selfreport, ["MCQ160B", "MCQ160C", "MCQ160D", "MCQ160E", "MCQ160F"],
                       "self-reported CHF, CHD, angina, MI or stroke", "0/1"),
    "kidney_stones": (kidney_stones, ["KIQ026"], "KIQ026 ever had kidney stones", "0/1"),
    "stress_ui": (stress_ui, ["KIQ042"], "KIQ042", "0/1"),
    "urge_ui": (urge_ui, ["KIQ044"], "KIQ044", "0/1"),
    "any_ui": (any_ui, ["KIQ042", "KIQ044", "KIQ046"], "any of stress / urge / non-stress leakage", "0/1"),
}


def add_derived(df, names):
    """Add the requested derived columns (in order); unknown names raise KeyError."""
    out = df.copy()
    for n in names:
        out[n] = DERIVED[n][0](out)
        if out.shape[1] % 50 == 0:
            out = out.copy()  # de-fragment
    return out.copy()
