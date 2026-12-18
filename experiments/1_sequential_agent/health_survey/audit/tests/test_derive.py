"""Unit tests for lib/nh_derive.py (synthetic rows only; expected values computed independently by hand / with plain
arithmetic outside the library). Run: python -I -B tests/test_derive.py   (from experiments/1_sequential_agent/health_survey/audit)"""
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib"))
import nh_derive as D  # noqa: E402

FAILS = []


def close(name, got, exp, tol=1e-3):
    ok = (np.isnan(exp) and np.isnan(got)) if isinstance(exp, float) and np.isnan(exp) else abs(got - exp) <= tol
    if not ok:
        FAILS.append(f"{name}: got {got}, expected {exp}")


def row(**kw):
    return pd.DataFrame([kw])


# inflammation ratios
r = row(LBXPLTSI=250, LBDNENO=4.0, LBDLYMNO=2.0, LBDMONO=0.5, LBXRDW=13.0, LBXSAL=4.0, LBDHDDSI=1.25)
close("sii", D.sii(r)[0], 500.0)
close("nlr", D.nlr(r)[0], 2.0)
close("siri", D.siri(r)[0], 1.0)
close("rar", D.rar(r)[0], 3.25)
close("nhr", D.nhr(r)[0], 3.2)
close("sii_zero_lymph", D.sii(row(LBXPLTSI=250, LBDNENO=4.0, LBDLYMNO=0.0))[0], float("nan"))

# eGFR CKD-EPI 2021 (NKF calculator: 50 y woman, Scr 1.0 mg/dL -> 69)
close("egfr_f50", D.egfr_ckdepi2021(row(LBXSCR=1.0, RIDAGEYR=50, RIAGENDR=2, cycle_begin=2013))[0], 68.6335, 1e-3)
close("egfr_m60", D.egfr_ckdepi2021(row(LBXSCR=0.8, RIDAGEYR=60, RIAGENDR=1, cycle_begin=2013))[0], 101.3155, 1e-3)
close("egfr_cal1999", D.egfr_ckdepi2021(row(LBXSCR=1.0, RIDAGEYR=50, RIAGENDR=2, cycle_begin=1999))[0], 57.4363, 1e-3)
close("egfr_cal2005", D.egfr_ckdepi2021(row(LBXSCR=1.2, RIDAGEYR=70, RIAGENDR=1, cycle_begin=2005))[0], 67.9264, 1e-3)
close("uacr", D.uacr(row(URXUMA=30.0, URXUCR=100.0))[0], 30.0)
close("albuminuria", D.albuminuria(row(URXUMA=30.0, URXUCR=100.0))[0], 1.0)
close("ckd_low_egfr", D.ckd_kdigo(row(LBXSCR=2.0, RIDAGEYR=70, RIAGENDR=1, cycle_begin=2013, URXUMA=5, URXUCR=100))[0], 1.0)
close("ckd_none", D.ckd_kdigo(row(LBXSCR=0.8, RIDAGEYR=40, RIAGENDR=1, cycle_begin=2013, URXUMA=5, URXUCR=100))[0], 0.0)
close("ckd_unknown", D.ckd_kdigo(row(LBXSCR=0.8, RIDAGEYR=40, RIAGENDR=1, cycle_begin=2013))[0], float("nan"))
close("hyperuricemia_f", D.hyperuricemia(row(LBXSUA=6.5, RIAGENDR=2))[0], 1.0)
close("hyperuricemia_m", D.hyperuricemia(row(LBXSUA=6.5, RIAGENDR=1))[0], 0.0)

# glucose / lipids
close("homa", D.homa_ir(row(LBXGLU=100, LBXIN=10))[0], 1000 / 405)
close("tyg", D.tyg(row(LBXTR=150, LBXGLU=100))[0], 8.92266, 1e-4)
close("tyg_bmi", D.tyg_bmi(row(LBXTR=150, LBXGLU=100, BMXBMI=25))[0], 8.92266 * 25, 1e-3)
close("aip", D.aip(row(LBDTRSI=1.5, LBDHDDSI=1.0))[0], 0.17609, 1e-4)
close("nhhr", D.nhhr(row(LBXTC=200, LBDHDD=50))[0], 3.0)
close("mets_ir", D.mets_ir(row(LBXGLU=100, LBXTR=150, BMXBMI=25, LBDHDD=50))[0],
      math.log(350) * 25 / math.log(50), 1e-6)
close("diab_a1c", D.diabetes_ada(row(DIQ010=2, LBXGH=6.6, LBXGLU=95))[0], 1.0)
close("diab_none", D.diabetes_ada(row(DIQ010=2, DIQ050=2, DIQ070=2, LBXGH=5.0, LBXGLU=90))[0], 0.0)
close("diab_selfrep", D.diabetes_ada(row(DIQ010=1))[0], 1.0)
close("prediab", D.prediabetes_ada(row(DIQ010=2, LBXGH=6.0, LBXGLU=95))[0], 1.0)
close("prediab_if_diab", D.prediabetes_ada(row(DIQ010=1, LBXGH=6.0))[0], float("nan"))

# blood pressure, anthropometry
bp = row(BPXSY1=120, BPXSY2=124, BPXSY3=0, BPXDI1=80, BPXDI2=0, BPXDI3=78, RIDAGEYR=50)
close("sbp_mean_zero_missing", D.sbp_mean(bp)[0], 122.0)
close("dbp_mean_zero_missing", D.dbp_mean(bp)[0], 79.0)
close("epwv", D.epwv(row(RIDAGEYR=50, BPXSY1=120, BPXDI1=80))[0], 8.08268, 1e-4)
close("htn_meas", D.hypertension_jnc7(row(BPXSY1=150, BPXDI1=85, BPQ020=2))[0], 1.0)
close("htn_none", D.hypertension_jnc7(row(BPXSY1=118, BPXDI1=70, BPQ020=2, BPQ050A=2))[0], 0.0)
close("wwi", D.wwi(row(BMXWAIST=100, BMXWT=81))[0], 11.11111, 1e-4)
close("vai_m", D.vai(row(BMXWAIST=100, BMXBMI=30, LBDTRSI=1.5, LBDHDDSI=1.0, RIAGENDR=1))[0], 1.9856, 1e-4)
close("lap_f", D.lap(row(BMXWAIST=90, LBDTRSI=2.0, RIAGENDR=2))[0], 64.0)
close("gnri_cap", D.gnri(row(LBXSAL=4.0, BMXWT=60, BMXHT=160, RIAGENDR=2))[0], 1.489 * 40 + 41.7, 1e-6)
close("obesity", D.obesity_who(row(BMXBMI=30.0))[0], 1.0)
ms = row(RIAGENDR=1, BMXWAIST=105, LBXTR=160, LBDHDD=45, BPXSY1=120, BPXDI1=70, LBXGLU=105)
close("mets3", D.metabolic_syndrome_atp3(ms)[0], 1.0)
ms2 = row(RIAGENDR=1, BMXWAIST=95, LBXTR=100, LBDHDD=45, BPXSY1=120, BPXDI1=70, LBXGLU=105)
close("mets1", D.metabolic_syndrome_atp3(ms2)[0], 0.0)

# PHQ-9, smoking, education
items = {f"DPQ0{i}0": 1 for i in range(1, 10)}
items["DPQ090"] = 2
close("phq_total", D.phq9_total(row(**items))[0], 10.0)
close("phq_dep", D.depression_phq9(row(**items))[0], 1.0)
items["DPQ050"] = 9
close("phq_dontknow", D.phq9_total(row(**items))[0], float("nan"))
close("smk_never", D.smoking_status(row(SMQ020=2))[0], 0.0)
close("smk_former", D.smoking_status(row(SMQ020=1, SMQ040=3))[0], 1.0)
close("smk_current", D.smoking_status(row(SMQ020=1, SMQ040=2))[0], 2.0)
close("smk_refused", D.smoking_status(row(SMQ020=7))[0], float("nan"))
close("edu_adult", D.education3(row(DMDEDUC2=4, RIDAGEYR=40))[0], 2.0)
close("edu_young_hr", D.education3(row(RIDAGEYR=15, DMDHREDU=3))[0], 1.0)
close("edu_young_hz", D.education3(row(RIDAGEYR=15, DMDHREDZ=1))[0], 0.0)
close("edu_refused", D.education3(row(DMDEDUC2=7, RIDAGEYR=40))[0], float("nan"))

# physical activity (GPAQ), vitamin D, sarcopenia, liver, hearing, conditions
pa = row(PAQ605=1, PAQ610=2, PAD615=60, PAQ620=2, PAQ635=1, PAQ640=5, PAD645=30, PAQ650=2, PAQ665=1, PAQ670=3, PAD675=40)
close("pa_met", D.pa_met_min_week(pa)[0], 8 * 120 + 4 * 120 + 4 * 150)
close("vitd_old", D.vitd_nmol(row(LBDVIDMS=45.0))[0], 45.0)
close("vitd_def", D.vitd_deficient(row(LBXVIDMS=60.0))[0], 0.0)
close("alm_bmi", D.alm_bmi(row(DXDLALE=3000, DXDRALE=3000, DXDLLLE=9000, DXDRLLE=9000, BMXBMI=30))[0], 0.8)
close("sarc_m", D.sarcopenia_fnih(row(DXDLALE=3000, DXDRALE=3000, DXDLLLE=9000, DXDRLLE=9000, BMXBMI=30, RIAGENDR=1))[0], 0.0)
close("fib4", D.fib4(row(RIDAGEYR=50, LBXSASSI=30, LBXPLTSI=250, LBXSATSI=25))[0], 50 * 30 / (250 * 5))
close("cap", D.steatosis_cap(row(LUXCAPM=280))[0], 1.0)
hear = row(AUXU500R=20, AUXU1K1R=20, AUXU2KR=30, AUXU4KR=50, AUXU500L=10, AUXU1K1L=10, AUXU2KL=20, AUXU4KL=40)
close("pta", D.pta_better_ear(hear)[0], 20.0)
close("hearing_loss", D.hearing_loss(hear)[0], 0.0)
close("cvd", D.cvd_selfreport(row(MCQ160B=2, MCQ160C=2, MCQ160D=2, MCQ160E=1, MCQ160F=2))[0], 1.0)
close("any_ui", D.any_ui(row(KIQ042=2, KIQ044=1, KIQ046=2))[0], 1.0)
close("stones_dk", D.kidney_stones(row(KIQ026=9))[0], float("nan"))

# registry integrity
for name, (fn, req, ref, unit) in D.DERIVED.items():
    if not (callable(fn) and req and ref and unit):
        FAILS.append(f"registry {name}")

n = 70
print(f"derive tests: {'ALL PASS' if not FAILS else 'FAIL'}; registry {len(D.DERIVED)} entries")
for f in FAILS:
    print("  ", f)
sys.exit(1 if FAILS else 0)
