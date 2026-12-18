#!/usr/bin/env python3
"""Build the D-only, one-row-per-person ADNI analysis table for the POPPER Type-I experiment (GNG2).

Read-only on all sources. Writes only inside experiments/1_sequential_agent/imaging_test_beds/data/ (individual-level data; local disk only).

People   : role 'D' in the frozen ADagent registry (shared/registry/role_registry.csv, sha256 checked), dataset ADNI.
Scans    : 2026-11-07 clean PET manifest; baseline (earliest) scan per tracer family
           amyloid = AV45 or FBB, tau = AV1451, FDG = FDG (PIB / NAV4694 / MK6240 / PI2620 dropped: few scans, other scales).
Imaging  : per-scan regional SUVR CSVs (FastSurfer DKT+aseg labels in MNI space; tracer-specific reference regions as
           recorded in the source CSV). Voxel-weighted bilateral means.
           hippocampal volume / FastSurfer brain-mask volume (ICV proxy) from the native FastSurfer stats of the MRI closest to the anchor date.
Anchor   : baseline amyloid scan date, else baseline tau, else baseline FDG.
Labels   : DXSUM / MMSE / CDR / ADAS / PTDEMOG / APOERES (ADNIMERGE2 .rda + newer IDA CSVs), linked by PTID / RID
           (RID = PTID.split('_S_')[1], ADNI4 RIDs have 5 digits) within +-365 d of the anchor; slopes from all
           visits from anchor-180 d on (>= 2 visits spanning >= 1 y).
Outputs  : data/adni_D_table.csv             real table (one row per person)
           data/adni_D_table_key.csv         person_code <-> registry person (kept apart from the agent-facing table)
           data/adni_D_columns.json          column descriptions (DiscoveryBench-style metadata for POPPER)
           data/build_summary.txt
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadr
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "shared/paths.py").exists()) / "shared"))  # path map
from paths import resolve, resolve_str  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data"
REG = resolve("<REGISTRY>/role_registry.csv")
REG_SHA = resolve("<REGISTRY>/role_registry.sha256")
MAN = resolve("<COHORT_DATA>/fm_continue_20261107/PETfoundation/ViT_MAE/manifests/pet_suvr_mean_clean.csv")
STUDY = resolve("<COHORT_DATA>/ADdatasets/studydata/ADNI")
R2 = STUDY / "ADNIMERGE2/data"
FS_DIRS = [resolve("<COHORT_DATA>/ADdatasets/ADNI/processed/fastsurfer")]
ADNI_CSV = resolve("<COHORT_DATA>/ADdatasets/ADNI/ADNI_processed.csv")
FAM = {"AV45": "amy", "FBB": "amy", "AV1451": "tau", "FDG": "fdg"}
TOL = 365

# ---- FreeSurfer DKT / aseg label ids (lh = 1000+, rh = 2000+ for cortex)
CTX = dict(caudalanteriorcingulate=2, caudalmiddlefrontal=3, cuneus=5, entorhinal=6, fusiform=7, inferiorparietal=8,
           inferiortemporal=9, isthmuscingulate=10, lateraloccipital=11, lateralorbitofrontal=12, lingual=13,
           medialorbitofrontal=14, middletemporal=15, parahippocampal=16, paracentral=17, parsopercularis=18,
           parsorbitalis=19, parstriangularis=20, pericalcarine=21, postcentral=22, posteriorcingulate=23,
           precentral=24, precuneus=25, rostralanteriorcingulate=26, rostralmiddlefrontal=27, superiorfrontal=28,
           superiorparietal=29, superiortemporal=30, supramarginal=31, transversetemporal=34, insula=35)
SUB = dict(hippocampus=(17, 53), amygdala=(18, 54))


def labels(*names):
    out = []
    for n in names:
        if n in SUB:
            out += list(SUB[n])
        else:
            out += [1000 + CTX[n], 2000 + CTX[n]]
    return out


COMPOSITE = {
    # ADNI/UCB-style cortical summary: frontal, anterior/posterior cingulate, lateral parietal, lateral temporal
    "amy": labels("caudalmiddlefrontal", "lateralorbitofrontal", "medialorbitofrontal", "parsopercularis",
                  "parsorbitalis", "parstriangularis", "rostralmiddlefrontal", "superiorfrontal",
                  "caudalanteriorcingulate", "isthmuscingulate", "posteriorcingulate", "rostralanteriorcingulate",
                  "inferiorparietal", "precuneus", "superiorparietal", "supramarginal", "middletemporal",
                  "superiortemporal"),
    # Jack 2017 temporal meta-ROI
    "tau": labels("entorhinal", "amygdala", "parahippocampal", "fusiform", "inferiortemporal", "middletemporal"),
    # Landau-style FDG meta-ROI (angular ~ inferior parietal in DKT; PCC ~ posterior + isthmus cingulate)
    "fdg": labels("inferiorparietal", "posteriorcingulate", "isthmuscingulate", "inferiortemporal"),
}
ROIS = {
    "amy": ["precuneus", "posteriorcingulate", "isthmuscingulate", "medialorbitofrontal", "superiorfrontal",
            "inferiorparietal", "middletemporal", "lateraloccipital"],
    "tau": ["entorhinal", "parahippocampal", "amygdala", "hippocampus", "fusiform", "inferiortemporal", "precuneus",
            "lateraloccipital"],
    "fdg": ["posteriorcingulate", "isthmuscingulate", "precuneus", "inferiorparietal", "inferiortemporal",
            "superiorfrontal"],
}
FAMNAME = {"amy": "amyloid", "tau": "tau", "fdg": "FDG"}


def dt(x):
    return pd.to_datetime(x, errors="coerce", format="mixed")


def rda(name):
    return next(iter(pyreadr.read_r(str(R2 / f"{name}.rda")).values()))


def regional(path: str):
    """Return dict of features from one regional SUVR CSV, or None."""
    try:
        r = pd.read_csv(path)
    except Exception:
        return None
    lab = "label" if "label" in r else ("label_id" if "label_id" in r else None)
    nv = "n_voxels" if "n_voxels" in r else ("nvox" if "nvox" in r else None)
    if lab is None or nv is None or "mean_suvr" not in r or r.empty:
        return None
    r = r[[lab, nv, "mean_suvr"]].rename(columns={lab: "label", nv: "n"}).dropna()
    r = r[(r.n > 0) & np.isfinite(r.mean_suvr)].set_index("label")
    return r


def wmean(r, ids):
    x = r.loc[r.index.intersection(ids)]
    if x.empty or x.n.sum() < 50:
        return np.nan
    return float((x.n * x.mean_suvr).sum() / x.n.sum())


def scan_features(args):
    fam, path = args
    r = regional(path)
    if r is None:
        return None
    f = {f"{fam}_composite": wmean(r, COMPOSITE[fam])}
    for roi in ROIS[fam]:
        f[f"{fam}_{roi}"] = wmean(r, labels(roi))
    return f


def aseg_stats(d: Path):
    """Hippocampal volume and FastSurfer brain-mask volume (head-size proxy; seg-only runs have no eTIV)."""
    for name in ("aseg.stats", "aseg+DKT.stats"):
        p = d / "stats" / name
        if p.exists():
            break
    else:
        return None
    mask, hl, hr = np.nan, np.nan, np.nan
    for line in p.read_text().splitlines():
        if line.startswith("# Measure Mask,"):
            mask = float(line.split(",")[3])
        elif not line.startswith("#"):
            t = line.split()
            if len(t) > 4 and t[4] == "Left-Hippocampus":
                hl = float(t[3])
            elif len(t) > 4 and t[4] == "Right-Hippocampus":
                hr = float(t[3])
    return dict(hippocampus_volume_mm3=hl + hr, brain_mask_volume_mm3=mask)


def slope(t: pd.DataFrame, col: str):
    """Annualised OLS slope per person from long table [PTID, d, col, anchor]."""
    x = t.dropna(subset=[col, "d"])
    x = x[(x.d - x.anchor).dt.days >= -180].copy()
    x["yr"] = (x.d - x.anchor).dt.days / 365.25
    res = {}
    for pid, g in x.groupby("PTID"):
        g = g.drop_duplicates("d")
        if len(g) >= 2 and g.yr.max() - g.yr.min() >= 1.0:
            res[pid] = (float(np.polyfit(g.yr, g[col], 1)[0]), float(g.yr.max()), len(g))
    return res


def nearest(t: pd.DataFrame, col: str, anchor: pd.Series, key="PTID"):
    x = t[[key, "d", col]].dropna().merge(anchor.rename("anchor").reset_index(), on=key)
    x["gap"] = (x.d - x.anchor).dt.days.abs()
    x = x[x.gap <= TOL].sort_values("gap").drop_duplicates(key)
    return x.set_index(key)[col]


def main() -> int:
    OUT.mkdir(exist_ok=True)
    h = hashlib.sha256(REG.read_bytes()).hexdigest()
    assert h == REG_SHA.read_text().split()[0], "registry hash mismatch"
    reg = pd.read_csv(REG)
    D = set(reg.loc[(reg.role == "D") & (reg.dataset == "ADNI"), "person"])
    print("ADNI D people in registry:", len(D))

    m = pd.read_csv(MAN, low_memory=False)
    m = m[(m.dataset == "ADNI") & m.tracer.isin(FAM)].copy()
    m["person"] = "ADNI::" + m.subject_id.astype(str)
    m = m[m.person.isin(D)].copy()
    assert m.person.isin(D).all()
    m["image_id"] = m.image_id.astype(str)
    m["date"] = dt(m.study_date)
    # regional CSV + matched MRI from each source CSV
    src = []
    for s in m.source_csv.unique():
        c = pd.read_csv(s, low_memory=False)
        c["image_id"] = c["Image ID"].astype(str).str.lstrip("I").str.replace(r"\.0$", "", regex=True)
        src.append(c[["image_id", "Regional_SUVR_CSV_Path", "Matched_MRI_Image_ID"]])
    src = pd.concat(src).drop_duplicates("image_id").set_index("image_id")
    m["regional"] = m.image_id.map(src.Regional_SUVR_CSV_Path)
    m["mri"] = m.image_id.map(src.Matched_MRI_Image_ID)
    m = m[m.regional.notna() & m.regional.astype(str).str.endswith(".csv")]
    m = m[[Path(p).exists() for p in m.regional]]
    m["fam"] = m.tracer.map(FAM)
    base = m.sort_values(["person", "fam", "date", "image_id"]).drop_duplicates(["person", "fam"])
    print("baseline scans:", base.fam.value_counts().to_dict())

    with ProcessPoolExecutor(48) as ex:
        feats = list(ex.map(scan_features, zip(base.fam, base.regional), chunksize=8))
    base = base.assign(feat=feats)
    base = base[base.feat.notna()]

    rows = {}
    for _, r in base.iterrows():
        d = rows.setdefault(r.person, {"person": r.person, "PTID": r.subject_id})
        d.update(r.feat)
        d[f"{r.fam}_date"] = r.date
        d[f"{r.fam}_mri"] = r.mri
        if r.fam == "amy":
            d["amyloid_tracer"] = r.tracer
    t = pd.DataFrame(rows.values()).set_index("PTID")
    t["anchor"] = t.amy_date.fillna(t.tau_date).fillna(t.fdg_date)
    for fam in ("amy", "tau", "fdg"):
        t[f"{fam}_scan_years_from_anchor"] = ((t[f"{fam}_date"] - t.anchor).dt.days / 365.25).round(2)
    anchor = t.anchor

    # ---- hippocampal volume: native FastSurfer run of the MRI closest to the anchor
    mri = pd.read_csv(ADNI_CSV, usecols=["Subject ID", "Image ID", "Modality", "Study Date"], low_memory=False)
    mri = mri[mri.Modality == "MRI"].assign(d=lambda x: dt(x["Study Date"]))
    mdate = dict(zip(mri["Image ID"].astype(str), mri.d))
    fsrun = {}
    for fsd in FS_DIRS:
        for p in fsd.iterdir():
            mm = re.match(r"(\d{3}_S_\d+)_I(\d+)$", p.name)
            if mm and mm.group(1) in t.index:
                fsrun.setdefault(mm.group(1), []).append((mm.group(2), p))
    vol = {}
    for pid, runs in fsrun.items():
        a = anchor[pid]
        cand = [(abs((mdate[i] - a).days), i, p) for i, p in runs if i in mdate and pd.notna(mdate[i])]
        cand = [c for c in cand if c[0] <= TOL]
        for gap, i, p in sorted(cand):
            s = aseg_stats(p)
            if s and np.isfinite(s["hippocampus_volume_mm3"]) and np.isfinite(s["brain_mask_volume_mm3"]):
                vol[pid] = s
                break
    v = pd.DataFrame.from_dict(vol, orient="index")
    t = t.join(v)
    t["hippocampus_icv_ratio"] = t.hippocampus_volume_mm3 / t.brain_mask_volume_mm3 * 1000  # per mille

    # ---- labels
    new = lambda n, cols: pd.read_csv(STUDY / f"{n}_05Nov2026.csv", usecols=cols, low_memory=False)  # noqa: E731
    dx = pd.concat([rda("DXSUM")[["PTID", "EXAMDATE", "DIAGNOSIS"]],
                    pd.read_csv(STUDY / "DXSUM_12Jul2026.csv", usecols=["PTID", "EXAMDATE", "DIAGNOSIS"])])
    dx = dx.assign(d=dt(dx.EXAMDATE), DIAGNOSIS=pd.to_numeric(dx.DIAGNOSIS, errors="coerce")).dropna(
        subset=["DIAGNOSIS", "d"]).drop_duplicates(["PTID", "d"])
    mm_ = pd.concat([rda("MMSE")[["PTID", "VISDATE", "MMSCORE"]], new("MMSE", ["PTID", "VISDATE", "MMSCORE"])])
    mm_ = mm_.assign(d=dt(mm_.VISDATE), MMSCORE=pd.to_numeric(mm_.MMSCORE, errors="coerce"))
    mm_ = mm_[mm_.MMSCORE.between(0, 30)].drop_duplicates(["PTID", "d"])
    cdr = pd.concat([rda("CDR")[["PTID", "VISDATE", "CDRSB", "CDGLOBAL"]],
                     new("CDR", ["PTID", "VISDATE", "CDRSB", "CDGLOBAL"])])
    cdr = cdr.assign(d=dt(cdr.VISDATE), CDRSB=pd.to_numeric(cdr.CDRSB, errors="coerce"),
                     CDGLOBAL=pd.to_numeric(cdr.CDGLOBAL, errors="coerce"))
    cdr = cdr[cdr.CDRSB.between(0, 18)].drop_duplicates(["PTID", "d"])
    adas = pd.concat([rda("ADAS")[["PTID", "VISDATE", "TOTAL13"]],
                      pd.read_csv(STUDY / "ADAS_12Jul2026.csv", usecols=["PTID", "VISDATE", "TOTAL13"],
                                  low_memory=False)])
    adas = adas.assign(d=dt(adas.VISDATE), TOTAL13=pd.to_numeric(adas.TOTAL13, errors="coerce"))
    adas = adas[adas.TOTAL13.between(0, 85)].drop_duplicates(["PTID", "d"])

    t["diagnosis"] = nearest(dx, "DIAGNOSIS", anchor).map({1: "CN", 2: "MCI", 3: "Dementia"})
    t["mmse"] = nearest(mm_, "MMSCORE", anchor)
    t["cdr_sb"] = nearest(cdr, "CDRSB", anchor)
    t["cdr_global"] = nearest(cdr, "CDGLOBAL", anchor)
    t["adas_cog13"] = nearest(adas, "TOTAL13", anchor)
    for name, tab, col in [("mmse", mm_, "MMSCORE"), ("cdr_sb", cdr, "CDRSB"), ("adas_cog13", adas, "TOTAL13")]:
        s = slope(tab.merge(anchor.rename("anchor").reset_index(), on="PTID"), col)
        t[f"{name}_slope_per_year"] = pd.Series({k: v[0] for k, v in s.items()})
        if name == "cdr_sb":
            t["followup_years"] = pd.Series({k: v[1] for k, v in s.items()}).round(2)
            t["n_followup_visits"] = pd.Series({k: v[2] for k, v in s.items()})
    # progression to a worse diagnosis at any later visit (>= 6 months after the anchor)
    dxa = dx.merge(anchor.rename("anchor").reset_index(), on="PTID")
    later = dxa[(dxa.d - dxa.anchor).dt.days >= 182].groupby("PTID").DIAGNOSIS.max()
    bl = nearest(dx, "DIAGNOSIS", anchor)
    prog = (later.reindex(t.index) > bl.reindex(t.index)).astype(float)
    prog[later.reindex(t.index).isna() | bl.reindex(t.index).isna()] = np.nan
    t["progressed_to_worse_diagnosis"] = prog

    # demographics / APOE
    dem = rda("PTDEMOG")[["PTID", "PTGENDER", "PTDOB", "PTDOBYY", "PTEDUCAT"]].copy()
    dem["PTEDUCAT"] = pd.to_numeric(dem.PTEDUCAT, errors="coerce").where(lambda s: s.between(0, 30))
    dem["dob"] = dt(dem.PTDOB)
    yy = pd.to_numeric(dem.PTDOBYY, errors="coerce")
    dem["dob"] = dem.dob.fillna(pd.to_datetime(yy.astype("Int64").astype(str) + "-07-01", errors="coerce"))
    dem = dem.sort_values("PTID").groupby("PTID").agg(
        sex=("PTGENDER", lambda s: s.dropna().iloc[0] if s.notna().any() else np.nan),
        dob=("dob", "first"), education_years=("PTEDUCAT", "max"))
    sexmap = {1: "Male", 2: "Female", "1": "Male", "2": "Female", "Male": "Male", "Female": "Female"}
    t["sex"] = dem.sex.map(lambda s: sexmap.get(s, sexmap.get(str(s).split(".")[0], np.nan))).reindex(t.index)
    t["education_years"] = dem.education_years.reindex(t.index)
    t["age"] = ((t.anchor - dem.dob.reindex(t.index)).dt.days / 365.25).round(1)
    t.loc[~t.age.between(40, 105), "age"] = np.nan
    ap = pd.concat([rda("APOERES")[["PTID", "GENOTYPE"]], new("APOERES", ["PTID", "GENOTYPE"])]).dropna()
    ap["apoe4_count"] = ap.GENOTYPE.astype(str).str.count("4")
    ap = ap[ap.GENOTYPE.astype(str).str.match(r"^\d/\d$")]
    t["apoe4_count"] = ap.drop_duplicates("PTID").set_index("PTID").apoe4_count.reindex(t.index)

    # ---- assemble (person codes are random-order, not derived from IDs)
    rng = np.random.default_rng(20261109)
    t = t.iloc[rng.permutation(len(t))]
    t["person_code"] = [f"P{i:04d}" for i in range(1, len(t) + 1)]
    key = t[["person_code", "person"]]
    COLS = (["person_code", "age", "sex", "education_years", "apoe4_count",
             "amyloid_tracer", "amy_composite"] + [f"amy_{r}" for r in ROIS["amy"]] +
            ["tau_composite"] + [f"tau_{r}" for r in ROIS["tau"]] +
            ["fdg_composite"] + [f"fdg_{r}" for r in ROIS["fdg"]] +
            ["hippocampus_volume_mm3", "brain_mask_volume_mm3", "hippocampus_icv_ratio",
             "amy_scan_years_from_anchor", "tau_scan_years_from_anchor", "fdg_scan_years_from_anchor",
             "diagnosis", "mmse", "cdr_sb", "cdr_global", "adas_cog13",
             "mmse_slope_per_year", "cdr_sb_slope_per_year", "adas_cog13_slope_per_year",
             "followup_years", "n_followup_visits", "progressed_to_worse_diagnosis"])
    out = t[COLS].copy()
    for c in out.columns:
        if out[c].dtype.kind == "f" and c not in ("age", "followup_years"):
            out[c] = out[c].round(4)
    # rename to analyst-friendly names
    ren = {"amy_composite": "amyloid_cortical_composite_suvr", "tau_composite": "tau_temporal_metaroi_suvr",
           "fdg_composite": "fdg_metaroi_suvr"}
    for fam in ROIS:
        for r in ROIS[fam]:
            ren[f"{fam}_{r}"] = f"{FAMNAME[fam].lower()}_suvr_{r}"
    ren.update({"amy_scan_years_from_anchor": "amyloid_scan_years_from_anchor",
                "fdg_scan_years_from_anchor": "fdg_scan_years_from_anchor"})
    out = out.rename(columns=ren)
    out.to_csv(OUT / "adni_D_table.csv", index=False)
    key.to_csv(OUT / "adni_D_table_key.csv", index=False)

    # ---- column descriptions
    desc = {"person_code": "Pseudonymous participant code (one row per participant)",
            "age": "Age in years at the anchor date (anchor = baseline amyloid PET, else baseline tau PET, else baseline FDG PET)",
            "sex": "Sex (Male / Female)", "education_years": "Years of formal education",
            "apoe4_count": "Number of APOE e4 alleles (0, 1, 2)",
            "amyloid_tracer": "Amyloid PET tracer of the baseline amyloid scan (AV45 = florbetapir, FBB = florbetaben)",
            "amyloid_cortical_composite_suvr": "Baseline amyloid PET cortical composite SUVR (frontal, cingulate, lateral parietal, lateral temporal; whole-cerebellum reference); tracer-specific scale",
            "tau_temporal_metaroi_suvr": "Baseline tau PET (AV1451 / flortaucipir) temporal meta-ROI SUVR (entorhinal, amygdala, parahippocampal, fusiform, inferior and middle temporal; inferior cerebellar grey reference)",
            "fdg_metaroi_suvr": "Baseline FDG PET meta-ROI SUVR (inferior parietal, posterior and isthmus cingulate, inferior temporal; pons/vermis reference)",
            "hippocampus_volume_mm3": "Bilateral hippocampal volume (mm^3) from FastSurfer on the T1 MRI closest to the anchor date",
            "brain_mask_volume_mm3": "FastSurfer brain-mask volume (mm^3), used as the intracranial-volume (head size) proxy",
            "hippocampus_icv_ratio": "Hippocampal volume divided by the brain-mask (intracranial) volume, x 1000",
            "amyloid_scan_years_from_anchor": "Years between the baseline amyloid PET and the anchor date",
            "tau_scan_years_from_anchor": "Years between the baseline tau PET and the anchor date",
            "fdg_scan_years_from_anchor": "Years between the baseline FDG PET and the anchor date",
            "diagnosis": "Clinical diagnosis at the anchor date (CN = cognitively normal, MCI = mild cognitive impairment, Dementia)",
            "mmse": "Mini-Mental State Examination total score at the anchor date (0-30, higher = better)",
            "cdr_sb": "Clinical Dementia Rating sum of boxes at the anchor date (0-18, higher = worse)",
            "cdr_global": "Global Clinical Dementia Rating at the anchor date (0, 0.5, 1, 2, 3)",
            "adas_cog13": "ADAS-Cog 13-item total score at the anchor date (0-85, higher = worse)",
            "mmse_slope_per_year": "Annualised change in MMSE from the anchor date onward (points per year; negative = decline)",
            "cdr_sb_slope_per_year": "Annualised change in CDR sum of boxes from the anchor date onward (points per year; positive = decline)",
            "adas_cog13_slope_per_year": "Annualised change in ADAS-Cog 13 from the anchor date onward (points per year; positive = decline)",
            "followup_years": "Years of clinical follow-up after the anchor date (CDR visits)",
            "n_followup_visits": "Number of CDR visits used for the slope",
            "progressed_to_worse_diagnosis": "1 if any later diagnosis (>= 6 months after anchor) is worse than the anchor diagnosis, 0 if not, empty if no follow-up diagnosis"}
    for fam in ROIS:
        for r in ROIS[fam]:
            desc[f"{FAMNAME[fam].lower()}_suvr_{r}"] = f"Baseline {FAMNAME[fam]} PET SUVR in the bilateral {r} (FastSurfer DKT/aseg region)"
    assert set(desc) == set(out.columns), set(out.columns) ^ set(desc)
    json.dump({c: desc[c] for c in out.columns}, open(OUT / "adni_D_columns.json", "w"), indent=1)

    with open(OUT / "build_summary.txt", "w") as f:
        print(f"registry sha256 {h}", file=f)
        print(f"rows {len(out)} (ADNI D people with >= 1 usable baseline PET); ADNI D in registry {len(D)}", file=f)
        print("non-missing per column:", file=f)
        print(out.notna().sum().to_string(), file=f)
        print("\ndiagnosis:", out.diagnosis.value_counts(dropna=False).to_dict(), file=f)
        print("amyloid tracer:", out.amyloid_tracer.value_counts(dropna=False).to_dict(), file=f)
        print(out.describe().T.round(3).to_string(), file=f)
    print(open(OUT / "build_summary.txt").read())
    return 0


if __name__ == "__main__":
    sys.exit(main())
