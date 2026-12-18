#!/usr/bin/env python3
"""E3 data access: baseline amyloid / tau SUVR images of ADNI D people and their FastSurfer MNI segmentations.
Same person / baseline rules as scripts/build_adni_d_table.py. Functions only; no printing of individual data."""
import hashlib
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(next(p for p in ROOT.parents if (p / "shared/paths.py").exists()) / "shared"))
from paths import resolve, resolve_str  # noqa: E402,F401

REG_SHA = "85410cc26f4e7fa93a269f19584fa26139aa94b5447be80a17d210702784572e"


def baseline_scans() -> pd.DataFrame:
    reg_p = resolve("<REGISTRY>/role_registry.csv")
    assert hashlib.sha256(reg_p.read_bytes()).hexdigest() == REG_SHA, "registry hash mismatch"
    reg = pd.read_csv(reg_p)
    D = set(reg.loc[(reg.role == "D") & (reg.dataset == "ADNI"), "person"])
    m = pd.read_csv(resolve("<COHORT_DATA>/fm_continue_20261107/PETfoundation/ViT_MAE/manifests/pet_suvr_mean_clean.csv"),
                    usecols=["path", "dataset", "tracer", "subject_id", "image_id", "study_date"], low_memory=False)
    m = m[m.dataset == "ADNI"].copy()
    m["person"] = "ADNI::" + m.subject_id.astype(str)
    m = m[m.person.isin(D)]
    m["fam"] = m.tracer.map({"AV45": "amy", "FBB": "amy", "AV1451": "tau"})
    m = m[m.fam.notna()]
    m["image_id"] = m.image_id.astype(str).str.lstrip("I").str.replace(r"\.0$", "", regex=True)
    base = m.sort_values(["person", "fam", "study_date", "image_id"]).drop_duplicates(["person", "fam"]).copy()
    a = pd.read_csv(resolve("<COHORT_DATA>/ADdatasets/ADNI/ADNI_processed.csv"),
                    usecols=["Image ID", "Modality", "FastSurfer_MNI_Aparc_Path", "Matched_MRI_Image_ID"], low_memory=False)
    a["iid"] = a["Image ID"].astype(str).str.lstrip("I").str.replace(r"\.0$", "", regex=True)
    pet = a[a.Modality == "PET"].drop_duplicates("iid").set_index("iid")
    mri = a[a.Modality == "MRI"].drop_duplicates("iid").set_index("iid")
    seg = pet.FastSurfer_MNI_Aparc_Path.reindex(base.image_id).to_numpy()
    via = [mri.FastSurfer_MNI_Aparc_Path.get(str(int(v))) if pd.notna(v) else None
           for v in pet.Matched_MRI_Image_ID.reindex(base.image_id)]
    base["seg"] = [s if isinstance(s, str) else v for s, v in zip(seg, via)]
    base["img_path"] = [resolve_str(p) for p in base.path]
    base["seg_path"] = [resolve_str(s) if isinstance(s, str) else None for s in base.seg]
    base["img_ok"] = [Path(p).exists() for p in base.img_path]
    base["seg_ok"] = [isinstance(s, str) and Path(s).exists() for s in base.seg_path]
    key = pd.read_csv(ROOT / "data/adni_D_table_key.csv")  # person_code <-> registry person
    base["person_code"] = base.person.map(dict(zip(key.person, key.person_code)))
    return base.reset_index(drop=True)
