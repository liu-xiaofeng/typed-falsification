#!/usr/bin/env python3
"""Null tables for the POPPER Type-I experiment.

The OUTCOME block (diagnosis, cognition at the anchor date, cognitive slopes, follow-up, progression) is permuted
jointly at person level (rows of the block shuffled together, so outcomes keep their mutual correlations);
the EXPOSURE block (imaging phenotypes, tracer, scan timing) and the covariates (age, sex, education, APOE4) stay with
the person. Single cohort (ADNI), so 'within cohort' = whole table.
=> every association between {imaging, demographics, APOE4} and {diagnosis, cognition, decline} is null;
   associations inside a block (amyloid-tau, APOE4-amyloid, age-hippocampus, MMSE-CDR-SB) are kept.

Writes data/null_tables/perm_XX/{adni_pet_cohort.csv, metadata.json} (POPPER DiscoveryBench-style loader input).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTCOMES = ["diagnosis", "mmse", "cdr_sb", "cdr_global", "adas_cog13", "mmse_slope_per_year", "cdr_sb_slope_per_year",
            "adas_cog13_slope_per_year", "followup_years", "n_followup_visits", "progressed_to_worse_diagnosis"]
PERMS = range(1, 11)
DESC = ("One row per participant of an Alzheimer's disease research cohort: demographics, APOE genotype, baseline "
        "amyloid, tau and FDG PET summary and regional SUVRs, MRI hippocampal volume, clinical diagnosis and "
        "cognitive scores at the anchor date, and longitudinal change in cognition.")


def main() -> int:
    t = pd.read_csv(DATA / "adni_D_table.csv")
    cols = json.load(open(DATA / "adni_D_columns.json"))
    assert set(OUTCOMES) <= set(t.columns)
    meta = {"domain": "neuroscience",
            "datasets": [{"name": "adni_pet_cohort.csv", "description": DESC,
                          "columns": {"raw": [{"name": c, "description": cols[c]} for c in t.columns]}}]}
    for k in PERMS:
        rng = np.random.default_rng(1000 + k)
        idx = rng.permutation(len(t))
        p = t.copy()
        p[OUTCOMES] = t[OUTCOMES].iloc[idx].to_numpy()
        d = DATA / "null_tables" / f"perm_{k:02d}"
        d.mkdir(parents=True, exist_ok=True)
        p.to_csv(d / "adni_pet_cohort.csv", index=False)
        json.dump(meta, open(d / "metadata.json", "w"), indent=1)
        r = p[["tau_temporal_metaroi_suvr", "mmse"]].dropna().corr(method="spearman").iloc[0, 1]
        print(f"perm {k:02d}: tau-MMSE spearman {r:+.3f}; fixed points {(idx == np.arange(len(t))).sum()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
