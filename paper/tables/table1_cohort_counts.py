#!/usr/bin/env python3
"""Table 1c: imaging cohorts used to re-test the published claims (the audit's CONF tables: experiments/4_published_claims/imaging_audit/data/C2 = internal
confirmation participants used by the audit, experiments/4_published_claims/imaging_audit/data/E = external cohorts; one row per person). Aggregates only,
counts below 10 suppressed. PET family listed when >= 10 people have its composite value; tracers listed when >= 10 people.
Run on a compute node (reads individual-level tables). Writes table1_cohorts.json and prints the aggregates."""
import json
from pathlib import Path

import pandas as pd

P3 = Path(__file__).resolve().parents[2]
NAME = {"A4LEARN": "A4/LEARN", "ADNI": "ADNI", "ADNI_DOD": "ADNI-DoD", "HABS": "HABS", "HABS_HD": "HABS-HD", "MCSA": "MCSA",
        "POINTER": "U.S. POINTER", "SCAN": "SCAN", "OASIS": "OASIS-3", "AIBL": "AIBL", "HABS_MK": "HABS MK-6240 sub-study"}
FAM = {"amyloid": "amyloid_cortical_composite_suvr", "tau": "tau_temporal_metaroi_suvr", "FDG": "fdg_metaroi_suvr"}


def sup(n):
    return int(n) if n >= 10 else "<10"


out, tot = [], {"internal": 0, "external": 0}
for role, d in (("internal", "C2"), ("external", "E")):
    for f in sorted((P3 / "experiments/4_published_claims/imaging_audit/data" / d).glob("*.csv")):
        if f.name.endswith("_key.csv"):
            continue
        D = pd.read_csv(f, low_memory=False)
        coh = f.stem
        n = len(D)
        tot[role] += n
        fams = {k: sup(int(D[c].notna().sum())) for k, c in FAM.items() if c in D}
        tr = {}
        for c in ("amyloid_tracer", "tau_tracer"):
            if c in D:
                vc = D[c].dropna().value_counts()
                tr[c] = {str(k): sup(int(v)) for k, v in vc.items() if v >= 10}
        dx = D["diagnosis"].value_counts(dropna=False) if "diagnosis" in D else pd.Series(dtype=int)
        row = dict(cohort=NAME.get(coh, coh), file=coh, role=role, people=n,
                   pet_people=fams, pet_families=[k for k, v in fams.items() if v != "<10" and v > 0], tracers=tr,
                   age_mean=round(float(D["age"].mean()), 1) if D["age"].notna().sum() >= 10 else None,
                   age_sd=round(float(D["age"].std()), 1) if D["age"].notna().sum() >= 10 else None,
                   women_pct=round(100 * float((D["sex"] == "Female").mean()), 1) if (D["sex"] == "Female").sum() >= 10 else None,
                   diagnosis={str(k): sup(int(v)) for k, v in dx.items()})
        out.append(row)
res = {"cohorts": out, "totals": {**tot, "all": tot["internal"] + tot["external"], "datasets": len(out)}}
(Path(__file__).resolve().parent / "table1_cohorts.json").write_text(json.dumps(res, indent=1))
for r in out:
    print(f"{r['cohort']:24s} {r['role']:8s} {r['people']:>5}  PET {r['pet_people']}  tracers {r['tracers']}  "
          f"age {r['age_mean']} ({r['age_sd']})  women {r['women_pct']}  dx {r['diagnosis']}")
print("totals", res["totals"])
