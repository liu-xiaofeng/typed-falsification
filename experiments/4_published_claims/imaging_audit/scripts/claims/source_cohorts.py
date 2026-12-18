#!/usr/bin/env python3
"""Final source-cohort set per T-claim paper (public text; decided 2026-11-17 before any C2 / E data are touched).
source = abstract-named cohorts U full-text (methods) cohorts after manual review of every regex hit; papers without a
usable PMC body and without an abstract-named cohort -> ADNI (decision of the corresponding author 2026-11-17).
Manual review: every hit snippet was read (lit/cohort_evidence.jsonl); FALSE_POS lists the hits that do not mean the
paper used that cohort's participants. Papers with a body and no hit were checked by their recruitment sentences: all
use cohorts outside our 11 (single-centre clinics, trials, BioFINDER, TRIAD, AMYPAD, WRAP, BLSA, Rotterdam, ...).
Writes lit/source_cohorts.csv (per PMID) and lit/t_claims_sources.csv (per claim)."""
import json
import sys
from pathlib import Path

import pandas as pd

sys.dont_write_bytecode = True
F3 = Path(__file__).resolve().parents[2]
OURS = ["ADNI", "ADNI_DOD", "SCAN", "HABS_HD", "POINTER", "MCSA", "HABS", "A4LEARN", "OASIS", "AIBL", "HABS_MK"]
FALSE_POS = {  # (pmid, cohort): reason
    ("28138509", "ADNI"): "J-ADNI (Japanese ADNI) quantification method, not ADNI data",
    ("39690275", "ADNI"): "J-ADNI PET Core visual-read criteria, not ADNI data",
    ("39966925", "ADNI"): "MRI acquired following the ADNI MR protocol, not ADNI data",
    ("41437118", "ADNI"): "sample size informed by ADNI, not ADNI data",
    ("29036824", "OASIS"): "Washington University Clinical Dementia Rating scale (instrument name)",
    ("35351867", "OASIS"): "plasma assay run at Washington University (laboratory)",
    ("40883967", "OASIS"): "plasma assay run at Washington University for BioFINDER (laboratory)",
    ("31538428", "HABS"): "FreeSurfer credit (Martinos Center, MGH)",
    ("35796269", "HABS"): "FreeSurfer credit (MGH)",
    ("40257609", "HABS"): "test material credit (MGH figures)",
}
INSTITUTION_EXTRA = {"HABS": ["HABS_MK"]}   # MGH / Harvard samples: HABS_MK is a Harvard MK-6240 cohort


def main():
    ev = [json.loads(l) for l in open(F3 / "lit/cohort_evidence.jsonl")]
    rows = []
    for r in ev:
        abs_c = [c for c in r["abstract_cohorts"] if c in OURS]
        ft = [c for c in r["fulltext_hits"] if (r["pmid"], c) not in FALSE_POS]
        src = set(abs_c) | set(ft)
        for c in list(src):
            src |= set(INSTITUTION_EXTRA.get(c, []))
        if not r["body"] and not r["abstract_cohorts"]:
            rule = "no full text, unnamed -> ADNI"
            src = {"ADNI"}
        elif not r["body"]:
            rule = "no full text -> abstract-named cohorts"
        else:
            rule = "abstract + full-text methods (reviewed)"
        rows.append({"pmid": r["pmid"], "pmcid": r["pmcid"], "fulltext": r["body"], "rule": rule,
                     "abstract_named": ";".join(r["abstract_cohorts"]), "fulltext_named": ";".join(sorted(ft)),
                     "false_pos_removed": ";".join(c for c in r["fulltext_hits"] if (r["pmid"], c) in FALSE_POS),
                     "source_cohorts": ";".join(sorted(src)),
                     "eligible_cohorts": ";".join(c for c in OURS if c not in src)})
    P = pd.DataFrame(rows)
    P.to_csv(F3 / "lit/source_cohorts.csv", index=False)
    C = pd.DataFrame([json.loads(l) for l in open(F3 / "lit/t_claims.jsonl")])
    C["pmid"] = C.pmid.astype(str)
    C = C[["claim_id", "set", "pmid"]].merge(P[["pmid", "rule", "source_cohorts", "eligible_cohorts"]], on="pmid")
    C.to_csv(F3 / "lit/t_claims_sources.csv", index=False)
    print(f"papers {len(P)}; rule: {P.rule.value_counts().to_dict()}")
    print(f"claims {len(C)}; rule: {C.rule.value_counts().to_dict()}")
    for c in OURS:
        print(f"  {c:9s} source of {C.source_cohorts.str.split(';').apply(lambda s: c in s).sum():3d} claims "
              f"({P.source_cohorts.str.split(';').apply(lambda s: c in s).sum()} papers)")
    print("claims with no source among our cohorts:", (C.source_cohorts == "").sum())


if __name__ == "__main__":
    main()
