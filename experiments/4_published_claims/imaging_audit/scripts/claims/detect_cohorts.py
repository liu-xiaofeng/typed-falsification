#!/usr/bin/env python3
"""Detect the study cohorts each T-claim paper used (public text). Rule set (frozen before any C2 / E data):
  source(paper) = cohorts named in the abstract (annotation field 'cohort') UNION cohorts / institutions named in the
  PMC full-text body (methods sections preferred; whole body if no methods section is tagged).
  No usable full text and no cohort named in the abstract -> ADNI treated as the source (decision of the corresponding author 2026-11-17).
Institution mapping (a paper whose sample comes from the institution that runs one of our cohorts is treated as using
that cohort): Mayo Clinic -> MCSA; Washington University / Knight ADRC -> OASIS; Massachusetts General Hospital /
Brigham / Harvard -> HABS and HABS_MK; UNT Health Science Center / HABS-HD / HABLE -> HABS_HD; Austin Health /
Melbourne / AIBL -> AIBL. NACC or SCAN -> SCAN.
Writes lit/cohort_evidence.jsonl (per PMID: body available, matched patterns with short public-text snippets)."""
import json
import re
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

sys.dont_write_bytecode = True
F3 = Path(__file__).resolve().parents[2]

PAT = {
    "ADNI": [r"\bADNI\b(?![-\s]?DOD)", r"Alzheimer'?s Disease Neuroimaging Initiative"],
    "ADNI_DOD": [r"ADNI[-\s]?DOD", r"Department of Defen[cs]e Alzheimer"],
    "AIBL": [r"\bAIBL\b", r"Australian Imaging,? Biomarkers? (and|&) Lifestyle", r"Austin Health"],
    "OASIS": [r"\bOASIS\b", r"Knight (ADRC|Alzheimer)", r"Washington University"],
    "HABS": [r"Harvard Aging Brain", r"\bHABS\b(?![-\s]?HD)", r"Massachusetts General Hospital", r"Brigham and Women"],
    "HABS_HD": [r"HABS[-\s]?HD", r"\bHABLE\b", r"Health (and|&) Aging Brain (Study)?\s*[-–:]?\s*Health Disparities",
                r"Health and Aging Brain among Latino Elders", r"University of North Texas Health Science"],
    "A4LEARN": [r"\bA4\b", r"Anti[-\s]?Amyloid Treatment in Asymptomatic", r"\bLEARN\b study", r"Longitudinal Evaluation of Amyloid Risk and Neurodegeneration"],
    "MCSA": [r"Mayo Clinic Study of Aging", r"\bMCSA\b", r"Mayo Clinic Alzheimer'?s Disease Research Center", r"Mayo Clinic"],
    "SCAN": [r"\bNACC\b", r"National Alzheimer'?s Coordinating Center", r"\bSCAN\b(?=.{0,40}(NACC|imaging|initiative))",
             r"Standardized Centralized Alzheimer"],
    "POINTER": [r"\bPOINTER\b", r"U\.?S\.? POINTER"],
}
ABS_MAP = {"ADNI": "ADNI", "Alzheimer's Disease Neuroimaging Initiative": "ADNI", "AIBL": "AIBL",
           "Mayo Clinic Study of Aging": "MCSA", "MCSA": "MCSA", "Harvard Aging Brain": "HABS", "A4": "A4LEARN",
           "OASIS": "OASIS", "ADNI-DOD": "ADNI_DOD", "NACC": "SCAN", "HABS-HD": "HABS_HD", "POINTER": "POINTER"}


def text(el):
    return " ".join("".join(el.itertext()).split()) if el is not None else ""


def body_sections(xml_path):
    try:
        root = ET.parse(xml_path).getroot()
    except ET.ParseError:
        return None, None
    body = root.find(".//body")
    if body is None or len(text(body)) < 1500:
        return None, None
    meth = []
    for sec in body.iter("sec"):
        title = text(sec.find("title")).lower()
        if sec.get("sec-type", "").lower().startswith(("method", "materials", "subjects")) or re.search(
                r"method|participant|subject|patients|cohort|study population|materials|data", title):
            meth.append(text(sec))
    return text(body), " ".join(meth)


def main():
    claims = [json.loads(l) for l in open(F3 / "lit/t_claims.jsonl")]
    conv = json.load(open(F3 / "lit/pmid_pmcid.json"))
    by_pmid = {}
    for c in claims:
        by_pmid.setdefault(str(c["pmid"]), set()).update(x for x in (c.get("cohort") or []) if x != "unnamed")
    out = []
    for pmid, abs_named in sorted(by_pmid.items()):
        pmc = conv.get(pmid)
        body = meth = None
        if pmc and (F3 / f"lit/fulltext/{pmc}.xml").exists():
            body, meth = body_sections(F3 / f"lit/fulltext/{pmc}.xml")
        hits = {}
        src = meth if meth and len(meth) > 800 else body
        if src:
            for coh, pats in PAT.items():
                for p in pats:
                    for m in re.finditer(p, src, flags=re.I if not p.startswith(r"\b") else 0):
                        s = src[max(0, m.start() - 120): m.end() + 120]
                        hits.setdefault(coh, []).append({"pattern": p, "snippet": s})
                        break
        abs_mapped = sorted({ABS_MAP.get(x, "OTHER:" + x) for x in abs_named})
        out.append({"pmid": pmid, "pmcid": pmc, "body": bool(body), "methods_tagged": bool(meth and len(meth) > 800),
                    "abstract_cohorts": abs_mapped, "fulltext_hits": {k: v[:3] for k, v in hits.items()}})
    with open(F3 / "lit/cohort_evidence.jsonl", "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    nb = sum(r["body"] for r in out)
    print(f"PMIDs {len(out)}; with PMCID {sum(bool(r['pmcid']) for r in out)}; with usable body {nb}; "
          f"methods tagged {sum(r['methods_tagged'] for r in out)}")
    from collections import Counter
    print("full-text cohort hits (papers):", Counter(k for r in out for k in r["fulltext_hits"]).most_common())
    print("abstract-named (papers):", Counter(k for r in out for k in r["abstract_cohorts"]).most_common())
    print("no body & no abstract cohort -> ADNI default:", sum((not r["body"]) and not r["abstract_cohorts"] for r in out))


if __name__ == "__main__":
    main()
