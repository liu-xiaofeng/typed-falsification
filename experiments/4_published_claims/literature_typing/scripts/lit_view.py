#!/usr/bin/env python3
"""Print the candidate region of sampled abstracts (guideline E1), sentences numbered, plus the methods sentence that
states the study population (for edit E4d) and named cohorts / tracers. Public text only.
usage: lit_view.py <dev|test> <from> <to>      (1-based abstract index within the split)
       lit_view.py enriched <from> <to>        (1-based position in the frozen L-enriched order, amendment A)
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = re.compile(r"result|finding|conclu|interpret|discussion|significance|implication|summary", re.I)
SKIP = re.compile(r"background|introduc|objective|aim|purpose|importance|context|rationale|method|design|setting|"
                  r"participant|subject|patient|measure|exposure|procedure|approach", re.I)
SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\[(¹⁸])")
COH = re.compile(r"\b(ADNI|Alzheimer'?s Disease Neuroimaging Initiative|HABS|AIBL|A4|BioFINDER|OASIS|WRAP|MCSA|Mayo Clinic Study of Aging|"
                 r"BLSA|Baltimore Longitudinal|DIAN|ADRC|TRIAD|KBASE|J-ADNI|PREVENT-AD|Wisconsin Registry|Harvard Aging Brain|SCAN|"
                 r"POINTER|BACS|Berkeley Aging|ARIC|AMYPAD|IDEAS|LEADS|ADNI-?[23GO]+)\b")


def sentences(t):
    return [s.strip() for s in SPLIT.split(t) if s.strip()]


def view(r, k):
    secs = r["sections"]
    structured = any(s["label"] for s in secs)
    print(f"#### {r['split'][0].upper()}{k:03d} PMID {r['pmid']} ({r['year']}) {r['title']}")
    allt = " ".join(s["text"] for s in secs)
    coh = sorted({m.group(0) for m in COH.finditer(allt + " " + r["title"])})
    print(f"   cohorts named: {coh or ['unnamed']}")
    if structured:
        meth = [s for s in secs if s["label"] and re.search(r"method|design|participant|setting|subject|patient", s["label"], re.I)]
        if meth:
            print(f"   [methods, first 2 sentences] {' '.join(sentences(meth[0]['text'])[:2])[:400]}")
        cand = [s for s in secs if s["label"] and RES.search(s["label"]) and not SKIP.search(s["label"])]
        if not cand:  # odd labels: fall back to all but the first section
            cand = secs[1:]
        n = 0
        for s in cand:
            for sen in sentences(s["text"]):
                n += 1
                print(f"   [{s['label'][:12]}] s{n}: {sen}")
    else:
        ss = sentences(allt)
        h = len(ss) // 2
        print(f"   [first half, sentences 1-{h}, methods-like] " + " ".join(x for x in ss[:h] if re.search(
            r"\b(we (studied|included|examined|enrolled|recruited)|participants|patients|individuals|subjects)\b", x, re.I))[:400])
        for i, sen in enumerate(ss[h:], start=h + 1):
            print(f"   [2nd half] s{i}: {sen}")


def main():
    split, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    if split == "enriched":
        R = {r["order"]: r for r in map(json.loads, open(ROOT / "lit/abstracts_enriched.jsonl"))}
        for k in range(a, b + 1):
            if k in R:
                view(R[k], k)
        return
    R = [json.loads(l) for l in open(ROOT / "lit/abstracts.jsonl")]
    R = [r for r in R if r["split"] == split]
    for k in range(a, min(b, len(R)) + 1):
        view(R[k - 1], k)


if __name__ == "__main__":
    main()
