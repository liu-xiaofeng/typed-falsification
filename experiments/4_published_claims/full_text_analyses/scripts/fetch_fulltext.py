#!/usr/bin/env python3
"""S1 (experiments/4_published_claims/full_text_analyses): download the PMC full text (JATS XML, NCBI efetch db=pmc) of every audited paper whose full text may be
text-mined (PMC open-access subset or author manuscript), then split it into sections for typing and rater coding.
Inputs: experiments/4_published_claims/full_text_analyses/audited_claims_fulltext.csv. Outputs: experiments/4_published_claims/full_text_analyses/fulltext/xml/<pmcid>.xml, experiments/4_published_claims/full_text_analyses/fulltext/sections/<pmid>.json,
experiments/4_published_claims/full_text_analyses/results/fetch_log.csv. Published article text only; no participant data. Full texts are not part of any release."""
import json, re, subprocess, sys, time
import xml.etree.ElementTree as ET
from pathlib import Path
import pandas as pd

FT = Path(__file__).resolve().parents[1]
C = pd.read_csv(FT / "audited_claims_fulltext.csv")
P = C[C.full_text.isin(["open-access subset", "author manuscript"])].drop_duplicates("pmid")[["pmid", "pmcid", "full_text"]]

def text(el):
    return re.sub(r"\s+", " ", "".join(el.itertext())).strip() if el is not None else ""

def kind(title):
    t = title.lower()
    for k, keys in (("methods", ("method", "material", "participant", "subject", "procedure", "statistic", "design", "imaging", "acquisition", "data analysis", "cohort", "study population")),
                    ("results", ("result", "finding")), ("discussion", ("discussion", "conclusion", "limitation")), ("introduction", ("introduction", "background"))):
        if any(x in t for x in keys):
            return k
    return "other"

log = []
for _, r in P.iterrows():
    uid = r.pmcid[3:]
    xf = FT / "fulltext/xml" / f"{r.pmcid}.xml"
    if not xf.exists() or xf.stat().st_size < 2000:
        url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id={uid}&rettype=xml&tool=claim-audit"
        subprocess.run(["curl", "-s", "-L", "--max-time", "90", "-o", str(xf), url], check=False)
        time.sleep(0.4)
    try:
        root = ET.parse(xf).getroot()
    except Exception as e:  # noqa: BLE001
        log.append(dict(pmid=r.pmid, pmcid=r.pmcid, status=f"parse error {type(e).__name__}")); continue
    art = root.find(".//article")
    body = art.find("body") if art is not None else None
    if body is None:
        log.append(dict(pmid=r.pmid, pmcid=r.pmcid, status="no body")); continue
    secs = []
    for s in body.findall("sec"):
        title = text(s.find("title"))
        secs.append(dict(title=title, kind=kind(title), text=text(s)))
    caps = [text(c) for c in art.iter() if c.tag in ("caption",)]
    abstract = text(art.find(".//front//abstract"))
    out = dict(pmid=int(r.pmid), pmcid=r.pmcid, full_text=r.full_text, abstract=abstract, sections=secs, captions=caps)
    (FT / "fulltext/sections" / f"{int(r.pmid)}.json").write_text(json.dumps(out))
    words = {k: sum(len(x["text"].split()) for x in secs if x["kind"] == k) for k in ("methods", "results")}
    log.append(dict(pmid=r.pmid, pmcid=r.pmcid, status="ok", n_sections=len(secs), methods_words=words["methods"],
                    results_words=words["results"], captions=len(caps)))
L = pd.DataFrame(log); L.to_csv(FT / "results/fetch_log.csv", index=False)
print(L.status.value_counts().to_dict())
ok = L[L.status == "ok"]
print("papers ok", len(ok), "| median methods words", int(ok.methods_words.median()), "| papers with no section typed as methods", int((ok.methods_words == 0).sum()))
