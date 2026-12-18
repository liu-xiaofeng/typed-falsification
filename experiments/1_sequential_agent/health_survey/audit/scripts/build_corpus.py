"""Build corpus/nh_corpus.jsonl: one record per Suchak Table A paper, merging Suchak metadata (predictor, condition,
population, NHANES years) with PubMed title/abstract/journal/year/publication types/retraction links. Papers without a
PubMed abstract fall back to the Scopus abstract in S1 Data (flagged). Prints aggregate counts only.
usage: python -I -B scripts/build_corpus.py   (run from experiments/1_sequential_agent/health_survey/audit)
"""
import collections
import glob
import json
import re
import xml.etree.ElementTree as ET

recs = [json.loads(x) for x in open("source/suchak_tableA.jsonl")]
resolved = json.load(open("source/pubmed/pmid_resolved_by_doi.json"))
try:  # second pass (fix_pmid_mismatch.py): Suchak PMID transcription errors; "" = paper not in PubMed
    override = json.load(open("source/pubmed/pmid_override.json"))
except FileNotFoundError:
    override = {}

pm = {}
for fn in sorted(glob.glob("source/pubmed/efetch_*.xml")):
    root = ET.parse(fn).getroot()
    for art in root.iter("PubmedArticle"):
        mc = art.find("MedlineCitation")
        pmid = mc.findtext("PMID")
        a = mc.find("Article")
        title = "".join(a.find("ArticleTitle").itertext()).strip() if a.find("ArticleTitle") is not None else ""
        parts = []
        ab = a.find("Abstract")
        if ab is not None:
            for t in ab.findall("AbstractText"):
                txt = "".join(t.itertext()).strip()
                lab = t.get("Label")
                parts.append(f"{lab}: {txt}" if lab else txt)
        journal = a.findtext("Journal/Title") or ""
        year = (a.findtext("Journal/JournalIssue/PubDate/Year") or
                (a.findtext("Journal/JournalIssue/PubDate/MedlineDate") or "")[:4])
        ptypes = [p.text for p in a.findall("PublicationTypeList/PublicationType")]
        cc = [(c.get("RefType"), c.findtext("PMID") or "") for c in mc.findall("CommentsCorrectionsList/CommentsCorrections")]
        doi = ""
        for aid in art.findall("PubmedData/ArticleIdList/ArticleId"):
            if aid.get("IdType") == "doi":
                doi = (aid.text or "").strip()
        mesh = [m.findtext("DescriptorName") for m in mc.findall("MeshHeadingList/MeshHeading")]
        pm[pmid] = {"title": title, "abstract": "\n".join(parts), "journal": journal, "year": year,
                    "pub_types": ptypes, "doi": doi, "mesh": mesh,
                    "retraction_in": [p for t, p in cc if t == "RetractionIn"],
                    "eoc_in": [p for t, p in cc if t == "ExpressionOfConcernIn"],
                    "erratum_in": [p for t, p in cc if t == "ErratumIn"]}

out, src = [], collections.Counter()
seen_pmid = collections.Counter()
for r in recs:
    pmid = r["pmid"] if re.fullmatch(r"\d+", r["pmid"] or "") else resolved.get(str(r["suchak_idx"]), "")
    pmid_note = "" if pmid == r["pmid"] else ("resolved_by_doi" if pmid else "no_pmid")
    if str(r["suchak_idx"]) in override:
        pmid, pmid_note = override[str(r["suchak_idx"])], "suchak_pmid_error_corrected"
    p = pm.get(pmid, {})
    if p.get("abstract"):
        abstract, asrc = p["abstract"], "pubmed"
    elif len(r["abstract_scopus"]) > 100:
        abstract, asrc = r["abstract_scopus"], "scopus_S1"
    else:
        abstract, asrc = "", "none"
    src[asrc] += 1
    seen_pmid[pmid] += 1
    out.append({"paper_id": f"NH{r['suchak_idx']:03d}", "suchak_idx": r["suchak_idx"], "pmid": pmid,
                "pmid_note": pmid_note, "doi": r["doi"],
                "doi_pubmed": p.get("doi", ""), "title": p.get("title") or r["title"], "abstract": abstract,
                "abstract_source": asrc, "journal": p.get("journal") or r["journal"],
                "year": p.get("year") or r["year"], "pub_types": p.get("pub_types", []), "mesh": p.get("mesh", []),
                "retraction_in": p.get("retraction_in", []), "eoc_in": p.get("eoc_in", []),
                "erratum_in": p.get("erratum_in", []),
                "suchak": {k: r[k] for k in ("predictor", "condition", "population", "nh_start", "nh_end",
                                             "years_analysed")}})

with open("corpus/nh_corpus.jsonl", "w") as f:
    for o in out:
        f.write(json.dumps(o, ensure_ascii=False) + "\n")
print("corpus records:", len(out), " abstract source:", dict(src))
print("PubMed records parsed:", len(pm), " duplicate PMIDs in Table A:", {k: v for k, v in seen_pmid.items() if v > 1})
print("DOI mismatch (PubMed vs Suchak, case-insens.):",
      sum(1 for o in out if o["doi_pubmed"] and o["doi_pubmed"].lower() != o["doi"].lower()))
print("retracted (pub type or RetractionIn):",
      sum(1 for o in out if "Retracted Publication" in o["pub_types"] or o["retraction_in"]),
      " expression of concern:", sum(1 for o in out if o["eoc_in"]), " erratum:", sum(1 for o in out if o["erratum_in"]))
print("structured abstracts (has 'RESULTS:'-type label):", sum(1 for o in out if re.search(r"^(RESULTS?|FINDINGS):", o["abstract"], re.M)))
print("abstract length (words) median:", sorted(len(o["abstract"].split()) for o in out)[len(out) // 2])
