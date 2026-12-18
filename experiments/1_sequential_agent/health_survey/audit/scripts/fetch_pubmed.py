"""Fetch PubMed records (title, abstract, journal, year, DOI, publication types, retraction/EoC links) for the Suchak et
al. 2025 Table A papers via NCBI E-utilities. Public text only. Generic tool name, NO email parameter (privacy rule).
Raw XML is saved under source/pubmed/ (untrusted data). Prints aggregate counts only.
usage: python -I -B scripts/fetch_pubmed.py   (run from experiments/1_sequential_agent/health_survey/audit)
"""
import json
import os
import re
import time
import urllib.parse
import urllib.request

EU = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
TOOL = "research_audit_client"
UA = {"User-Agent": "research-audit-client/1.0"}
os.makedirs("source/pubmed", exist_ok=True)
recs = [json.loads(x) for x in open("source/suchak_tableA.jsonl")]


def get(url, data=None):
    for k in range(5):
        try:
            req = urllib.request.Request(url, data=data, headers=UA)
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            print("retry", k, type(e).__name__)
            time.sleep(3 * (k + 1))
    raise RuntimeError("E-utilities failed")


# 1) resolve missing PMIDs by DOI
missing = [r for r in recs if not re.fullmatch(r"\d+", r["pmid"] or "")]
resolved = {}
for r in missing:
    q = urllib.parse.urlencode({"db": "pubmed", "term": f'"{r["doi"]}"[aid]', "retmode": "json", "tool": TOOL})
    js = json.loads(get(EU + "esearch.fcgi?" + q))
    ids = js.get("esearchresult", {}).get("idlist", [])
    resolved[r["suchak_idx"]] = ids[0] if len(ids) == 1 else ""
    time.sleep(0.5)
print("missing PMID:", len(missing), "resolved by DOI:", sum(bool(v) for v in resolved.values()))
json.dump(resolved, open("source/pubmed/pmid_resolved_by_doi.json", "w"))

pmids = sorted({r["pmid"] for r in recs if re.fullmatch(r"\d+", r["pmid"] or "")} | {v for v in resolved.values() if v})
print("PMIDs to fetch:", len(pmids))
for b in range(0, len(pmids), 150):
    chunk = pmids[b:b + 150]
    body = urllib.parse.urlencode({"db": "pubmed", "id": ",".join(chunk), "retmode": "xml", "tool": TOOL}).encode()
    xml = get(EU + "efetch.fcgi", data=body)
    open(f"source/pubmed/efetch_{b // 150:02d}.xml", "wb").write(xml)
    print("batch", b // 150, "bytes", len(xml))
    time.sleep(1.0)
