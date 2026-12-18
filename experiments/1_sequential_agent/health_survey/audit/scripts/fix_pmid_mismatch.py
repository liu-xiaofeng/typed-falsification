"""Second pass: S1 Data assigns the same PMID to two different DOIs in two cases (Suchak transcription errors). For every
corpus record whose PubMed DOI differs from the Suchak DOI, look the Suchak DOI up in PubMed; save overrides to
source/pubmed/pmid_override.json (suchak_idx -> PMID or "" = not in PubMed) and fetch any new PMIDs to efetch_fix.xml.
Generic tool name, no email. usage: python -I -B scripts/fix_pmid_mismatch.py (from experiments/1_sequential_agent/health_survey/audit)
"""
import json
import time
import urllib.parse
import urllib.request

EU = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
TOOL = "research_audit_client"
UA = {"User-Agent": "research-audit-client/1.0"}
c = [json.loads(x) for x in open("corpus/nh_corpus.jsonl")]
bad = [o for o in c if o["doi_pubmed"] and o["doi_pubmed"].lower() != o["doi"].lower()]
over = {}
for o in bad:
    for term in (f'"{o["doi"]}"[aid]', f'{o["doi"]}[doi]'):
        q = urllib.parse.urlencode({"db": "pubmed", "term": term, "retmode": "json", "tool": TOOL})
        with urllib.request.urlopen(urllib.request.Request(EU + "esearch.fcgi?" + q, headers=UA), timeout=60) as r:
            ids = json.loads(r.read()).get("esearchresult", {}).get("idlist", [])
        time.sleep(0.5)
        if len(ids) == 1:
            break
    over[str(o["suchak_idx"])] = ids[0] if len(ids) == 1 else ""
json.dump(over, open("source/pubmed/pmid_override.json", "w"))
new = [v for v in over.values() if v]
if new:
    body = urllib.parse.urlencode({"db": "pubmed", "id": ",".join(new), "retmode": "xml", "tool": TOOL}).encode()
    with urllib.request.urlopen(urllib.request.Request(EU + "efetch.fcgi", data=body, headers=UA), timeout=120) as r:
        open("source/pubmed/efetch_fix.xml", "wb").write(r.read())
print("mismatched:", len(bad), " re-resolved in PubMed:", len(new), " not in PubMed:", len(bad) - len(new))
