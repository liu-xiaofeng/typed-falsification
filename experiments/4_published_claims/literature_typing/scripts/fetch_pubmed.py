#!/usr/bin/env python3
"""Part L, step 1: freeze the PubMed sampling frame, draw the dev / test samples, fetch the abstracts (public text).
NCBI E-utilities, no API key, no personal data in requests; <= 3 requests / s.
usage: fetch_pubmed.py            -> lit/frame.json, lit/sample.json, lit/abstracts.jsonl
"""
import hashlib
import json
import random
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EU = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
SEED, N_DEV, N_TEST = 20261116, 30, 240
TRACERS = ['"amyloid PET"', '"tau PET"', '"FDG PET"', '"FDG-PET"', "florbetapir", "florbetaben", "flutemetamol", "PiB",
           "flortaucipir", "AV1451", "MK6240", '"MK-6240"']
QUERY = ("alzheimer*[tiab] AND (" + " OR ".join(f"{t}[tiab]" for t in TRACERS) + ") AND 2015:2025[dp] AND hasabstract "
         "AND english[la] AND \"journal article\"[pt] NOT review[pt] NOT \"systematic review\"[pt] NOT \"meta-analysis\"[pt] "
         "NOT (animals[mh] NOT humans[mh])")


def get(endpoint, params, data=False):
    url = EU + endpoint
    body = urllib.parse.urlencode(params).encode()
    for k in range(4):
        try:
            req = urllib.request.Request(url, data=body) if data else urllib.request.Request(url + "?" + body.decode())
            with urllib.request.urlopen(req, timeout=60) as r:
                out = r.read()
            time.sleep(0.4)
            return out
        except Exception as e:  # noqa: BLE001
            time.sleep(2 * (k + 1))
            last = e
    raise RuntimeError(f"E-utilities failed: {last}")


def text(el):
    return " ".join("".join(el.itertext()).split()) if el is not None else ""


def parse(xml_bytes):
    out = {}
    for art in ET.fromstring(xml_bytes).iter("PubmedArticle"):
        mc = art.find("MedlineCitation")
        pmid = mc.findtext("PMID")
        a = mc.find("Article")
        secs = [{"label": (x.get("Label") or "").strip(), "text": text(x)} for x in a.findall("Abstract/AbstractText")]
        year = a.findtext("Journal/JournalIssue/PubDate/Year") or (a.findtext("Journal/JournalIssue/PubDate/MedlineDate") or "")[:4]
        out[pmid] = dict(pmid=pmid, year=year, journal=a.findtext("Journal/ISOAbbreviation") or a.findtext("Journal/Title"),
                         title=text(a.find("ArticleTitle")), sections=secs,
                         pub_types=[text(p) for p in a.findall("PublicationTypeList/PublicationType")],
                         mesh=[text(m.find("DescriptorName")) for m in mc.findall("MeshHeadingList/MeshHeading")])
    return out


def main():
    lit = ROOT / "lit"
    if (lit / "frame.json").exists():
        raise SystemExit("frame already frozen: lit/frame.json (delete deliberately to redo)")
    r = json.loads(get("esearch.fcgi", dict(db="pubmed", term=QUERY, retmax=10000, retmode="json"), data=True))
    ids = sorted(r["esearchresult"]["idlist"], key=int)
    assert len(ids) == int(r["esearchresult"]["count"]), "frame truncated"
    sha = hashlib.sha256("\n".join(ids).encode()).hexdigest()
    frame = dict(query=QUERY, retrieved=datetime.now().strftime("%Y-%m-%d %H:%M"), count=len(ids), sha256=sha, pmids=ids)
    json.dump(frame, open(lit / "frame.json", "w"), indent=0)
    draw = random.Random(SEED).sample(ids, N_DEV + N_TEST)
    sample = dict(seed=SEED, frame_sha256=sha, dev=draw[:N_DEV], test=draw[N_DEV:])
    json.dump(sample, open(lit / "sample.json", "w"), indent=1)
    recs = {}
    for i in range(0, len(draw), 100):
        recs.update(parse(get("efetch.fcgi", dict(db="pubmed", id=",".join(draw[i:i + 100]), retmode="xml"), data=True)))
    missing = [p for p in draw if p not in recs]
    with open(lit / "abstracts.jsonl", "w") as f:
        for split, lst in (("dev", sample["dev"]), ("test", sample["test"])):
            for p in lst:
                if p in recs:
                    f.write(json.dumps({**recs[p], "split": split}) + "\n")
    n_struct = sum(any(s["label"] for s in recs[p]["sections"]) for p in recs)
    print(f"frame {len(ids)} PMIDs (sha256 {sha[:16]}); sample dev {N_DEV} test {N_TEST}; fetched {len(recs)}; "
          f"missing {len(missing)}; structured abstracts {n_struct}")


if __name__ == "__main__":
    main()
