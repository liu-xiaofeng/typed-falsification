#!/usr/bin/env python3
"""Part L, amendment A (2026-11-16, user-approved): freeze the L-enriched frame and its seeded processing order, fetch
abstracts in that order (public text). Frame = enriched query (main query AND >= 1 dictionary-domain clinical term)
INTERSECTED with the frozen main frame (lit/frame.json), minus the 270 drawn dev/test PMIDs and the 12 dev-probe PMIDs.
NCBI E-utilities, no API key, no personal data in requests.
usage: fetch_enriched.py            -> lit/enriched_frame.json (order), lit/abstracts_enriched.jsonl (first N_FETCH)
       fetch_enriched.py --more K   -> fetch the next K abstracts in the frozen order (appends)
"""
import hashlib
import json
import random
import sys
from datetime import datetime
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch_pubmed as fp  # noqa: E402

ROOT = fp.ROOT
SEED, N_FETCH = 20261118, 300
CLIN = ["MMSE", '"Mini-Mental"', '"Clinical Dementia Rating"', "CDR", "ADAS-Cog", '"cognitive decline"', "conversion",
        "progression", '"hippocampal volume"']


def fetch(order, a, b, mode):
    recs = {}
    ids = order[a:b]
    for i in range(0, len(ids), 100):
        recs.update(fp.parse(fp.get("efetch.fcgi", dict(db="pubmed", id=",".join(ids[i:i + 100]), retmode="xml"), data=True)))
    with open(ROOT / "lit/abstracts_enriched.jsonl", mode) as f:
        for k, p in enumerate(ids, start=a + 1):
            if p in recs:
                f.write(json.dumps({**recs[p], "split": "enriched", "order": k}) + "\n")
    return len(recs), [p for p in ids if p not in recs]


def main():
    lit = ROOT / "lit"
    if len(sys.argv) > 2 and sys.argv[1] == "--more":
        fr = json.load(open(lit / "enriched_frame.json"))
        have = [json.loads(l)["order"] for l in open(lit / "abstracts_enriched.jsonl")]
        a = max(have)
        n, miss = fetch(fr["order"], a, a + int(sys.argv[2]), "a")
        print(f"fetched orders {a + 1}-{a + int(sys.argv[2])}: {n} records, missing {len(miss)}")
        return
    if (lit / "enriched_frame.json").exists():
        raise SystemExit("enriched frame already frozen")
    q = fp.QUERY.replace(" AND 2015:2025[dp]", " AND (" + " OR ".join(f"{t}[tiab]" for t in CLIN) + ") AND 2015:2025[dp]")
    r = json.loads(fp.get("esearch.fcgi", dict(db="pubmed", term=q, retmax=10000, retmode="json"), data=True))
    hits = sorted(r["esearchresult"]["idlist"], key=int)
    assert len(hits) == int(r["esearchresult"]["count"]), "truncated"
    main_frame = set(json.load(open(lit / "frame.json"))["pmids"])
    smp = json.load(open(lit / "sample.json"))
    probe = set(json.load(open(lit / "enriched_probe.json"))["probe"])
    drawn = set(smp["dev"]) | set(smp["test"])
    elig = [p for p in hits if p in main_frame and p not in drawn and p not in probe]
    sha = hashlib.sha256("\n".join(elig).encode()).hexdigest()
    order = elig[:]
    random.Random(SEED).shuffle(order)
    fr = dict(query=q, retrieved=datetime.now().strftime("%Y-%m-%d %H:%M"), hits=len(hits),
              hits_outside_main_frame=sum(p not in main_frame for p in hits),
              excluded_drawn=sum(p in drawn for p in hits), excluded_probe=sum(p in probe for p in hits),
              eligible=len(elig), eligible_sha256=sha, seed=SEED, order=order)
    json.dump(fr, open(lit / "enriched_frame.json", "w"), indent=0)
    n, miss = fetch(order, 0, N_FETCH, "w")
    print(f"enriched hits {len(hits)} (outside main frame {fr['hits_outside_main_frame']}), excluded drawn "
          f"{fr['excluded_drawn']}, probe {fr['excluded_probe']}; eligible {len(elig)} (sha256 {sha[:16]}); "
          f"fetched first {N_FETCH}: {n} records, missing {len(miss)}")


if __name__ == "__main__":
    main()
