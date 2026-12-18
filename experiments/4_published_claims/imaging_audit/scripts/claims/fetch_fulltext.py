#!/usr/bin/env python3
"""Fig 3 claim list: PMIDs of all gold-T claims (Fig 2 external L = test + enriched to the stop cut; fresh set F)
-> PMCID (PMC ID converter) -> PMC full-text XML (E-utilities efetch). Public text only; a generic tool name, no
personal contact details in requests. Resumable (skips files already fetched).
Writes lit/t_claims.jsonl (the 266 T claims with set label), lit/pmid_pmcid.json, lit/fulltext/<PMCID>.xml"""
import json
import sys
import time
import urllib.request
from pathlib import Path

sys.dont_write_bytecode = True
F3 = Path(__file__).resolve().parents[2]
FX = F3.parents[2] / "experiments/4_published_claims/literature_typing"
TOOL = "claim_audit"


def load(f):
    return [json.loads(l) for l in open(f)]


def get(url, tries=4):
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            if k == tries - 1:
                raise
            time.sleep(2 + 3 * k)


def main():
    rows = []
    for name, f in (("L_random", "lit/claims_test.jsonl"), ("L_enriched", "lit/claims_enriched.jsonl"),
                    ("F", "lit/claims_fresh.jsonl")):
        for r in load(FX / f):
            if r["class"] == "T":
                rows.append({"set": name, **r})
    (F3 / "lit").mkdir(exist_ok=True)
    with open(F3 / "lit/t_claims.jsonl", "w") as fo:
        for r in rows:
            fo.write(json.dumps(r) + "\n")
    pmids = sorted({str(r["pmid"]) for r in rows})
    print(f"T claims {len(rows)} from {len(pmids)} PMIDs; by set "
          f"{ {s: sum(r['set'] == s for r in rows) for s in ('L_random', 'L_enriched', 'F')} }")
    mp = F3 / "lit/pmid_pmcid.json"
    conv = json.load(open(mp)) if mp.exists() else {}
    todo = [p for p in pmids if p not in conv]
    for i in range(0, len(todo), 150):
        ids = ",".join(todo[i:i + 150])
        js = json.loads(get(f"https://pmc.ncbi.nlm.nih.gov/tools/idconv/api/v1/articles/?ids={ids}&format=json&tool={TOOL}"))
        for rec in js.get("records", []):
            conv[str(rec.get("pmid") or rec.get("requested-id"))] = rec.get("pmcid")
        time.sleep(0.5)
    json.dump(conv, open(mp, "w"), indent=0)
    have = {p: c for p, c in conv.items() if c}
    print(f"PMIDs with a PMCID: {len(have)} / {len(pmids)}")
    n_ok = n_fail = 0
    for p, c in sorted(have.items()):
        out = F3 / f"lit/fulltext/{c}.xml"
        if out.exists() and out.stat().st_size > 2000:
            n_ok += 1
            continue
        try:
            x = get(f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id={c[3:]}&rettype=xml&tool={TOOL}")
            out.write_bytes(x)
            n_ok += 1
        except Exception as e:  # noqa: BLE001
            n_fail += 1
            print("fetch failed", c, str(e)[:80])
        time.sleep(0.4)
    print(f"full-text XML saved {n_ok}, failed {n_fail}")


if __name__ == "__main__":
    main()
