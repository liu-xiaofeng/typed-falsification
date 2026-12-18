#!/usr/bin/env python3
"""experiments/4_published_claims/records_for_analysts (A+): one unit per S1 gold-subset claim: claim text, abstract, Methods text (capped), eligible cohorts.
Public text and cohort names only. Writes experiments/4_published_claims/records_for_analysts/units/ap_units.jsonl; prints aggregates."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

AP = Path(__file__).resolve().parents[1]
P3 = AP.parents[2]
CAP = 8000
g = pd.read_csv(P3 / "experiments/4_published_claims/full_text_analyses/gold/gold_subset.csv", dtype={"pmid": str})
claims = {json.loads(l)["claim_id"]: json.loads(l) for l in open(P3 / "fig3_audit_sv/lit/t_claims.jsonl")}
src = pd.read_csv(P3 / "fig3_audit_sv/lit/t_claims_sources.csv", dtype=str).fillna("").set_index("claim_id")
out, words, trunc = [], [], 0
for r in g.itertuples():
    s = json.load(open(P3 / f"experiments/4_published_claims/full_text_analyses/fulltext/sections/{r.pmid}.json"))
    secs = s["sections"]
    parts = []
    for x in secs:
        if x.get("kind") == "methods":
            parts.append((f"{x.get('title')}\n" if x.get("title") else "") + x["text"])
    m = "\n\n".join(parts).split(" ")
    w = len(" ".join(m).split())
    t = w > CAP
    trunc += t
    words.append(w)
    methods = " ".join(m) if not t else " ".join(" ".join(m).split()[:CAP]) + " [...]"
    c = claims[r.claim_id]
    assert c["claim"].strip() == str(r.claim).strip(), r.claim_id
    out.append(dict(claim_id=r.claim_id, pmid=r.pmid, claim=c["claim"], abstract=s["abstract"], methods=methods,
                    methods_words=w, methods_truncated=bool(t), source_cohorts=src.loc[r.claim_id, "source_cohorts"],
                    eligible_cohorts=src.loc[r.claim_id, "eligible_cohorts"].split(";")))
with open(AP / "units/ap_units.jsonl", "w") as f:
    for u in out:
        f.write(json.dumps(u) + "\n")
print(f"units {len(out)}; methods words median {np.median(words):.0f}, max {max(words)}, zero {sum(x == 0 for x in words)}, "
      f"truncated {trunc}; eligible cohorts per claim median {np.median([len(u['eligible_cohorts']) for u in out]):.0f}")
