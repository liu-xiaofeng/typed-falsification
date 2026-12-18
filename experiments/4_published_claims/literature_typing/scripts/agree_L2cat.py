#!/usr/bin/env python3
"""Agreement between the first coder (results/explore_L2_categories_q38A1.csv) and the blind second coder
(gold/blind_L2cat/fill.jsonl) of the 49 q38 A1 L2 failures (exploratory anatomy, report §3.3). Cohen's kappa with an
item bootstrap (B 2000, seed 20261123) for the 8 codes and for 3 macro groups: refusal needing a convention (R1, R2),
defensible alternative record (A1-A4), error (R3, E). Also the second coder's "defensible" judgements.
-> results/L2cat_agreement.txt"""
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
key = json.load(open(ROOT / "provenance/_KEY_blind_L2cat.json"))["key"]
c1 = pd.read_csv(ROOT / "results/explore_L2_categories_q38A1.csv").set_index("claim_id").category.str.split().str[0]
F = {x["id"]: x for x in map(json.loads, open(ROOT / "gold/blind_L2cat/fill.jsonl"))}
assert set(F) == set(key) and len(F) == 49
rows = [dict(id=i, claim_id=key[i], c1=c1[key[i]], c2=F[i]["category"], defensible=F[i]["defensible"]) for i in sorted(key)]
D = pd.DataFrame(rows)
MACRO = {"R1": "refusal-convention", "R2": "refusal-convention", "R3": "error", "E": "error",
         "A1": "alternative", "A2": "alternative", "A3": "alternative", "A4": "alternative"}
D["m1"], D["m2"] = D.c1.map(MACRO), D.c2.map(MACRO)


def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    po = (a == b).mean()
    cats = np.union1d(a, b)
    pe = sum((a == c).mean() * (b == c).mean() for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


rng = np.random.default_rng(20261123)
out = []
for lab, x, y in (("8 codes", D.c1, D.c2), ("3 macro groups", D.m1, D.m2),
                  ("operationalisation (R1,R2,A1-A4) vs error (R3,E)", D.m1 == "error", D.m2 == "error")):
    k = kappa(x, y)
    bs = [kappa(x.values[s], y.values[s]) for s in (rng.integers(0, len(D), len(D)) for _ in range(2000))]
    out.append(f"{lab}: agreement {np.mean(x.values == y.values):.3f} ({int((x.values == y.values).sum())}/{len(D)}), "
               f"kappa {k:.3f} [{np.nanpercentile(bs, 2.5):.3f}, {np.nanpercentile(bs, 97.5):.3f}]")
out.append("coder 1 counts: " + str(dict(Counter(D.c1))))
out.append("coder 2 counts: " + str(dict(Counter(D.c2))))
out.append("coder 1 macro: " + str(dict(Counter(D.m1))) + "; coder 2 macro: " + str(dict(Counter(D.m2))))
out.append("confusion (rows coder 1, cols coder 2):\n" + pd.crosstab(D.c1, D.c2).to_string())
typed = ~D.c2.str.startswith("R")
out.append(f"coder 2 'defensible': typed {int(D[typed].defensible.sum())}/{int(typed.sum())}, "
           f"refused {int(D[~typed].defensible.sum())}/{int((~typed).sum())}; "
           f"by coder-2 code: " + str(D.groupby('c2').defensible.agg(['sum', 'count']).astype(int).to_dict('index')))
both_err = int(((D.m1 == "error") | (D.m2 == "error")).sum())
out.append(f"items called error by either coder: {both_err}/49; by both: {int(((D.m1 == 'error') & (D.m2 == 'error')).sum())}")
out.append("disagreements: " + "; ".join(f"{r.claim_id} {r.c1}->{r.c2}" for r in D.itertuples() if r.c1 != r.c2))
txt = "\n".join(out)
open(ROOT / "results/L2cat_agreement.txt", "w").write(txt + "\n")
print(txt)
