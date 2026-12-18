#!/usr/bin/env python3
"""Typing units for the external-validity runs. Text and dictionary pointers only (no data).
  L units: one per literature claim; dictionary c1d1559108a5 via dataset data/null_tables/perm_01 (metadata only).
  P units: one per paraphrase, typed against its source claim's dictionary (dataset of the first source unit; within a
           dictionary every dataset renders the identical dictionary text, so one typing serves all source units).
  ctl units: the 40 Fig 2 development claims (typable controls for developing A1s; dev only).
usage: build_units.py dev | test | para | smoke   (smoke: 20 L-random + 20 P units, seed 20261121)"""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FT = ROOT.parents[2] / "typed_falsification"
LDS = "data/null_tables/perm_01"


def write(name, rows):
    with open(ROOT / "units" / name, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"units/{name}: {len(rows)}")


def main():
    what = sys.argv[1]
    if what == "dev":
        C = [json.loads(l) for l in open(ROOT / "lit/claims_dev.jsonl")]
        write("L_dev.jsonl", [dict(unit_id=c["claim_id"], claim=c["claim"], dataset=LDS, dict_id="c1d1559108a5") for c in C])
        D = [json.loads(l) for l in open(FT / "dev/dev_units.jsonl")]
        write("ctl_dev.jsonl", [dict(unit_id=d["unit_id"], claim=d["claim"], dataset=d["dataset"]) for d in D])
    elif what == "test":
        rows = []
        for s in ("test", "enriched"):
            rows += [dict(unit_id=c["claim_id"], claim=c["claim"], dataset=LDS, dict_id="c1d1559108a5")
                     for c in map(json.loads, open(ROOT / f"lit/claims_{s}.jsonl"))]
        write("L_test.jsonl", rows)
    elif what == "smoke":
        rng = random.Random(20261121)
        L = [json.loads(l) for l in open(ROOT / "units/L_test.jsonl") if json.loads(l)["unit_id"].startswith("Lt")]
        P = [json.loads(l) for l in open(ROOT / "units/P.jsonl")]
        write("smoke_L.jsonl", rng.sample(L, 20))
        write("smoke_P.jsonl", rng.sample(P, 20))
    elif what == "para":
        U = {u["unit_id"]: u for u in map(json.loads, open(FT / "units/units.jsonl"))}
        S = {s["src_id"]: s for s in map(json.loads, open(ROOT / "para/sources.jsonl"))}
        rows = []
        for p in map(json.loads, open(ROOT / "para/paraphrases.jsonl")):
            u0 = U[S[p["src_id"]]["unit_ids"][0]]
            rows.append(dict(unit_id=p["para_id"], claim=p["text"], dataset=u0["dataset"], dict_id=u0["dict_id"]))
        write("P.jsonl", rows)


if __name__ == "__main__":
    main()
