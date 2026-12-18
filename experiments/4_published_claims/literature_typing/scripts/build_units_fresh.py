#!/usr/bin/env python3
"""Typing units for the A1c fresh set F (lit/claims_fresh.jsonl -> units/F.jsonl). Text and dictionary pointer only."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
rows = [dict(unit_id=c["claim_id"], claim=c["claim"], dataset="data/null_tables/perm_01", dict_id="c1d1559108a5")
        for c in map(json.loads, open(ROOT / "lit/claims_fresh.jsonl"))]
with open(ROOT / "units/F.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print(f"units/F.jsonl: {len(rows)}")
