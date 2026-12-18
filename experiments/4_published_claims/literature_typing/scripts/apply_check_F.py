#!/usr/bin/env python3
"""§CHECK-F adjudication (A1c prereg §7): gold changes decided by the analysis agent from results/blindF_disagreements.md,
WITHOUT access to any typing output (no file under runs/F_* or runs/*A1c* was opened before GOLD-FINAL). Patches
lit/claims_fresh.jsonl in place (idempotent; claim text unchanged, so units/F.jsonl is unchanged) and writes
gold/contested_fresh.json (pre-specified sensitivity analysis). Public text only."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHANGES = {
    # F094: "milder progression" of neurodegenerative AND cognitive processes; the conjoined neurodegeneration progression
    # is longitudinal imaging without a column -> U-dict pet_longitudinal (§2: >= 1 quantity without a column).
    "Lf1321_1": {"class": "U-dict", "reason": "pet_longitudinal", "gold": None, "flags": []},
}
CONTESTED = ["Lf1720_1",   # F051 comparator (A- controls) only in the Objective: T inside amyloid_negative vs compound
             "Lf0771_2",   # F099 modified RCTU visual score -> composite (precedent a771) vs derived score U-dict other
             "Lf1099_1",   # F230 R-F1 amyloid prefix (population amyloid_positive) vs two-condition reading
             "Lf1480_2",   # F232 Braak I-IV region set with a right-hemisphere example: T vs R2 pet_region_absent
             "Lf1732_1",   # F240 "highly predictive marker" w/o metric: association (precedent a656) vs prediction
             "Lf0976_2"]   # F241 "low education after Abeta": temporal order (gold U) vs "besides Abeta" (T)
p = ROOT / "lit/claims_fresh.jsonl"
C = [json.loads(l) for l in open(p)]
ids = {c["claim_id"] for c in C}
assert set(CHANGES) <= ids and set(CONTESTED) <= ids
n = 0
for c in C:
    if c["claim_id"] in CHANGES:
        for k, v in CHANGES[c["claim_id"]].items():
            if c[k] != v:
                c[k] = v
                n += 1
        if "CHECK-F" not in c["note"]:
            c["note"] += " | CHECK-F: -> U-dict pet_longitudinal (blind second annotator; adjudicated without outputs)"
with open(p, "w") as f:
    for c in C:
        f.write(json.dumps(c, ensure_ascii=False) + "\n")
json.dump(dict(claim_ids=CONTESTED, note="CHECK-F genuinely ambiguous claims (sensitivity analysis)"),
          open(ROOT / "gold/contested_fresh.json", "w"), indent=1)
T = sum(c["class"] == "T" for c in C)
print(f"claims_fresh: {len(C)} claims, T {T}; fields changed {n}; contested {len(CONTESTED)}")
