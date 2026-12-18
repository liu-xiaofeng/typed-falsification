#!/usr/bin/env python3
"""Fig 3 claim list (public text + dictionary metadata only): every gold-T claim's admissible readings.
The readings are all gold records of the claim (equivalent acceptable typings) with their "column" lists expanded
(lit_gold.expand); identical compiled tests count once (role swaps of a simple association are the same test and are
not added); each reading is compiled
with the FROZEN Fig 2 compiler (arm A1 polarity). Output per reading: the canonical spec, the dictionary columns it
needs, and the PET families it uses (which decide the cohort x tracer chunking).
Writes lit/t_claim_readings.jsonl and prints aggregate counts."""
import json
import sys
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
F3 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(F3.parents[2] / "experiments/4_published_claims/literature_typing/scripts"))
import lit_gold as lg  # noqa: E402
from typed_core import compile_record, spec_key  # noqa: E402

SUBGROUP_COLS = {"amyloid_positive": ["amyloid_cortical_composite_suvr", "amyloid_tracer"], "apoe4_carrier": ["apoe4_count"],
                 "female": ["sex"], "age_at_least": ["age"], "tracer_fbb": ["amyloid_tracer"]}


def group_cols(g):
    base = g[0]
    if base in SUBGROUP_COLS:
        return SUBGROUP_COLS[base]
    return [base.split("=", 1)[0]]


def spec_columns(s):
    cols = {s["y"]}
    for term in s["x"]:
        cols |= {term[1]} if term[0] == "col" else set(group_cols((term[1],)))
    cols |= set(s["adjust"])
    if s["population"]:
        cols |= set(group_cols(s["population"]))
    if s["modifier"]:
        cols |= set(group_cols(s["modifier"]))
    return sorted(cols)


def families(cols):
    f = set()
    for c in cols:
        if c.startswith("amyloid_"):
            f.add("amy")
        elif c.startswith("tau_"):
            f.add("tau")
        elif c.startswith("fdg_"):
            f.add("fdg")
    return sorted(f)


def main():
    claims = [json.loads(l) for l in open(F3 / "lit/t_claims.jsonl")]
    out, nread, bad = [], Counter(), 0
    for c in claims:
        reads = []
        alts = [r for g in (c["gold"] or []) for r in lg.expand(g)]   # gold records x column-list expansions
        for i, r in enumerate(alts):
            try:
                s = compile_record(r, "A1", lg.COLUMNS)
            except Exception as e:  # noqa: BLE001
                bad += 1
                reads.append({"k": i, "error": str(e)[:200]})
                continue
            cols = spec_columns(s)
            reads.append({"k": i, "record": r, "spec_key": spec_key(s), "columns": cols, "families": families(cols)})
        keys = {x.get("spec_key") for x in reads if "spec_key" in x}
        nread[len(keys)] += 1
        out.append({"claim_id": c["claim_id"], "set": c["set"], "pmid": str(c["pmid"]), "flags": c.get("flags") or [],
                    "n_readings": len(keys), "readings": reads})
    with open(F3 / "lit/t_claim_readings.jsonl", "w") as f:
        for r in out:
            f.write(json.dumps(r, default=list) + "\n")
    print(f"claims {len(out)}; compile errors {bad}; distinct readings per claim {dict(sorted(nread.items()))}")
    print("multi-reading claims:", sum(r['n_readings'] > 1 for r in out))
    cols = Counter(c for r in out for x in r["readings"] if "columns" in x for c in set(x["columns"]))
    print("columns used (readings):", cols.most_common(40))
    print("families (claims, any reading):", Counter("+".join(sorted({f for x in r['readings'] for f in x.get('families', [])})) for r in out).most_common())


if __name__ == "__main__":
    main()
