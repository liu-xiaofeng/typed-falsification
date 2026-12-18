#!/usr/bin/env python3
"""Part P step 1: choose the 80 paraphrase source claims and assign 4 operators to each (PLAN §4.1-4.2; seeded).
Sources: all 29 distinct E3 / E3b claim texts; 36 E2 texts (F1, F2, F3 x truth stratum x wording, 3 per cell); 15 E1
texts (simple random). E2 truth is defined per (text, world): 27 E2 texts are true in some worlds and false in others,
so the truth stratum of a TEXT is "has >= 1 true unit" vs "all units false" (clarification of PLAN §4.1). Operators drawn without replacement from those applicable to the source's gold record:
  O1 outcome polarity     outcome has a clinical pole or a named opposite pole (polarity column, FDG, hippocampus)
  O2 exposure polarity    an exposure has a named opposite pole (FDG -> hypometabolism, hippocampus -> atrophy, cognition)
  O3 reversed framing, O4 syntax, O5 hedged register, O6 lay register   all claims
  O7 adjustment wording   independent_association only
  O8 subgroup wording     modification (or a stated population) only
Benchmark claims are synthetic text; no data are read. Writes para/sources.jsonl and prints counts.
"""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
FT = ROOT.parents[2] / "typed_falsification"
SEED = 20261120
POLE_OUT = {"mmse", "mmse_slope_per_year", "mmse_decline_per_year", "cdr_sb", "cdr_global", "adas_cog13",
            "cdr_sb_slope_per_year", "adas_cog13_slope_per_year", "progressed_to_worse_diagnosis", "diagnosis"}


def pole_col(c):
    return c.startswith("fdg_") or c.startswith("hippocampus_") or c in POLE_OUT


def ops_for(g):
    ops = []
    if pole_col(g["outcome"]["column"]):
        ops.append("O1")
    exps = g.get("exposures") or [g.get("exposure")]
    if any("column" in e and pole_col(e["column"]) for e in exps):
        ops.append("O2")
    ops += ["O3", "O4", "O5", "O6"]
    if g["type"] == "independent_association":
        ops.append("O7")
    if g["type"] == "modification" or g.get("population"):
        ops.append("O8")
    return ops


def main():
    U = [json.loads(l) for l in open(FT / "units/units.jsonl")]
    by = defaultdict(list)
    for u in U:
        by[(u["bench"], u["claim"])].append(u)
    rng = random.Random(SEED)
    chosen = sorted(k for k in by if k[0] in ("E3", "E3b"))
    e2 = defaultdict(list)
    for k, us in by.items():
        if k[0] == "E2":
            u = us[0]
            e2[(u["family"], any(x["truth"] for x in us), u["wording"])].append(k)
    for cell in sorted(e2):
        chosen += rng.sample(sorted(e2[cell]), 3)
    chosen += rng.sample(sorted(k for k in by if k[0] == "E1"), 15)
    rows = []
    for i, k in enumerate(chosen, start=1):
        us = by[k]
        u = us[0]
        g = u["gold"][0]
        ops = ops_for(g)
        pick = sorted(rng.sample(ops, 4))
        rows.append(dict(src_id=f"P{i:03d}", bench=k[0], family=u["family"], has_true=any(x["truth"] for x in us),
                         n_true_units=sum(x["truth"] for x in us), wording=u["wording"],
                         claim=k[1], gold=u["gold"], dict_id=u["dict_id"], applicable_ops=ops, ops=pick,
                         unit_ids=sorted(x["unit_id"] for x in us)))
    with open(ROOT / "para/sources.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"{len(rows)} sources; by bench/family {dict(Counter((r['bench'], r['family']) for r in rows))}")
    print(f"source units covered {sum(len(r['unit_ids']) for r in rows)}; operators {dict(sorted(Counter(o for r in rows for o in r['ops']).items()))}")
    print(f"E2 cells {dict(Counter((r['family'], r['has_true'], r['wording']) for r in rows if r['bench'] == 'E2'))}")


if __name__ == "__main__":
    main()
