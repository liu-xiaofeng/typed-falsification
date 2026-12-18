#!/usr/bin/env python3
"""Blind second-coder form for the exploratory L2 failure anatomy (report §3.3). Takes the 49 q38 A1 L2 failures from
results/explore_L2_errors_q38A1.txt (public claim text, gold record, typed record; no data), shuffles them (seed
20261123), assigns neutral ids X01..X49 and writes gold/blind_L2cat/FORM.md (no categories, no claim ids) and the key
provenance/_KEY_blind_L2cat.json (id -> claim_id). The first coder's categories stay in
results/explore_L2_categories_q38A1.csv, which the second coder must not open.
usage: make_blind_L2cat.py"""
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261123

CATS = """CATEGORIES (choose exactly one per item; the item header tells you whether the agent refused or typed)

Refusals (the agent returned "untypable" although the gold is typable):
- R1  The claim names a construct for which the dictionary offers SEVERAL candidate columns (e.g. several cognitive
      slope columns, several regions, two hippocampal columns), and the agent refused because it could not choose one.
- R2  The claim's quantity or group differs IN KIND from any dictionary column (e.g. a visual read, a positivity or
      status label, a voxel count, an event time, a different PET metric or pattern), so mapping it needs a written
      convention; the agent refused, while the gold applies such a convention.
- R3  The agent refused because it misread the dictionary (e.g. said a column or subgroup does not exist when it does).

Typed records that differ from the gold:
- A1  Same contrast, different orientation: the record expresses the same comparison with roles or reference group
      written differently (e.g. group membership as exposure and the measure as outcome, instead of the measure as
      exposure and a diagnosis level as outcome), so the compiled test differs from the gold.
- A2  Composite vs named sub-regions: the agent used a composite / summary column where the gold uses the specific
      region(s) the claim names (or the reverse).
- A3  Cognitive impairment / cognitive performance read as clinical diagnosis instead of a cognitive score column.
- A4  Another defensible operationalisation of the claim that differs from the gold (e.g. continuous vs dichotomised
      exposure, a different but reasonable group definition, an adjustment where the gold has none).
- E   Substantive misreading: the record states something the claim does not say (wrong quantity, wrong direction, wrong
      population, a contradiction of the claim).
"""


def parse(path):
    items, cur = [], None
    for line in open(path):
        m = re.match(r"### (\S+) \[(\w+)\] flags=(.*)$", line.rstrip("\n"))
        if m:
            cur = dict(claim_id=m.group(1), status=m.group(2), flags=m.group(3))
            items.append(cur)
            continue
        if cur is None:
            continue
        m = re.match(r"\s+(claim|gold |typed): (.*)$", line.rstrip("\n"))
        if m:
            cur[m.group(1).strip()] = m.group(2)
    return items


def main():
    items = parse(ROOT / "results/explore_L2_errors_q38A1.txt")
    assert len(items) == 49 and all({"claim", "gold", "typed"} <= set(x) for x in items), "parse failed"
    lit = {c["claim_id"]: c for f in ("claims_test", "claims_enriched") for c in map(json.loads, open(ROOT / f"lit/{f}.jsonl"))}
    random.Random(SEED).shuffle(items)
    key, out = {}, ["# Blind second coding: why did the typing agent's record differ from the gold? (public text only)", "",
                    "Each item is a published claim (PubMed abstract), the gold record(s) of the study's annotation "
                    "guideline (lit/GUIDELINE_v1.md; a list inside \"column\" means any one of those columns), and the "
                    "typing agent's output. The agent's output was scored WRONG or REFUSED against the gold. Code WHY.",
                    "", CATS, "", "## Items", ""]
    for k, x in enumerate(items, start=1):
        xid = f"X{k:02d}"
        key[xid] = x["claim_id"]
        st = "REFUSED (untypable)" if x["status"] == "untypable" else "TYPED (record differs from gold)"
        out += [f"### {xid} — {st}; PMID {lit[x['claim_id']]['pmid']}",
                f"- claim: {x['claim']}", f"- gold : {x['gold']}   gold flags: {x['flags']}", f"- agent: {x['typed']}", ""]
    d = ROOT / "gold/blind_L2cat"
    d.mkdir(parents=True, exist_ok=True)
    (d / "FORM.md").write_text("\n".join(out))
    json.dump(dict(seed=SEED, key=key), open(ROOT / "provenance/_KEY_blind_L2cat.json", "w"), indent=1)
    print(f"gold/blind_L2cat/FORM.md: {len(items)} items; key provenance/_KEY_blind_L2cat.json")


if __name__ == "__main__":
    main()
