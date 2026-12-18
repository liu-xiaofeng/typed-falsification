#!/usr/bin/env python3
"""Validate a second-annotator fill file (format + compilation with the frozen compiler; no gold is read).
usage: check_blind_F.py gold/blind_F/fill_<k>.jsonl"""
import json
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import lit_gold as lg  # noqa: E402

path = Path(sys.argv[1])
k = re.search(r"fill_(\d+)", path.name).group(1)
want = re.findall(r"^### (F\d{3})", (ROOT / f"gold/blind_F/FORM_{k}.md").read_text(), re.M)
rows = [json.loads(l) for l in open(path) if l.strip()]
seen, probs = set(), 0
for x in rows:
    p = []
    for f in ("item", "class", "reason", "gold", "flags"):
        if f not in x:
            p.append(f"missing {f}")
    if not p:
        if x["item"] in seen:
            p.append("duplicate item")
        seen.add(x["item"])
        if x["class"] not in lg.CLASSES:
            p.append(f"class {x['class']!r}")
        elif x["class"] == "T":
            if x["reason"] is not None:
                p.append("T must have reason null")
            if not x["gold"]:
                p.append("T needs a gold list")
            else:
                try:
                    lg.gold_specs(x)
                except Exception as e:  # noqa: BLE001
                    p.append(f"gold does not compile: {type(e).__name__}: {e}")
        else:
            if x["reason"] not in lg.REASONS[x["class"]]:
                p.append(f"reason {x['reason']!r} not allowed for {x['class']}")
            if x["gold"]:
                p.append("U classes take gold null")
            if x["flags"]:
                p.append("flags are for T only")
        if set(x["flags"]) - lg.FLAGS:
            p.append(f"flags {set(x['flags']) - lg.FLAGS}")
    if p:
        probs += 1
        print(f"{x.get('item')}: {'; '.join(p)}")
miss = [w for w in want if w not in seen]
extra = sorted(seen - set(want))
print(f"{len(rows)} rows; problems {probs}; missing items {len(miss)} {miss[:10]}; items not on this form {extra[:10]}")
