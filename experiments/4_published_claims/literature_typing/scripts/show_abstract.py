#!/usr/bin/env python3
"""Print one sampled abstract (public PubMed text): title, year, labelled sections. usage: show_abstract.py <PMID>"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for f in ("lit/abstracts.jsonl", "lit/abstracts_enriched.jsonl"):
    for r in map(json.loads, open(ROOT / f)):
        if r["pmid"] == sys.argv[1]:
            print(f"PMID {r['pmid']} ({r['year']}) {r['title']}")
            for s in r["sections"]:
                print(f"[{s['label'] or 'text'}] {s['text']}")
            sys.exit(0)
print("not found")
