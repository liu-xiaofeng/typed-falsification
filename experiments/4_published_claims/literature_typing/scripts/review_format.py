#!/usr/bin/env python3
"""Format / time review of typing runs (NOT scoring: no gold, no execution, no data).
usage: review_format.py <exp> [<exp> ...]
Per exp: files, status counts, retries, truncations, wall time and completion tokens per unit, validator errors.
"""
import json
import statistics as st
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]   # experiments/4_published_claims/literature_typing (copy of typed_falsification/scripts/review_format.py)

for exp in sys.argv[1:]:
    R = [json.load(open(f)) for f in sorted((ROOT / "runs" / exp).glob("*.json"))]
    if not R:
        print(f"{exp}: no run files"); continue
    sec = [r["seconds"] for r in R]
    tok = [sum((a.get("completion_tokens") or 0) for a in r["attempts"]) for r in R]
    fin = Counter(a.get("finish_reason") for r in R for a in r["attempts"])
    errs = Counter((a.get("error") or "")[:110] for r in R for a in r["attempts"] if a.get("error"))
    print(f"{exp}: {len(R)} files; status {dict(Counter(r['status'] for r in R))}; "
          f"retried {sum(r['n_attempts'] > 1 for r in R)}; finish {dict(fin)}; "
          f"sec median {st.median(sec):.1f} max {max(sec):.1f}; tokens median {st.median(tok):.0f} max {max(tok)}")
    for e, n in errs.most_common(5):
        print(f"   validator error x{n}: {e}")
