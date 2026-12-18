#!/usr/bin/env python3
"""Contested-claim sensitivity (amendment before GOLD-FINAL, 2026-11-17): E1 recomputed with e-BH (q 0.10) over the
testable claims minus gold/contested_fig3.json. usage: contested_sensitivity.py <name, e.g. CONF_confirmed>"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.dont_write_bytecode = True
F3 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(F3 / "scripts/stats"))
sys.path.insert(0, str(F3 / "scripts/audit"))
import evalues as ev  # noqa: E402
from analyze_audit import cp  # noqa: E402

name = sys.argv[1]
C = pd.read_csv(F3 / f"results/audit/{name}_claims.csv")
con = set(json.load(open(F3 / "gold/contested_fig3.json"))["claim_ids"])
S = C[~C.claim_id.isin(con)].copy()
S["disc"] = ev.ebh(S.e.to_numpy(), 0.10)
k, n = int(S.disc.sum()), len(S)
lo, hi = cp(k, n)
txt = f"{name} excluding contested ({len(C) - n} removed): E1 {k}/{n} = {k / n:.3f} [CP {lo:.3f}, {hi:.3f}]\n"
(F3 / f"results/audit/{name}_contested_sensitivity.txt").write_text(txt)
print(txt)
