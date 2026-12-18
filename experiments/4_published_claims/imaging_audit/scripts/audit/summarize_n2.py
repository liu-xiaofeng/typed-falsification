#!/usr/bin/env python3
"""N2 summary: discoveries across the permuted runs (all false). usage: summarize_n2.py <name> <n_perm>"""
import sys
from pathlib import Path

import pandas as pd

F3 = Path(__file__).resolve().parents[2]
name, k = sys.argv[1], int(sys.argv[2])
d = [int(pd.read_csv(F3 / f"results/audit/{name}_perm{s}_claims.csv").disc.sum()) for s in range(1, k + 1)]
r = [int(pd.read_csv(F3 / f"results/audit/{name}_perm{s}_claims.csv").rev.sum()) for s in range(1, k + 1)]
txt = (f"N2 {name}: {k} permutations; discoveries per permutation {d} (mean {sum(d) / k:.2f}); share with >= 1 "
       f"discovery {sum(x > 0 for x in d) / k:.2f}; reversals {r}\n")
(F3 / f"results/audit/{name}_N2.txt").write_text(txt)
print(txt)
