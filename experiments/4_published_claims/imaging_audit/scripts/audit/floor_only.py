#!/usr/bin/env python3
"""R1b floor-only decomposition (provenance/addendum_R1_permutation_p.txt): the frozen parametric chunk p-values
clipped at 1 / (B_max + 1), e-values recomputed. Separates the effect of Monte Carlo resolution from that of
anti-conservatism. Reads only test-level aggregates. usage: floor_only.py <name, e.g. CONF_confirmed>
-> results/audit/<tables>_floor_<rest>_tests.csv (then analyze_perm.py)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
F3 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(F3 / "scripts/stats"))
import evalues as ev  # noqa: E402

FLOOR = 1.0 / (10 ** 6 + 1)
name = sys.argv[1]
T = pd.read_csv(F3 / f"results/audit/{name}_tests.csv", dtype={"pmid": str})
m = T.p.notna()
for c, ce in (("p", "e"), ("p_flip", "e_flip")):
    T.loc[m, c] = np.maximum(T.loc[m, c], FLOOR)
    T.loc[m, ce] = ev.e_mixlr(T.loc[m, c].to_numpy(), T.loc[m, "n"].to_numpy(float))
tab, rest = name.split("_", 1)
out = F3 / f"results/audit/{tab}_floor_{rest}_tests.csv"
T.to_csv(out, index=False)
print(f"wrote {out.name}: {int(m.sum())} tests; clipped {int((T.loc[m, 'p'] == FLOOR).sum())}")
