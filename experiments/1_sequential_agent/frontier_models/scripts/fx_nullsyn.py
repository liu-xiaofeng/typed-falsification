#!/usr/bin/env python3
"""FX permutation-null tables on the SYNTHETIC D table: same procedure as experiments/1_sequential_agent/imaging_test_beds/scripts/make_null_tables.py
(outcome block permuted jointly at person level, seeds 1000 + k) -> experiments/1_sequential_agent/frontier_models/data/null_tables_syn/perm_XX/."""
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
P3 = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(P3 / "experiments/1_sequential_agent/imaging_test_beds/scripts"))
from make_null_tables import OUTCOMES, PERMS  # noqa: E402

SYN = P3 / "experiments/1_sequential_agent/frontier_models/data/synth_D"
t = pd.read_csv(SYN / "adni_pet_cohort.csv")
for k in PERMS:
    idx = np.random.default_rng(1000 + k).permutation(len(t))
    p = t.copy()
    p[OUTCOMES] = t[OUTCOMES].iloc[idx].to_numpy()
    d = P3 / "experiments/1_sequential_agent/frontier_models/data/null_tables_syn" / f"perm_{k:02d}"
    d.mkdir(parents=True, exist_ok=True)
    p.to_csv(d / "adni_pet_cohort.csv", index=False)
    shutil.copy(SYN / "metadata.json", d / "metadata.json")
print(f"synthetic null tables: {len(PERMS)} permutations -> experiments/1_sequential_agent/frontier_models/data/null_tables_syn")
