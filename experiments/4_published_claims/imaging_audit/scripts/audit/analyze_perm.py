#!/usr/bin/env python3
"""R1 analysis (provenance/addendum_R1_permutation_p.txt): analyze_audit.py unchanged, except that inside the E2
homogeneity simulation the simulated chunk p-values are clipped at 1 / (B_max + 1), mirroring the Monte Carlo floor of
the permutation p-values (the e-values of the observed tests are read from the tests file as computed).
usage: analyze_perm.py <name> [--sim 500]"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
F3 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(F3 / "scripts/stats"))
sys.path.insert(0, str(F3 / "scripts/audit"))
import evalues as ev  # noqa: E402

FLOOR = 1.0 / (10 ** 6 + 1)
_e = ev.e_mixlr
ev.e_mixlr = lambda p, n, grid=ev.D_GRID: _e(np.maximum(np.asarray(p, float), FLOOR), n, grid)

import analyze_audit  # noqa: E402

if __name__ == "__main__":
    analyze_audit.main()
