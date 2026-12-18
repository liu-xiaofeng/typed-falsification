#!/usr/bin/env python3
"""R1 mechanism (synthetic data only; no study data): null rejection rate of the parametric OLS t p-value vs the
within-chunk permutation p-value (R1 code) when one exposure value is extreme (z 7.3, as in the SCAN MK6240 chunk) and
the outcome is skewed, at the chunk size of that chunk (n 92) and a larger one (n 300). Also the mean mixture-LR
e-value (should be <= 1 for a valid e-value). -> results/audit/R1_sim_leverage.csv"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.dont_write_bytecode = True
F3 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(F3 / "scripts/audit"))
sys.path.insert(0, str(F3 / "scripts/stats"))
import evalues as ev  # noqa: E402
import run_audit_perm as rp  # noqa: E402

REPS, B = 10000, 2000
rp.BLOCKS, rp.H = (B,), 10 ** 9          # fixed B (no sequential stop) for a clean calibration curve
rows = []
for n in (92, 300):
    for outcome in ("normal", "skewed (exp^2)"):
        for lev in (False, True):
            rng = np.random.default_rng([n, int(lev), int(outcome == "normal")])
            pp, pm = np.empty(REPS), np.empty(REPS)
            for i in range(REPS):
                x = rng.standard_normal(n)
                if lev:
                    x[0] = 7.3
                y = rng.standard_normal(n) if outcome == "normal" else rng.exponential(1, n) ** 2
                t, p, _, _, _ = rp.perm_test(x, np.ones((n, 1)), y, np.random.default_rng([7, n, i, int(lev)]))
                pp[i], pm[i] = stats.t.sf(t, n - 2), p
            for kind, p in (("parametric", pp), ("permutation", pm)):
                e = ev.e_mixlr(p, np.full(REPS, float(n)))
                rows.append({"n": n, "outcome": outcome, "extreme_point": lev, "p_value": kind,
                             **{f"rate_{a}": float(np.mean(p <= a)) for a in (0.05, 0.01, 0.002, 0.001)},
                             "mean_e": float(e.mean()), "share_e_ge_20": float(np.mean(e >= 20))})
            print(rows[-2], rows[-1], flush=True)
pd.DataFrame(rows).to_csv(F3 / "results/audit/R1_sim_leverage.csv", index=False)
