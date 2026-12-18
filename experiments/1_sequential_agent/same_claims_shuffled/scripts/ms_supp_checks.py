#!/usr/bin/env python3
"""Exploratory checks of the matched shuffle (added 2026-12-13 after review 10; not prespecified). Read-only on stored
results; uses the helpers of the frozen analyze_ms.py without changing it. Output: experiments/1_sequential_agent/same_claims_shuffled/results/MS_supp_checks.txt.

1. Effective sample size: the joint permutation of the outcome block moves missing outcome values with the observed
   ones (as in the original permutation-null tables), so the number of people analyzable by the correct test changes.
   Report the change per field and repeat the primary contrast in units that kept at least 75% of their original n.
2. Runs that ended in an error on EITHER side (original structured run or shuffled run) removed pairwise.
3. Same sentence, true and false: the prespecified descriptive dual-sentence units pooled over the four fields.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

P3 = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(P3 / "experiments/1_sequential_agent/same_claims_shuffled/scripts"))
import analyze_ms as A  # noqa: E402

cpu = pd.read_csv(P3 / "experiments/1_sequential_agent/same_claims_shuffled/results/cpu_arms.csv").set_index("unit_id")
gate = pd.read_csv(P3 / "typed_falsification/results/compiler_gate.csv").set_index("unit_id")
lines = []


def orig_n(field, u):
    """n of the correct test on the original table (AD: compiler gate; other fields: unit list of the benchmark)."""
    if field == "ad":
        return float(gate.loc[u["unit_id"], "n"]) if "n" in gate.columns else np.nan
    return float(u.get("n_oracle", u.get("n", np.nan)) or np.nan)


for field in ("ad", "soc", "gen", "nh"):
    pf, _ = A.select(field)
    rows = []
    for u in pf:
        s = A.load_run(A.ms_dir(field, u) / f"{u['run_id']}.json")
        o = A.load_run(A.orig_dir(field, u) / f"{u['run_id']}.json")
        rows.append(dict(unit_id=u["unit_id"], s_res=s["res"], s_err=s["error"] or s["timeout"], o_res=o["res"],
                         o_err=o["error"] or o["timeout"], n0=orig_n(field, u), n1=float(cpu.loc[u["unit_id"], "n_correct"]),
                         c_shuf=bool(cpu.loc[u["unit_id"], "reject_correct"])))
    R = pd.DataFrame(rows)
    lines.append(f"{field}: primary set n = {len(R)}; sequential original {int(R.o_res.sum())}, shuffled {int(R.s_res.sum())}")
    if R.n0.notna().all():
        ratio = R.n1 / R.n0
        lines.append(f"  effective n of the correct test: mean {R.n0.mean():.1f} -> {R.n1.mean():.1f}; smaller in "
                     f"{int((R.n1 < R.n0).sum())} of {len(R)} units; equal in {int((R.n1 == R.n0).sum())}")
        K = R[ratio >= 0.75]
        lines.append(f"  units keeping >= 75% of n: {len(K)}; sequential original {int(K.o_res.sum())}/{len(K)}, shuffled "
                     f"{int(K.s_res.sum())}/{len(K)}; correct test on shuffled {int(K.c_shuf.sum())}/{len(K)}")
    else:
        lines.append(f"  effective n on the shuffled copies: min {R.n1.min():.0f}, max {R.n1.max():.0f} (original n not stored "
                     f"per unit for this field)")
    E = R[~(R.s_err | R.o_err)]
    lines.append(f"  pairs without an error on either side: {len(E)}; sequential original {int(E.o_res.sum())}, shuffled "
                 f"{int(E.s_res.sum())}")
    worst = (R.o_res & ~R.o_err).sum() - (R.s_res | R.s_err).sum()
    lines.append(f"  extreme scoring (errors count as support on the shuffled side, as no support on the original side): "
                 f"difference {worst / len(R):+.3f}")

# 3. dual-sentence units, pooled (from the frozen summary lines)
txt = (P3 / "experiments/1_sequential_agent/same_claims_shuffled/results/MS_summary.txt").read_text()
import re  # noqa: E402
tot = np.zeros(7, int)
for m in re.finditer(r"(\d+) false units .*?\((\d+) true units\): sequential shuffled (\d+)/\d+, false (\d+)/\d+, true (\d+)/\d+; "
                     r"correct test shuffled \d+/\d+, false (\d+)/\d+, true (\d+)/\d+", txt):
    tot += np.array([int(g) for g in m.groups()])
nf, nt, sh, sf, stt, cf, ct = tot
lines.append(f"dual-sentence units, four fields pooled: false units {nf}, true units {nt}; sequential agent shuffled {sh}/{nf}, "
             f"false {sf}/{nf}, true {stt}/{nt}; correct test false {cf}/{nf}, true {ct}/{nt}")
out = P3 / "experiments/1_sequential_agent/same_claims_shuffled/results/MS_supp_checks.txt"
out.write_text("\n".join(lines) + "\n")
print("\n".join(lines))
