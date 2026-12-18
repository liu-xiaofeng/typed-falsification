#!/usr/bin/env python3
"""NOTE S-V2d of provenance/prespecified_Fig3.txt: the corrected audit. Copies every CONF_* per-test table of
results/audit/ to results/audit_sv/ with the ten adjudicated paper-cohort pairs of VAL-S
(experiments/3_record_checks/consistency_checks/results/VAL_S_confirmed_missed.json) marked as source cohorts (source = True); nothing else changes.
Controls (no source cohorts) and R1_sim_leverage.csv are copied unchanged. Floor arms are not copied: run_sv.sh rebuilds
them from the corrected tables with the frozen floor_only.py. Then builds the shadow root ../fig3_audit_sv/ (a copy of
scripts/, symlinks to lit/, gold/, provenance/, and results/audit -> results/audit_sv) so that the frozen analysis
scripts, which locate everything relative to their own path, read and write the corrected directory.
Aggregates only (per-test n, stat, p, e)."""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, t as tdist

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stats"))
import evalues as ev  # noqa: E402

# 2026-12-13 (numerical fix, README §8.62): the frozen run stored the reverse-direction P value as 1 - p, which is 0 (or
# imprecise) when p rounds to 1 in double precision, and the e-value code then clips it to 1e-300. Where 1 - p < 1e-10
# the reverse tail is recomputed from the signed statistic: t with n - 2 degrees of freedom for the single-predictor
# linear models below (checked against the stored p of their other blocks), the normal for the logistic control K1.
NORMAL_READINGS = ("K1 ",)
T_READINGS = ("K2 ", "K3 ", "K5 ", "K6 ", "Le361_5", "Le512_2", "Lf1271_1")


def stable_flip(T):
    if not {"p", "p_flip", "e_flip", "stat", "n"} <= set(T.columns):
        return T, 0
    bad = (1.0 - T.p) < 1e-10
    bad &= T.stat.notna()
    for i in T.index[bad]:
        cid = str(T.at[i, "claim_id"])
        if cid.startswith(NORMAL_READINGS):
            pf = float(norm.cdf(T.at[i, "stat"]))
        elif cid.startswith(T_READINGS):
            pf = float(tdist.cdf(T.at[i, "stat"], T.at[i, "n"] - 2))
        else:
            raise SystemExit(f"stable_flip: unknown model for {cid}; add it explicitly")
        T.at[i, "p_flip"] = pf
        T.at[i, "e_flip"] = float(ev.e_mixlr(np.array([pf]), np.array([T.at[i, "n"]]))[0])
    return T, int(bad.sum())



F3 = Path(__file__).resolve().parents[2]
A, SV = F3 / "results/audit", F3 / "results/audit_sv"
SV.mkdir(exist_ok=True)
conf = {(str(p), c) for p, c in json.load(open(F3.parents[2] / "experiments/3_record_checks/consistency_checks/results/VAL_S_confirmed_missed.json"))}
lines = []
for f in sorted(A.glob("CONF_*_tests.csv")):
    if "_floor_" in f.name:
        continue
    T = pd.read_csv(f, dtype={"pmid": str}, low_memory=False)
    if "controls" not in f.name:
        hit = pd.Series([(p, c) in conf for p, c in zip(T.pmid.astype(str), T.cohort)], index=T.index)
        newly = hit & ~T.source.astype(bool)
        T.loc[hit, "source"] = True
        lines.append(f"{f.name}: rows {len(T)}; newly source {int(newly.sum())} (eligible {int((newly & T.eligible).sum())})")
    T, nfix = stable_flip(T) if "pperm" not in f.name else (T, 0)   # permutation tables: p_flip comes from the permutations
    if nfix:
        lines.append(f"{f.name}: reverse tail recomputed from the statistic in {nfix} rows")
    T.to_csv(SV / f.name, index=False)
for n in ("R1_sim_leverage.csv",):
    shutil.copy2(A / n, SV / n)
for n in A.glob("CONF_*controls_*"):
    if not n.name.endswith("_tests.csv"):
        shutil.copy2(n, SV / n.name)
R = F3.parents[2] / "fig3_audit_sv"
if R.exists():
    shutil.rmtree(R / "scripts")
R.mkdir(exist_ok=True)
shutil.copytree(F3 / "scripts", R / "scripts", ignore=shutil.ignore_patterns("__pycache__", "*.bak"))
for d in ("lit", "gold", "provenance"):
    if not (R / d).exists():
        (R / d).symlink_to(F3 / d)
(R / "results").mkdir(exist_ok=True)
if not (R / "results/audit").exists():
    (R / "results/audit").symlink_to(SV)
print("\n".join(lines))
print(f"pairs {len(conf)}; tables written to {SV}; shadow root {R}")
