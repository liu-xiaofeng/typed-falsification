#!/usr/bin/env python3
"""R1 comparison (provenance/addendum_R1_permutation_p.txt): preregistered (parametric p) vs floor-only (parametric p
clipped at 1e-6) vs R1 (within-chunk permutation p). Aggregates only. Applies the headline rule written before R1.
usage: compare_R1.py [CONF]  -> results/audit/<T>_R1_comparison.txt"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
F3 = Path(__file__).resolve().parents[2]
A = F3 / "results/audit"
T = sys.argv[1] if len(sys.argv) > 1 else "CONF"
ARMS = [("prereg", f"{T}_confirmed"), ("floor-only", f"{T}_floor_confirmed"), ("R1 permutation", f"{T}_pperm_confirmed")]


def parse(name):
    s = (A / f"{name}_summary.txt").read_text()
    e1 = re.search(r"E1 discovered (\d+)/(\d+) = ([\d.]+) \[CP ([\d.]+), ([\d.]+)", s)
    e2 = re.search(r"E2 discordant (\d+)/(\d+) = ([\d.]+)", s)
    ex = re.findall(r"rho ([\d.]+)\): ([\d.]+) \[([\d.]+), ([\d.]+)\]; excess ([+\-\d.]+); P\(sim >= obs\) ([\d.]+)", s)
    rv = re.search(r"E3 reversals (\d+)/\d+: (.*)", s)
    return dict(k=int(e1[1]), n=int(e1[2]), e1=float(e1[3]), lo=float(e1[4]), hi=float(e1[5]),
                e2k=int(e2[1]), e2n=int(e2[2]), e2=float(e2[3]),
                exp={r[0]: (float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5])) for r in ex},
                rev=rv[2].strip(), nrev=int(rv[1]))


def n2(name):
    p = A / f"{name}_N2.txt"
    if not p.exists():
        return None
    d = [int(x) for x in re.search(r"per permutation \[([\d, ]+)\]", p.read_text())[1].split(",")]
    return sum(x > 0 for x in d), len(d), sum(d)


def main():
    S = {lab: parse(nm) for lab, nm in ARMS}
    lines = [f"R1 comparison ({T}; post-preregistration robustness)", ""]
    lines.append(f"{'':16s} {'E1':>22s}   {'E2 obs':>12s}  {'E2 exp rho0.8 [95%]':>22s}  {'excess':>7s}  {'P':>6s}  "
                 f"{'E3':>3s}  {'N2 perms with FD':>17s}")
    for lab, nm in ARMS:
        s = S[lab]
        mu, lo, hi, exc, p = s["exp"]["0.8"]
        z = n2(nm)
        lines.append(f"{lab:16s} {s['k']:>4d}/{s['n']} = {s['e1']:.3f} [{s['lo']:.3f}, {s['hi']:.3f}]   "
                     f"{s['e2k']:>3d}/{s['e2n']} {s['e2']:.3f}  {mu:.3f} [{lo:.3f}, {hi:.3f}]  {exc:+.3f}  "
                     f"{'<0.002' if p == 0 else f'{p:.3f}':>6s}  {s['nrev']:>3d}  "
                     + (f"{z[0]}/{z[1]} (total FD {z[2]})" if z else "n/a"))
    lines.append("E2 at other correlations: " + "; ".join(
        f"{lab}: " + ", ".join(f"rho {r} excess {v[3]:+.3f} P {v[4]:.3f}" for r, v in S[lab]["exp"].items() if r != "0.8")
        for lab, _ in ARMS))
    # claim-level verdict changes
    C = {lab: pd.read_csv(A / f"{nm}_claims.csv").set_index("claim_id") for lab, nm in ARMS}
    a, b = C["prereg"].disc, C["R1 permutation"].disc.reindex(C["prereg"].index)
    lines += ["", f"claims discovered in both {int((a & b).sum())}; prereg only {int((a & ~b.fillna(False)).sum())}; "
                  f"R1 only {int((~a & b.fillna(False)).sum())}; testable in prereg but not R1 {int(b.isna().sum())}",
              f"   prereg-only claims: {sorted(a.index[a & ~b.fillna(False)])}",
              f"   R1-only claims: {sorted(a.index[~a & b.fillna(False)])}"]
    f_ = C["floor-only"].disc.reindex(a.index)
    lines.append(f"floor-only vs prereg: lost {int((a & ~f_).sum())}, gained {int((~a & f_).sum())}  (Monte Carlo "
                 f"resolution alone); floor-only vs R1: lost {int((f_ & ~b.fillna(False)).sum())}, gained "
                 f"{int((~f_ & b.fillna(False)).sum())} (anti-conservatism of the parametric p beyond resolution)")
    # test-level calibration of the parametric p
    t = pd.read_csv(A / f"{T}_pperm_confirmed_tests.csv")
    t = t[t.eligible & ~t.source & t.p.notna()]
    r = np.log10(t.p) - np.log10(t.p_param.clip(1e-300))
    mid = (t.p_param > 1e-4) & (t.p_param < 0.5)
    lines += ["", f"tests {len(t)}: log10(p_perm / p_param) median {r.median():+.3f}; in 1e-4 < p_param < 0.5 "
                  f"median {r[mid].median():+.3f}, share p_perm > 2 x p_param {(r[mid] > np.log10(2)).mean():.3f}",
              f"   OLS tests: same; logit (Wald) tests: median {r[t.y_mode.isin(['binary', 'level_vs'])].median():+.3f}",
              f"   tests with p_param < 1e-3 but p_perm > 1e-2: {int(((t.p_param < 1e-3) & (t.p > 1e-2)).sum())}; "
              f"chunks: {t.chunk[(t.p_param < 1e-3) & (t.p > 1e-2)].value_counts().head(5).to_dict()}"]
    # headline rule (addendum, fixed before R1)
    s0, s1 = S["prereg"], S["R1 permutation"]
    c1 = abs(s1["e1"] - s0["e1"]) <= 0.05
    c2 = s1["exp"]["0.8"][3] > 0 and s1["exp"]["0.8"][4] < 0.05
    c3 = s1["rev"] == s0["rev"]
    lines += ["", f"HEADLINE RULE: E1 within 0.05 {c1}; E2 still met {c2}; same reversal set {c3} -> "
                  + ("AGREE: main text keeps the preregistered numbers + one sentence; R1 in Extended Data"
                     if c1 and c2 and c3 else "DIFFER: main-text headline switches to R1; preregistered alongside")]
    out = A / f"{T}_R1_comparison.txt"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
