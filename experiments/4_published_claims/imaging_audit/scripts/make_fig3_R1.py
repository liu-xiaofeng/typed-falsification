#!/usr/bin/env python3
"""Extended Data figure for R1 (post-preregistration robustness; aggregates and synthetic data only; English text).
(a) mechanism, synthetic: null rejection rate at alpha 0.001, parametric vs permutation p, by scenario;
(b) test level, C2 + E: parametric vs permutation p of every confirmed-arm test;
(c) N2: permutations (of 20) with >= 1 false discovery, preregistered / floor-only / permutation p;
(d) E1 and (e) E2 under the preregistered and permutation p-values. -> figures/fig3_R1_robustness.png"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
F3 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(next(p for p in F3.parents if (p / "shared/vizstyle.py").exists()) / "shared"))
sys.path.insert(0, str(F3 / "scripts/audit"))
import vizstyle as vz  # noqa: E402
from analyze_audit import cp  # noqa: E402

vz.apply()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

A = F3 / "results/audit"
COL = {"parametric": vz.CAT[1], "permutation": vz.CAT[0], "floor": vz.CAT[3]}


def summ(name):
    s = (A / f"{name}_summary.txt").read_text()
    e1 = re.search(r"E1 discovered (\d+)/(\d+)", s)
    e2 = re.search(r"E2 discordant (\d+)/(\d+) = ([\d.]+)", s)
    ex = re.search(r"rho 0\.8\): ([\d.]+) \[([\d.]+), ([\d.]+)\]; excess ([+\-\d.]+); P\(sim >= obs\) ([\d.]+)", s)
    return int(e1[1]), int(e1[2]), int(e2[1]), int(e2[2]), [float(x) for x in ex.groups()]


def n2(name):
    t = (A / f"{name}_N2.txt").read_text()
    return [int(x) for x in re.search(r"per permutation \[([\d, ]+)\]", t)[1].split(",")]


def main():
    fig = plt.figure(figsize=(16, 9.2))
    gs = fig.add_gridspec(2, 6, wspace=0.9, hspace=0.5, left=0.06, right=0.985, top=0.9, bottom=0.08)

    # (a) mechanism
    ax = fig.add_subplot(gs[0, 0:3])
    S = pd.read_csv(A / "R1_sim_leverage.csv")
    S["scen"] = np.where(S.outcome.str.startswith("normal"), "normal y", "skewed y") + \
        np.where(S.extreme_point, "\n+ extreme x", "")
    scen = list(dict.fromkeys(S.scen))
    w = 0.38
    for j, n in enumerate((92, 300)):
        for i, sc in enumerate(scen):
            for k, pv in enumerate(("parametric", "permutation")):
                r = S[(S.n == n) & (S.scen == sc) & (S.p_value == pv)].iloc[0]
                x = j * (len(scen) + 1) + i + (k - 0.5) * w
                ax.bar(x, r["rate_0.001"], width=w * 0.92, color=COL[pv])
                if pv == "parametric" and r["rate_0.001"] > 0.002:
                    ax.text(x, r["rate_0.001"] + 0.0003, f"{r['rate_0.001'] / 0.001:.0f}x", ha="center", va="bottom",
                            fontsize=8)
        ax.text(j * (len(scen) + 1) + (len(scen) - 1) / 2, 0.0128, f"n = {n}", ha="center", fontsize=9,
                fontweight="bold")
    ax.axhline(0.001, color=vz.INK, lw=0.9, ls="--")
    ax.text(len(scen), 0.00115, "nominal\n0.001", fontsize=7.5, va="bottom", ha="center")
    ax.text(0.99, 0.80, "extreme x: one exposure value at z = 7.3\n(as in the SCAN MK6240 chunk, n 92)\nskewed y: exponential squared",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.5, color=vz.MUTED)
    ax.set_xticks([j * (len(scen) + 1) + i for j in range(2) for i in range(len(scen))], scen * 2, fontsize=7.5)
    ax.set_xlim(-0.8, 2 * len(scen) + 0.6)
    ax.set_ylim(0, 0.0138)
    ax.set_ylabel("False-positive rate at alpha 0.001")
    ax.legend(handles=[Line2D([], [], color=COL[k], lw=6, label=f"{k} p") for k in ("parametric", "permutation")],
              frameon=False, loc="upper left", fontsize=8)
    ax.set_title("a  Mechanism (synthetic, 10,000 nulls each): one extreme PET value + skewed outcome", loc="left")

    # (b) test level
    ax = fig.add_subplot(gs[0, 3:6])
    T = pd.read_csv(A / "CONF_pperm_confirmed_tests.csv")
    T = T[T.eligible & ~T.source & T.p.notna()]
    lg = T.y_mode.isin(["binary", "level_vs"])
    for m, lab, c in ((~lg, "continuous outcome (OLS t)", vz.CAT[0]), (lg, "binary outcome (logit Wald z)", vz.CAT[2])):
        ax.scatter(-np.log10(T.p_param[m].clip(1e-12)), -np.log10(T.p[m]), s=6, color=c, alpha=0.5, lw=0,
                   label=f"{lab} ({int(m.sum())})")
    ax.plot([0, 12], [0, 12], color=vz.MUTED, lw=0.8)
    ax.axhline(6, color=vz.MUTED, lw=0.8, ls=":")
    ax.text(0.2, 6.15, "Monte Carlo floor (10^6 permutations)", fontsize=7.5, color=vz.MUTED)
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 6.8)
    ax.set_xlabel("-log10 p, parametric (preregistered; clipped at 12)")
    ax.set_ylabel("-log10 p, within-chunk permutation")
    ax.legend(frameon=False, loc="lower right", fontsize=8, markerscale=2.5)
    ax.set_title(f"b  All {len(T):,} confirmed-arm tests in C2 + E", loc="left")

    # (c) N2
    ax = fig.add_subplot(gs[1, 0:2])
    arms = [("preregistered", "CONF_confirmed", COL["parametric"]), ("floor only", "CONF_floor_confirmed", COL["floor"]),
            ("permutation p", "CONF_pperm_confirmed", COL["permutation"])]
    for i, (lab, nm, c) in enumerate(arms):
        d = n2(nm)
        k = sum(x > 0 for x in d)
        lo, hi = cp(k, len(d))
        ax.bar(i, k / len(d), color=c, width=0.6)
        ax.plot([i, i], [lo, hi], color=vz.INK, lw=1.2)
        ax.text(i + 0.33, k / len(d), f"{k}/{len(d)}", va="center", ha="left", fontsize=8.5)
    ax.axhline(0.10, color=vz.INK, lw=0.9, ls="--")
    ax.text(0.62, 0.105, "q = 0.10", fontsize=8, ha="center", va="bottom")
    ax.set_xticks(range(3), [a[0] for a in arms], fontsize=8)
    ax.set_ylim(0, 0.45)
    ax.set_ylabel("Outcome permutations with >= 1 discovery")
    ax.set_title("c  Permutation null (N2, 20 runs)", loc="left")

    # (d) E1, (e) E2
    P, R = summ("CONF_confirmed"), summ("CONF_pperm_confirmed")
    ax = fig.add_subplot(gs[1, 2:4])
    for i, (lab, s, c) in enumerate((("preregistered", P, COL["parametric"]), ("permutation p", R, COL["permutation"]))):
        lo, hi = cp(s[0], s[1])
        ax.bar(i, s[0] / s[1], color=c, width=0.6)
        ax.plot([i, i], [lo, hi], color=vz.INK, lw=1.2)
        ax.text(i, hi + 0.02, f"{s[0]}/{s[1]}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(range(2), ["preregistered", "permutation p"], fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Claims discovered (e-BH, q = 0.10)")
    ax.set_title("d  Out-of-cohort replication (E1)", loc="left")

    ax = fig.add_subplot(gs[1, 4:6])
    for i, (lab, s, c) in enumerate((("preregistered", P, COL["parametric"]), ("permutation p", R, COL["permutation"]))):
        kd, nd, (mu, l2, h2, ex, p) = s[2], s[3], s[4]
        lo, hi = cp(kd, nd)
        x = i * 2.6
        ax.bar(x, kd / nd, color=c, width=0.9)
        ax.plot([x, x], [lo, hi], color=vz.INK, lw=1.2)
        ax.bar(x + 1, mu, color=vz.GRID, width=0.9)
        ax.plot([x + 1, x + 1], [l2, h2], color=vz.INK, lw=1.2)
        ax.text(x + 0.5, max(hi, h2) + 0.015, f"excess {ex:+.3f}\n" + ("P < 0.002" if p == 0 else f"P = {p:.3f}"),
                ha="center", va="bottom", fontsize=8)
    ax.set_xticks([0, 1, 2.6, 3.6], ["observed", "expected", "observed", "expected"], fontsize=8)
    ax.text(0.5, -0.12, "preregistered", ha="center", transform=ax.get_xaxis_transform(), fontsize=8.5)
    ax.text(3.1, -0.12, "permutation p", ha="center", transform=ax.get_xaxis_transform(), fontsize=8.5)
    ax.set_ylim(0, 0.45)
    ax.set_ylabel("Multi-reading claims with discordant verdicts")
    ax.set_title("e  Verdict depends on the reading (E2)", loc="left")

    fig.suptitle("Extended Data  Fig 3 results with assumption-free within-chunk permutation p-values (post-preregistration)",
                 x=0.06, ha="left", fontsize=13, fontweight="bold")
    out = F3 / "figures/fig3_R1_robustness.png"
    fig.savefig(out, dpi=200)
    print("wrote", out)


if __name__ == "__main__":
    main()
