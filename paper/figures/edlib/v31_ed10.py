#!/usr/bin/env python3
"""Extended Data Fig. 10 | Robustness of the audit to within-block permutation p-values (post-preregistration analysis R1).
Aggregates / test-level statistics / synthetic data only (restyle of experiments/4_published_claims/imaging_audit/scripts/make_fig3_R1.py, same inputs):
  experiments/4_published_claims/imaging_audit/results/audit/R1_sim_leverage.csv                      synthetic nulls: false-positive rate at alpha 0.001
  experiments/4_published_claims/imaging_audit/results/audit/CONF_pperm_confirmed_tests.csv           parametric and permutation p of every confirmed-arm test
  experiments/4_published_claims/imaging_audit/results/audit/CONF_{,floor_,pperm_}confirmed_N2.txt    permutation-null audit under the three p-value rules
  experiments/4_published_claims/imaging_audit/results/audit/CONF_{,pperm_}confirmed_summary.txt      E1 and E2 under the two p-value rules
-> ED10.pdf / .svg / .tiff / .png, source_data/ED10.xlsx"""
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import paperstyle as ps  # noqa: E402

ps.apply()
A = ps.P3 / "experiments/4_published_claims/imaging_audit" / os.environ.get("FIG3_AUDIT_SUBDIR", "results/audit_sv")  # 12-12 NOTE S-V2d
SD = ps.Source("ED10")


def summ(name):
    s = (A / f"{name}_summary.txt").read_text()
    e1 = re.search(r"E1 discovered (\d+)/(\d+)", s)
    e2 = re.search(r"E2 discordant (\d+)/(\d+) = ([\d.]+)", s)
    ex = re.search(r"rho 0\.8\): ([\d.]+) \[([\d.]+), ([\d.]+)\]; excess ([+\-\d.]+); P\(sim >= obs\) ([\d.]+)", s)
    return int(e1[1]), int(e1[2]), int(e2[1]), int(e2[2]), [float(x) for x in ex.groups()]


def n2(name):
    t = (A / f"{name}_N2.txt").read_text()
    return [int(x) for x in re.search(r"per permutation \[([\d, ]+)\]", t)[1].split(",")]


def panel_a(ax):
    S = pd.read_csv(A / "R1_sim_leverage.csv")
    S["scen"] = np.where(S.outcome.str.startswith("normal"), "Normal\noutcome", "Skewed\noutcome") + np.where(S.extreme_point, ",\nextreme x", "")
    scen = list(dict.fromkeys(S.scen))
    w, xt, rows = 0.36, [], []
    for j, n in enumerate((92, 300)):
        for i, sc in enumerate(scen):
            x0 = j * (len(scen) + 0.8) + i
            xt.append(x0)
            for k, pv in enumerate(("parametric", "permutation")):
                r = S[(S.n == n) & (S.scen == sc) & (S.p_value == pv)].iloc[0]
                x = x0 + (k - 0.5) * w
                ax.bar(x, r["rate_0.001"], width=w * 0.9, color=ps.G1 if pv == "parametric" else ps.WHITE, edgecolor=ps.G1, lw=0.6)
                if pv == "parametric" and r["rate_0.001"] > 0.002:
                    ax.text(x, r["rate_0.001"] + 0.0003, f"{r['rate_0.001'] / 0.001:.0f}×", ha="center", va="bottom", fontsize=5.6)
                rows.append(dict(n=n, scenario=sc.replace("\n", " "), p_value=pv, false_positive_rate_at_0001=r["rate_0.001"]))
        ax.text(j * (len(scen) + 0.8) + (len(scen) - 1) / 2, 0.0128, f"n = {n} per block", ha="center", va="center", fontsize=6.0)
    ax.axhline(0.001, color=ps.G2, lw=0.5, ls=(0, (3, 2)), zorder=0)
    xs = xt[3]
    ax.annotate("parametric p", (xs - 0.5 * w - 0.18, 0.0075), xytext=(-4, 0), textcoords="offset points", fontsize=5.6, ha="right", va="center")
    ax.annotate("permutation p", (xs + 0.5 * w, 0.0009), xytext=(9, 14), textcoords="offset points", fontsize=5.6, ha="left", va="center",
                arrowprops=dict(arrowstyle="-", lw=0.4, color=ps.INK, shrinkA=1, shrinkB=1))
    ax.set_xticks(xt)
    ax.set_xticklabels(scen * 2, fontsize=5.4, linespacing=1.0)
    ax.tick_params(axis="x", length=0, pad=2.5)
    ax.set_xlim(-0.7, xt[-1] + 0.7)
    ax.set_ylim(0, 0.0136)
    ax.set_yticks([0, 0.001, 0.005, 0.010])
    ax.set_yticklabels(["0", "0.001", "0.005", "0.010"])
    ax.set_ylabel("False-positive rate at α = 0.001")
    SD.add("a", pd.DataFrame(rows))


def panel_b(ax):
    T = pd.read_csv(A / "CONF_pperm_confirmed_tests.csv", usecols=["eligible", "source", "p", "p_param", "y_mode"])
    T = T[T.eligible & ~T.source & T.p.notna()]
    lg = T.y_mode.isin(["binary", "level_vs"])
    x, y = -np.log10(T.p_param.clip(1e-12)), -np.log10(T.p)
    ax.plot([0, 12], [0, 12], color=ps.G3, lw=0.5, zorder=0)
    ax.axhline(6, color=ps.G2, lw=0.5, ls=(0, (3, 2)), zorder=0)
    ax.plot(x[~lg], y[~lg], "o", ms=1.5, mfc=ps.G3, mec="none", alpha=0.8, zorder=2, rasterized=True)
    ax.plot(x[lg], y[lg], "o", ms=1.7, mfc=ps.WHITE, mec=ps.INK, mew=0.35, alpha=0.9, zorder=3, rasterized=True)
    ax.text(11.9, 6.12, "resolution of one million permutations", fontsize=5.4, va="bottom", ha="right")
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 6.8)
    ax.set_xticks([0, 4, 8, 12])
    ax.set_xticklabels(["0", "4", "8", "≥ 12"])
    ax.set_yticks([0, 2, 4, 6])
    ax.set_xlabel("Parametric p-value, −log10 (prespecified)")
    ax.set_ylabel("Permutation p-value, −log10")
    SD.add("b", pd.DataFrame(dict(minus_log10_p_parametric=x.round(4), minus_log10_p_permutation=y.round(4),
                                  outcome=np.where(lg, "binary (logit Wald z)", "continuous (OLS t)"))))
    return int((~lg).sum()), int(lg.sum())


ARMS = [("Prespecified\n(parametric p)", "CONF_confirmed", dict(filled=True)), ("Monte Carlo\nfloor only", "CONF_floor_confirmed", dict(filled=True, alpha=0.45)),
        ("Permutation p", "CONF_pperm_confirmed", dict(filled=False))]


def panel_c(ax):
    rows = []
    for i, (lab, nm, kw) in enumerate(ARMS):
        d = n2(nm)
        k = sum(v > 0 for v in d)
        lo, hi = ps.cp(k, len(d))
        ps.pt(ax, i, k / len(d), lo, hi, c=ps.TYPED, **kw)
        ax.text(i + 0.16, k / len(d) + 0.012, f"{k}/{len(d)}", va="bottom", ha="left", fontsize=5.6)
        rows.append(dict(p_value_rule=lab.replace("\n", " "), permutations_with_false_discovery=k, permutations=len(d), total_false_discoveries=sum(d),
                         lo=lo, hi=hi))
    ps.nominal(ax, 0.10)
    ax.text(1.5, 0.105, "q = 0.10", fontsize=5.4, ha="center", va="bottom")
    ps.cats(ax, [a[0] for a in ARMS], pad=0.55, fontsize=5.6, linespacing=1.0)
    ax.set_ylim(-0.01, 0.42)
    ax.set_yticks([0, 0.2, 0.4])
    ax.set_ylabel("Permutations with\na false discovery")
    SD.add("c", pd.DataFrame(rows))


def panel_d(ax, P, R):
    rows = []
    for i, (lab, s, kw) in enumerate((("Prespecified", P, dict(filled=True)), ("Permutation p", R, dict(filled=False)))):
        lo, hi = ps.cp(s[0], s[1])
        ps.pt(ax, i, s[0] / s[1], lo, hi, c=ps.TYPED, **kw)
        ax.text(i, hi + 0.03, f"{s[0]}/{s[1]}", ha="center", va="bottom", fontsize=5.6)
        rows.append(dict(p_value_rule=lab, discovered=s[0], n=s[1], share=s[0] / s[1], lo=lo, hi=hi))
    ps.cats(ax, ["Prespecified", "Permutation p"], pad=0.6)
    ps.unit(ax)
    ax.set_ylabel("Claims discovered")
    SD.add("d", pd.DataFrame(rows))


def panel_e(ax, P, R):
    rows = []
    for i, (lab, s, kw) in enumerate((("Prespecified", P, dict(filled=True)), ("Permutation p", R, dict(filled=False)))):
        kd, nd, (mu, l2, h2, ex, p) = s[2], s[3], s[4]
        lo, hi = ps.cp(kd, nd)
        ps.pt(ax, i - 0.16, kd / nd, lo, hi, c=ps.TYPED, **kw)
        ps.pt(ax, i + 0.16, mu, l2, h2, c=ps.G1, filled=False, m="s")
        ax.text(i, max(hi, h2) + 0.02, f"excess {ex:+.3f}\n" + ("P < 0.002" if p == 0 else f"P = {p:.3f}"), ha="center", va="bottom", fontsize=5.6,
                linespacing=1.1)
        rows.append(dict(p_value_rule=lab, discordant=kd, n=nd, observed=kd / nd, obs_lo=lo, obs_hi=hi, expected_rho08=mu, exp_lo=l2, exp_hi=h2,
                         excess=ex, P="< 0.002" if p == 0 else p))
    ps.cats(ax, ["Prespecified", "Permutation p"], pad=0.6)
    ax.set_ylim(0, 0.42)
    ax.set_yticks([0, 0.2, 0.4])
    ax.set_ylabel("Claims with discordant readings")
    SD.add("e", pd.DataFrame(rows))


def main():
    P, R = summ("CONF_confirmed"), summ("CONF_pperm_confirmed")
    F = ps.Fig(112.0)
    F.label("a", 0, 0.5, "Mechanism in synthetic nulls: one extreme exposure value and a skewed outcome")
    panel_a(F.ax(15.0, 10.0, 80.0, 30.0))
    F.label("b", 104.0, 0.5, "Every confirmed-arm test")
    nc, nb = panel_b(F.ax(115.0, 10.0, 62.0, 30.0))
    F.key(115.0, 6.6, [("dot", ps.G3, f"continuous outcome ({nc:,})"), ("o_", ps.INK, f"binary outcome ({nb:,})")], size=5.6)
    y0, h = 68.0, 30.0
    F.label("c", 0, y0 - 6.0, "Permutation-null audit")
    panel_c(F.ax(15.0, y0, 42.0, h))
    F.label("d", 68.0, y0 - 6.0, "Out-of-cohort replication")
    panel_d(F.ax(79.0, y0, 30.0, h), P, R)
    F.label("e", 120.0, y0 - 6.0, "Verdict depends on the reading")
    panel_e(F.ax(131.0, y0, 40.0, h), P, R)
    F.key(131.0, y0 + h + 9.5, [("dot", ps.TYPED, "observed"), ("s_", ps.G1, "expected from power alone (ρ = 0.8)")], size=5.6)
    SD.save()
    ps.save(F, "ED10")
    print("tests", nc + nb, "E1", P[:2], R[:2], "E2", P[2:4], R[2:4], P[4], R[4])


if __name__ == "__main__":
    main()
