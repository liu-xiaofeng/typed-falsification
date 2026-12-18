#!/usr/bin/env python3
"""Fig 3 results figure (aggregates only; English text) from results/audit/CONF_*.
(a) E1 by set (CP 95% CI); (b) claim effect vs evidence (binding reading = the reading with the smallest e-value);
(c) E2 observed vs expected discordance; (d) E4 discovery share by outcome and exposure family;
(e) S1 confirmed vs raw verdicts; (f) N1 control panel. -> figures/fig3_results.png"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
F3 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(next(p for p in F3.parents if (p / "shared/paths.py").exists()) / "shared"))
sys.path.insert(0, str(F3 / "scripts/audit"))
import vizstyle as vz  # noqa: E402
from analyze_audit import cp, features  # noqa: E402

vz.apply()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

A = F3 / "results/audit"


def main():
    C = pd.read_csv(A / "CONF_confirmed_claims.csv").merge(features(), on="claim_id")
    R = pd.read_csv(A / "CONF_confirmed_readings.csv")
    W = pd.read_csv(A / "CONF_raw_claims.csv")
    K = pd.read_csv(A / "CONF_controls_claims.csv")
    sys.path.insert(0, str(F3 / "scripts/stats"))
    import evalues as ev
    fl = K.claim_id.str.endswith("[FLIPPED]")
    K.loc[~fl, "disc"] = ev.ebh(K.loc[~fl, "e"].to_numpy(), 0.10)     # e-BH within each panel of 6 (as the stop rule)
    K.loc[fl, "disc"] = ev.ebh(K.loc[fl, "e"].to_numpy(), 0.10)
    KR = pd.read_csv(A / "CONF_controls_readings.csv")
    summ = (A / "CONF_confirmed_summary.txt").read_text()

    fig = plt.figure(figsize=(16, 9.6))
    gs = fig.add_gridspec(2, 3, wspace=0.34, hspace=0.45, left=0.06, right=0.985, top=0.9, bottom=0.08)

    # (a) E1 by set
    ax = fig.add_subplot(gs[0, 0])
    sets = [("All", C), ("L-random", C[C.set == "L_random"]), ("L-enriched", C[C.set == "L_enriched"]),
            ("Fresh F", C[C.set == "F"])]
    for i, (lab, d) in enumerate(sets):
        k, n = int(d.disc.sum()), len(d)
        lo, hi = cp(k, n)
        ax.bar(i, k / n, color=vz.CAT[0] if i == 0 else vz.BLUE_SEQ[2], width=0.62)
        ax.plot([i, i], [lo, hi], color=vz.INK, lw=1.2)
        ax.text(i, hi + 0.02, f"{k}/{n}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(range(len(sets)), [s[0] for s in sets])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Share discovered (e-BH, q = 0.10)")
    ax.set_title("a  Out-of-cohort replication", loc="left")

    # (b) effect vs evidence, binding reading
    ax = fig.add_subplot(gs[0, 1])
    b = R.loc[R.groupby("claim_id").e.idxmin()].set_index("claim_id")
    C2 = C.set_index("claim_id").join(b[["d_re", "se_re"]])
    le = np.log10(np.clip(C2.e.astype(float), 1e-300, 1e300))
    cat = np.where(C2.rev, "reversed", np.where(C2.disc, "discovered", "not discovered"))
    cols = {"discovered": vz.CAT[0], "not discovered": vz.GRID, "reversed": vz.CAT[7]}
    lo_y, hi_y = -15, 60
    yp = le.clip(lo_y + 0.5, hi_y - 0.5)
    for k_ in ("not discovered", "discovered", "reversed"):
        m = cat == k_
        ax.scatter(C2.d_re[m], yp[m], s=16 if k_ != "reversed" else 40, color=cols[k_],
                   edgecolor=vz.SURFACE if k_ != "not discovered" else vz.MUTED, lw=0.4,
                   marker="o", label=f"{k_} ({int(m.sum())})", zorder=3 if k_ != "not discovered" else 2)
    clipped = (le > hi_y - 0.5) | (le < lo_y + 0.5)
    for d_, y_, r_ in zip(C2.d_re[clipped], yp[clipped], cat[clipped.values]):
        ax.annotate("", (d_, y_), xytext=(d_, y_ - 3 if y_ > 0 else y_ + 3),
                    arrowprops=dict(arrowstyle="-|>", color=cols[r_] if r_ != "not discovered" else vz.MUTED, lw=0.8))
    for cid in C2.index[C2.rev]:
        ax.annotate(f"reversed: log10 e for the\nopposite direction {np.log10(C2.e_flip[cid]):.0f}",
                    (C2.d_re[cid], yp[cid]), xytext=(8, 14), textcoords="offset points", fontsize=7.5, color=vz.CAT[7])
    ax.axvline(0, color=vz.MUTED, lw=0.8, ls="--")
    ax.axhline(0, color=vz.MUTED, lw=0.8)
    ax.set_xlabel("Pooled standardised effect in the claimed direction (binding reading)")
    ax.set_ylabel("log10 claim e-value")
    ax.set_ylim(lo_y, hi_y)
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    ax.set_title("b  Effect and evidence for each claim", loc="left")

    # (c) E2 observed vs expected
    ax = fig.add_subplot(gs[0, 2])
    m = re.search(r"E2 discordant (\d+)/(\d+) = ([\d.]+)", summ)
    exp = re.findall(r"rho ([\d.]+)\): ([\d.]+) \[([\d.]+), ([\d.]+)\]; excess ([+\-\d.]+); P\(sim >= obs\) ([\d.]+)", summ)
    if m:
        kd, nd, obs = int(m.group(1)), int(m.group(2)), float(m.group(3))
        lo, hi = cp(kd, nd)
        ax.bar(0, obs, color=vz.CAT[1], width=0.6)
        ax.plot([0, 0], [lo, hi], color=vz.INK, lw=1.2)
        ax.text(0.33, obs, f"{kd}/{nd}", ha="left", va="center", fontsize=8.5)
        for j, (rho, mu, l2, h2, ex, p) in enumerate(exp, 1):
            ax.bar(j, float(mu), color=vz.GRID, width=0.6)
            ax.plot([j, j], [float(l2), float(h2)], color=vz.INK, lw=1.2)
            ax.text(j, float(h2) + 0.01, "P < 0.002" if float(p) == 0 else f"P = {float(p):.3f}", ha="center",
                    va="bottom", fontsize=8)
        ax.set_xticks(range(1 + len(exp)), ["Observed"] + [f"Expected\n(rho {e[0]})" for e in exp])
    ax.set_ylabel("Claims with discordant readings")
    ax.set_title("c  Does the verdict depend on the reading?", loc="left")

    # (d) E4
    ax = fig.add_subplot(gs[1, 0])
    rows = []
    for col, title in (("outcome_family", "Outcome"), ("exposure_family", "Exposure")):
        for lv, d in C.groupby(col):
            k, n = int(d.disc.sum()), len(d)
            if n >= 5:
                rows.append((f"{title}: {lv}", k, n))
    rows = rows[::-1]
    for i, (lab, k, n) in enumerate(rows):
        lo, hi = cp(k, n)
        ax.plot([lo, hi], [i, i], color=vz.INK, lw=1.2)
        ax.plot(k / n, i, "o", color=vz.CAT[0], ms=6)
        ax.text(1.02, i, f"{k}/{n}", va="center", fontsize=8, transform=ax.get_yaxis_transform())
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share discovered (95% CI)")
    ax.set_title("d  Where discoveries concentrate", loc="left")

    # (e) S1 confirmed vs raw
    ax = fig.add_subplot(gs[1, 1])
    J = C[["claim_id", "disc"]].merge(W[["claim_id", "disc"]], on="claim_id", how="outer", suffixes=("_conf", "_raw"))
    both = J.disc_conf.notna() & J.disc_raw.notna()
    cats = [("both discovered", both & J.disc_conf.eq(True) & J.disc_raw.eq(True)),
            ("confirmed only", both & J.disc_conf.eq(True) & J.disc_raw.eq(False)),
            ("raw draft only", both & J.disc_conf.eq(False) & J.disc_raw.eq(True)),
            ("neither", both & J.disc_conf.eq(False) & J.disc_raw.eq(False)),
            ("raw draft not testable", J.disc_conf.notna() & J.disc_raw.isna())]
    for i, (lab, msk) in enumerate(cats):
        ax.barh(len(cats) - 1 - i, int(msk.sum()), color=[vz.CAT[0], vz.CAT[1], vz.CAT[3], vz.GRID, vz.MUTED][i], height=0.6)
        ax.text(int(msk.sum()) + 2, len(cats) - 1 - i, str(int(msk.sum())), va="center", fontsize=8.5)
    ax.set_yticks(range(len(cats)), [c[0] for c in cats][::-1])
    ax.set_xlabel(f"Claims (verdict differs in {int((cats[1][1] | cats[2][1]).sum())} of {int(both.sum())} tested in both)")
    ax.set_title("e  Agent drafts without sign-off (S1)", loc="left")

    # (f) controls
    ax = fig.add_subplot(gs[1, 2])
    KR = KR.set_index("claim_id")
    names = [n for n in K.claim_id if not n.endswith("[FLIPPED]")]
    for i, nm in enumerate(names[::-1]):
        d, s = KR.loc[nm, "d_re"], KR.loc[nm, "se_re"]
        ax.plot([d - 1.96 * s, d + 1.96 * s], [i, i], color=vz.INK, lw=1.2)
        disc = bool(K.set_index("claim_id").loc[nm, "disc"])
        ax.plot(d, i, "o", ms=6, color=vz.CAT[2] if disc else vz.SURFACE, mec=vz.CAT[2])
    ax.axvline(0, color=vz.MUTED, lw=0.8, ls="--")
    short = {"K1": "amyloid: Dem > CN", "K2": "tau -> CDR-SB", "K3": "age -> hippocampus", "K4": "FDG: Dem < CN",
             "K5": "APOE e4 -> amyloid", "K6": "A+ -> tau"}
    ax.set_yticks(range(len(names)), [short[n.split(" ", 1)[0]] for n in names[::-1]], fontsize=8)
    flipped = K[K.claim_id.str.endswith("[FLIPPED]")]
    ax.set_xlabel("Pooled standardised effect (95% CI)")
    ax.set_title(f"f  Controls: {int(K[~K.claim_id.str.endswith('[FLIPPED]')].disc.sum())}/6 found, "
                 f"flipped {int(flipped.disc.sum())}/6", loc="left")

    fig.suptitle("Fig 3  Published AD PET claims tested in cohorts their authors never used", x=0.06, ha="left",
                 fontsize=13, fontweight="bold")
    out = F3 / "figures/fig3_results.png"
    fig.savefig(out, dpi=200)
    print("wrote", out)


if __name__ == "__main__":
    main()
