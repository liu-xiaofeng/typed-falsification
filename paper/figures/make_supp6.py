#!/usr/bin/env python3
"""Supplementary Fig. 6 | Controls and sensitivity analyses for the imaging audit.

Frozen v3.1 code of edlib/v31_ed9.py, positions unchanged. Sources: experiments/4_published_claims/imaging_audit/results/audit CONF_controls_*,
CONF_confirmed_N2.txt, CONF_confirmed_claims.csv, CONF_confirmed_contested_sensitivity.txt; supplementary ST6_readings.csv.
2026-12-17 (NMI round): new last panel f = effect and evidence for each claim, moved unchanged from Fig. 5c (inputs
CONF_confirmed_claims.csv and CONF_confirmed_readings.csv of the corrected audit, as in make_fig5.py); panels a-e unchanged.
All inputs are aggregates, test-level statistics or synthetic data.
Output: SuppFig6.pdf / .svg / .tiff / .png and source_data/SuppFig6.xlsx."""
import os

import numpy as np
import pandas as pd

import edstyle as es

ps = es.ps
SD = ps.Source("SuppFig6")
O9 = es.old("v31_ed9", SD, {})
A = ps.P3 / "experiments/4_published_claims/imaging_audit" / os.environ.get("FIG3_AUDIT_SUBDIR", "results/audit_sv")   # the audit of Fig. 5 (make_fig5.py)


def panel_f(ax):
    """Effect and evidence for each claim (Fig. 5c until 2026-12-17, code and encodings unchanged): pooled standardized effect
    of the claim's deciding reading (the reading with the smallest e-value; random-effects d over blocks) in the claimed
    direction, against the claim e-value. Supported cobalt, not supported open grey, the one reversal a red diamond; e-values
    above 10^58.5 drawn as triangles at the top."""
    C = pd.read_csv(A / "CONF_confirmed_claims.csv")
    R = pd.read_csv(A / "CONF_confirmed_readings.csv")
    b = R.loc[R.groupby("claim_id").e.idxmin()].set_index("claim_id")
    C2 = C.set_index("claim_id").join(b[["d_re", "se_re"]])
    le = np.log10(np.clip(C2.e.astype(float), 1e-300, 1e300))
    lo_y, hi_y = -16, 60
    yp = le.clip(lo_y + 2.0, hi_y - 1.5)
    nd, di, rv = ~C2.disc & ~C2.rev, C2.disc & ~C2.rev, C2.rev
    ax.axvline(0, color=ps.G3, lw=0.5, zorder=0)
    ax.axhline(0, color=ps.G3, lw=0.5, zorder=0)
    ax.plot(C2.d_re[nd], yp[nd], "o", ms=2.6, mfc=ps.WHITE, mec=ps.G2, mew=0.5, zorder=2)
    ax.plot(C2.d_re[di], yp[di], "o", ms=2.8, mfc=ps.TYPED, mec=ps.WHITE, mew=0.25, zorder=3)
    ax.plot(C2.d_re[rv], yp[rv], "D", ms=3.6, mfc=ps.POPPER, mec=ps.WHITE, mew=0.3, zorder=4)     # v11 (R2): reversal = red
    top = le > hi_y - 1.5
    ax.plot(C2.d_re[top & di], [hi_y - 1.5] * int((top & di).sum()), "^", ms=3.0, mfc=ps.TYPED, mec=ps.WHITE, mew=0.25, zorder=4)
    for cid in C2.index[rv]:
        ax.annotate("reversal", (C2.d_re[cid], yp[cid]), xytext=(5, 0), textcoords="offset points", fontsize=5.6, ha="left", va="center")
    ax.set_xlim(-0.42, 0.78)
    ax.set_xticks([-0.25, 0, 0.25, 0.5, 0.75])
    ax.set_xticklabels(["−0.25", "0", "0.25", "0.5", "0.75"])
    ax.set_ylim(lo_y, hi_y)
    ax.set_yticks([0, 20, 40, 60])
    ax.set_yticklabels(["0", "20", "40", "≥ 60"])
    ax.set_xlabel("Pooled standardized effect in the claimed direction")
    ax.set_ylabel("Evidence, log10 e-value")
    ax.plot(0.022, 0.94, "o", ms=2.8, mfc=ps.TYPED, mec="none", transform=ax.transAxes)
    box = dict(fc=ps.WHITE, ec="none", pad=0.25)     # 12-17: the key no longer runs over the zero line
    ax.text(0.045, 0.94, f"supported ({int(di.sum())})", transform=ax.transAxes, fontsize=5.6, va="center", bbox=box)
    ax.plot(0.022, 0.84, "o", ms=2.6, mfc=ps.WHITE, mec=ps.G2, mew=0.5, transform=ax.transAxes)
    ax.text(0.045, 0.84, f"not ({int(nd.sum())})", transform=ax.transAxes, fontsize=5.6, va="center", bbox=box)
    out = C2[["d_re", "se_re"]].copy()
    out["log10_e"] = le
    out["verdict"] = np.where(rv, "reversed", np.where(di, "supported", "not supported"))
    SD.add("f", out.reset_index(drop=True))
    return int(di.sum()), int(nd.sum()), int(rv.sum()), int((C2.d_re > 0).sum())


def recolour_e(ax):
    """v9.1 (rules R1-R3): concordant cells in cobalt (body for the larger count, pale for the smaller), discordant cells in
    amber (body / sand); no grey cells."""
    cells = {}
    for t in ax.texts:
        x, y = t.get_position()
        cells[(int(x), int(y))] = (int(t.get_text()), t)
    for p in ax.patches:
        j, i = int(round(p.get_x())), int(round(p.get_y()))
        agree = i == j
        group = sorted(v[0] for (jj, ii), v in cells.items() if (ii == jj) == agree)
        big = cells[(j, i)][0] == group[-1]
        col = (ps.COB_BODY if big else ps.COB_PALE) if agree else (ps.POPPER if big else ps.SALMON)     # v11 (R2)
        p.set_facecolor(col)
        cells[(j, i)][1].set_color(ps.WHITE if col in (ps.COB_BODY, ps.POPPER) else ps.INK)


def main():
    # 2026-12-17 (NMI round): the descriptive breakdown by category (old c) and the two contested claims (old d, now one sentence
    # in the Methods: 152 of 239) are left out; old e -> c and old f -> d in a 2 x 2 layout
    F = ps.Fig(112.0)
    F.label("a", 0, 0.5, "Six positive controls")
    kd, kf = O9.panel_a(F.ax(52.0, 9.0, 30.0, 26.0))
    F.text(52.0, 45.5, f"{kd}/6 supported; {kf}/6 supported when the stated direction is flipped", fontsize=5.8)
    F.label("b", 114.0, 0.5, "Null audit: outcomes shuffled within block")
    axb = F.ax(128.0, 9.0, 50.0, 14.0)
    k, n = O9.panel_b(axb)
    for p_ in axb.patches:                                   # v9.1 (rule R1): false discoveries = the amber family, deep tone
        p_.set_facecolor(ps.POPPER)                         # v11 (R2): false discoveries = red
    for l_ in axb.lines:
        l_.set_markeredgecolor(ps.SALMON)
    F.text(128.0, 30.5, f"{k} of {n} permutations gave one false discovery each;\nno reversal in any permutation", fontsize=5.8, linespacing=1.1)
    y2 = 56.0
    F.label("c", 0, y2, "Hippocampal atrophy: two readings, one claim")
    axe = F.ax(24.0, y2 + 15.0, 40.0, 27.0)
    npair, ncl = O9.panel_e(axe)
    recolour_e(axe)
    F.text(16.0, y2 + 47.0, f"{npair} matched pairs of readings from {ncl} claims", fontsize=5.8)
    F.label("d", 96.0, y2, "Effect and evidence for each claim")
    ksup, knot, krev, kpos = panel_f(F.ax(110.0, y2 + 7.0, 66.0, 34.0))
    print(f"d: supported {ksup}, not supported {knot}, reversed {krev}; pooled effect in the claimed direction for {kpos}")
    SD.sheets = {"a": SD.sheets["a"], "b": SD.sheets["b"], "c": SD.sheets["e"], "d": SD.sheets["f"]}
    SD.save()
    ps.save(F, "SuppFig6")


if __name__ == "__main__":
    main()
