#!/usr/bin/env python3
"""Supplementary Fig. 7 | Robustness of the imaging audit to permutation P values.

Frozen v3.1 code of edlib/v31_ed10.py (post-preregistration analysis R1), positions shifted to the top of the page and panels
relettered a-e. Sources: experiments/4_published_claims/imaging_audit/results/audit R1_sim_leverage.csv, CONF_pperm_confirmed_tests.csv,
CONF_{,floor_,pperm_}confirmed_N2.txt and *_summary.txt. Aggregates, test-level statistics or synthetic data only.
Output: SuppFig7.pdf / .svg / .tiff / .png and source_data/SuppFig7.xlsx."""
import edstyle as es

ps = es.ps
SD = ps.Source("SuppFig7")
O10 = es.old("v31_ed10", SD, {})


def main():
    F = ps.Fig(104.0)
    dy = 0.0
    P, R = O10.summ("CONF_confirmed"), O10.summ("CONF_pperm_confirmed")
    F.strip(0, dy - 0.0, "Robustness of the audit: every test P value recomputed by permutation within block")
    F.label("a", 0, dy + 5.0, "Mechanism in synthetic nulls: one extreme exposure value and a skewed outcome")
    axa = F.ax(15.0, dy + 14.5, 80.0, 27.0)
    O10.panel_a(axa)
    import matplotlib.colors as mc
    for p_ in axa.patches:                      # v9.1 (rule R1): parametric P = amber body (the trap), permutation P = pale cobalt
        if mc.to_hex(p_.get_facecolor()).lower() == mc.to_hex(ps.G1).lower():
            p_.set_facecolor(ps.POPPER)                 # v11 (R7): parametric P = red, permutation P = cobalt
            p_.set_edgecolor(ps.RED_DEEP)
        else:
            p_.set_facecolor(ps.TYPED)
            p_.set_edgecolor(ps.COB_DEEP)
    F.label("b", 104.0, dy + 5.0, "Every executed test")
    axb = F.ax(115.0, dy + 14.5, 62.0, 27.0)
    nc, nb = O10.panel_b(axb)
    axb.set_xlabel("Parametric p-value, −log10")
    for l_ in axb.lines:                         # v9.1: continuous = pale cobalt points, binary = deep cobalt open circles
        if l_.get_marker() == "o":
            if mc.to_hex(l_.get_markerfacecolor()).lower() == "#ffffff":
                l_.set_markeredgecolor(ps.COB_DEEP)
            else:
                l_.set_markerfacecolor(ps.COB_PALE)
    F.key(115.0, dy + 11.2, [("dot", ps.COB_PALE, f"continuous outcome ({nc:,})"), ("o_", ps.COB_DEEP, f"binary outcome ({nb:,})")],
          size=5.6)
    y0, h = dy + 63.0, 27.0
    wc, gc = 42.6, 17.1                          # 2026-12-02 layout: three equal panels spanning 15-177 mm
    xc = [15.0 + i * (wc + gc) for i in range(3)]
    F.label("c", 0, y0 - 6.0, "Permutation-null audit")
    axc = F.ax(xc[0], y0, wc, h)
    O10.panel_c(axc)
    ps.cats(axc, ["Parametric p", "Monte Carlo\nfloor only", "Permutation p"], pad=0.55, fontsize=5.6, linespacing=1.0)
    F.label("d", xc[1] - 11.0, y0 - 6.0, "Claims supported outside source cohorts")
    axd = F.ax(xc[1], y0, wc, h)
    O10.panel_d(axd, P, R)
    ps.cats(axd, ["Parametric p", "Permutation p"], pad=0.6)
    axd.set_ylabel("Claims supported")
    F.label("e", xc[2] - 11.0, y0 - 6.0, "Verdict depends on the reading")
    axe = F.ax(xc[2], y0, wc, h)
    O10.panel_e(axe, P, R)
    ps.cats(axe, ["Parametric p", "Permutation p"], pad=0.6)
    F.key(xc[2] - 8.0, y0 + h + 8.5, [("dot", ps.TYPED, "observed"), ("s_", ps.G1, "expected from power alone (ρ = 0.8)")], size=5.6)
    SD.save()
    ps.save(F, "SuppFig7")


if __name__ == "__main__":
    main()
