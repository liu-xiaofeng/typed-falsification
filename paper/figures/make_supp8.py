#!/usr/bin/env python3
"""Supplementary Fig. 8 | Simulated outcomes and planted signals in the Alzheimer's imaging test bed.

Moved unchanged from Extended Data Fig. 1d-f on 2026-12-17 (NMI round: Extended Data Fig. 1 now shows the four fields only).
Same sources and code as make_ed1.py (frozen v3.1 code of edlib/v31_ed2.py): experiments/1_sequential_agent/imaging_test_beds/results/e2_datasets_summary.csv,
e3_gate_sim.csv; experiments/1_sequential_agent/frontier_models/synth/spill_means.json. Dataset-level aggregates only; no participant data are read.
Output: SuppFig8.pdf / .svg / .tiff / .png and source_data/SuppFig8.xlsx."""
import pandas as pd

import edstyle as es

ps = es.ps
SD = ps.Source("SuppFig8")
OLD = es.old("v31_ed2", SD, {"b": "a", "c": "b", "e": "c"})
G2 = es.P3 / "experiments/1_sequential_agent/imaging_test_beds/results"


def main():
    D = pd.read_csv(G2 / "e2_datasets_summary.csv")
    S = pd.read_csv(G2 / "e3_gate_sim.csv", usecols=["family", "truth", "f", "fwhm", "p_oracle", "p_naive"])
    F = ps.Fig(46.0)
    y0, h = 8.0, 26.0
    F.label("a", 0, y0 - 6.0, "Planted variance is realized")
    ax = F.ax(11.0, y0, 36.0, h)
    OLD.panel_b(ax, D)
    VD = ps.tones(ps.KIND_SERIES["planted"])
    for l_ in ax.lines:
        if l_.get_marker() == "o":
            l_.set_markerfacecolor(VD["body"])
        elif l_.get_color() == ps.G1:
            l_.set_color(VD["deep"])
    ax.set_ylabel("Realized R² (mean ± s.d.)")
    ax.set_xlabel("Target R² of the planted model")
    F.label("b", 53.5, y0 - 6.0, "Power falls as scanner blur widens")
    axe = F.ax(64.5, y0, 40.0, h)
    OLD.panel_c(axe, S)
    ramp_e = [ps.tint(ps.KIND_SERIES["planted"], 0.45), VD["body"], VD["deep"]]
    for q_, l_ in enumerate(axe.lines[:6]):
        l_.set_color(ramp_e[q_ // 2])
        if l_.get_marker() == "o":
            l_.set_markerfacecolor(ramp_e[q_ // 2])
    for t_, c_ in zip([t for t in axe.texts if t.get_text().endswith(" mm")], ramp_e):
        t_.set_color(ps.shade(c_, 0.25))
    F.label("c", 110.0, y0 - 6.0, "A 6 mm blur keeps about half of a planted signal")
    axf1, axf2 = F.ax(132.0, y0, 17.0, h), F.ax(153.0, y0, 8.0, h)
    OLD.panel_e(axf1, axf2)
    for a_, c_ in ((axf1, ps.KIND_SERIES["planted"]), (axf2, ps.tint(ps.KIND_SERIES["planted"], 0.45))):
        dx = 0.035 * (a_.get_xlim()[1] - a_.get_xlim()[0])
        for p_ in list(a_.patches):
            w_, yc = p_.get_width(), p_.get_y() + p_.get_height() / 2
            p_.set_visible(False)
            a_.plot([0, w_], [yc, yc], color=c_, lw=1.0, zorder=3, solid_capstyle="butt")
            a_.plot(w_, yc, "o", ms=3.4, mfc=c_, mec=ps.WHITE, mew=0.4, zorder=4, clip_on=False)
        for t_ in a_.texts:
            t_.set_x(t_.get_position()[0] + dx)
    SD.save()
    ps.save(F, "SuppFig8")


if __name__ == "__main__":
    main()
