#!/usr/bin/env python3
"""Supplementary Fig. 2 | Transfer to synthetic imaging data and evidence of code execution.

Panel code unchanged (edlib/v9_ed5.py = former make_ed5.py, edlib/v31_ed6.py); row labels added to the bridge panel, which
previously shared the rows of the panel to its left. Sources: experiments/1_sequential_agent/frontier_models/results (FX_P_multi.csv, FX_P_mechanism.csv) and
experiments/1_sequential_agent/health_survey/fx/results_prespecified/NH_FX_summary.txt. Aggregates only.
Output: SuppFig2.pdf / .svg / .tiff / .png and source_data/SuppFig2.xlsx."""
import pandas as pd

import edstyle as es

ps = es.ps
SD = ps.Source("SuppFig2")


def load(name, mapping, nested=None):
    mod = es.old(name, SD, mapping)
    for attr, m in (nested or {}).items():
        getattr(mod, attr).SD = es.Remap(SD, m)
    return mod


O5 = load("v9_ed5", {"c": "b", "f": "c"}, {"OLD": {"b": "a"}})


def main():
    P = pd.read_csv(O5.FX / "FX_P_multi.csv")
    F = ps.Fig(106.0)
    F.label("a", 0, 0.5, "Bridge: Qwen3.8-27B on real data versus synthetic replicas (Alzheimer's imaging)")
    F.key(4.0, 7.4, [("dot", ps.NAVY, "real cohort data"), ("dot", "#4DBBD5", "synthetic replica")], size=5.6, gap=2.2)   # v12
    ax = F.ax(35.0, 12.0, 125.0, 40.0)                              # 2026-12-02 layout: spans the page
    O5.OLD.panel_b(ax, P)
    ax.set_yticks(range(len(O5.OLD.EPS)))
    ax.set_yticklabels([e[1].rstrip("*") for e in O5.OLD.EPS])
    ps.kind_rows(ax, [e[1] for e in O5.OLD.EPS])                    # v11 (R4): kind bands
    import matplotlib.colors as mc                                   # v12: real data navy, synthetic replicas sky
    for l_ in ax.lines:
        if l_.get_marker() not in (None, "None", "", " "):
            if mc.to_hex(l_.get_markerfacecolor()).lower() == "#ffffff":
                l_.set_markeredgecolor(ps.NAVY)
            else:
                l_.set_markerfacecolor("#4DBBD5")
        elif len(l_.get_ydata()) == 2 and mc.to_hex(l_.get_color()).lower() == mc.to_hex(ps.POPPER).lower():
            y_ = float(l_.get_ydata()[0])
            l_.set_color(ps.NAVY if y_ - round(y_) < 0 else "#4DBBD5")
    ax.tick_params(axis="y", length=0, pad=2.5)
    ax.set_xlabel("Claims supported")
    F.label("b", 0, 64.0, "No code execution recorded: Alzheimer's synthetic replicas")   # 12-17 NMI round: what the runner recorded
    n0 = len(F.fig.axes)
    O5.panel_c(F, 17.0, 72.0)
    F.label("c", 92.0, 64.0, "No code execution recorded: health survey")
    O5.panel_f(F, 110.0, 72.0)
    # 2026-12-02 (author: the small panels of b and c should match): the same column width (12 mm) and height (20 mm)
    # in b and c, equal pitch within each panel; set here so that the shared edlib/v9_ed5.py (also used by ED3) is untouched.
    new = F.fig.axes[n0:]
    assert len(new) == 7, len(new)
    for j, a_ in enumerate(new):
        x_ = 19.0 + j * 22.0 if j < 3 else 103.0 + (j - 3) * 19.5
        a_.set_position([x_ / F.w, 1 - (72.0 + 20.0) / F.h, 12.0 / F.w, 20.0 / F.h])
    import matplotlib.colors as mc
    for ax_ in F.fig.axes[n0:]:                                      # v12: kind tab + bar fill per column, red outline = agent
        kd = ps.kind_of(ax_.get_xlabel())
        ps.kind_column(ax_, kd, band=False)
        if kd:
            for p_ in ax_.patches:
                if mc.to_hex(p_.get_facecolor()).lower() == mc.to_hex(ps.POPPER).lower():
                    p_.set_facecolor(ps.KIND[kd] if kd != "shuffled" else ps.KIND_SERIES["shuffled"])
                    p_.set_edgecolor(ps.POPPER)
                    p_.set_linewidth(0.6)
    # 12-17 (NMI round): a model without any supported run has no share to report; "0/0" read as a zero rate
    for ax_ in F.fig.axes[n0:]:
        for t_ in ax_.texts:
            if t_.get_text().strip() == "0/0":
                t_.set_text("no supports")
    SD.save()
    ps.save(F, "SuppFig2")


if __name__ == "__main__":
    main()
