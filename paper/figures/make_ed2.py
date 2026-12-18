#!/usr/bin/env python3
"""Extended Data Fig. 2 | Typed falsification in detail: error anatomy, rewording, sign ownership, outcome re-coding and the bound on departures.
Sources (aggregates only): typed_falsification/results (fig2_typing_summary.csv, fig2_endpoints.csv) and experiments/4_published_claims/literature_typing/results
(ext_P_vs_original.csv, ext_P_endpoints.csv) via edlib/v31_ed5.py; the former Fig. 2c/2f panels via edlib/v31_fig2.py; the
re-coding endpoints and the bound scatter via make_fig3.py.
2026-12-17 (NMI round): the published-claims panel (former e) and the checks without data (former g, now Fig. 3d) left this
figure; e is now the two re-coding endpoints that left Fig. 3b; b is retitled (support rates, not unit-level agreement).
Output: ED2.pdf / .svg / .tiff / .png and source_data/ED2.xlsx."""
import pandas as pd

import edstyle as es

ps = es.ps
P3 = es.P3
SD = ps.Source("ED2")
# 2026-12-17 night: panels in the order of first citation (a, b sign ownership; c the imaging units of the former Fig. 3b with
# the re-coding endpoints; d the bound; e, f rewording)
OLD5 = es.old("v31_ed5", SD, {"b": "a", "c": "e"})
OLDF2 = es.old("v31_fig2", SD, {"c": "b", "f": "f"})


def amber_errors(axa, axd):
    """v9.1 (2026-12-02, rule R1): fields typed wrongly are wrong records -> the amber family (was cobalt). a: one amber ramp
    by count; d: wrong direction = deep amber, other field = light amber."""
    import matplotlib.colors as mc
    hx = lambda c: mc.to_hex(c).lower()  # noqa: E731
    val = {}
    for t in axa.texts:
        x, y = t.get_position()
        if t.get_text().isdigit():
            val[(int(x), int(y))] = (int(t.get_text()), t)
    vmax = max(v for v, _ in val.values())
    cm = ps.ramp(ps.POPPER)                    # v11 (R2): fields typed wrongly = the red family
    for p_ in axa.patches:
        k = (int(round(p_.get_x())), int(round(p_.get_y())))
        if k in val:
            c = cm((val[k][0] / vmax) ** 0.5)
            p_.set_facecolor(c)
            val[k][1].set_color(ps.WHITE if ps.lum(c) < 0.6 else ps.INK)
    for p_ in axd.patches:
        f = hx(p_.get_facecolor())
        if f == hx(ps.TYPED):
            p_.set_facecolor(ps.POPPER)
        elif f == hx(ps.tint(ps.TYPED, 0.65)):
            p_.set_facecolor(ps.SALMON)


RECODE = [("P1b S power", "E3b f >= 0.50", "Planted signals,\noutcome re-coded"),
          ("P3 E3 vs E3b same verdict", None, "Same verdict\nafter re-coding")]


def panel_units(ax):
    """Sequential agent and typed falsification on the 1,022 imaging units with two open models: the three endpoints that were
    main Fig. 3b until 2026-12-17 night and the two re-coding endpoints (black, reference test)."""
    import make_fig3 as F3
    E = pd.read_csv(P3 / "typed_falsification/results/fig2_endpoints.csv")
    return F3.panel_b_units(ax, E, eps=list(F3.B_EPS) + RECODE, sd=SD, sheet="c")


def panel_f(F, x0, y0, size):
    """2026-12-14: the bound of equation (4), one point per model and field (was Fig. 3d; 2026-12-17: the tiles are Fig. 3c).
    Drawn by make_fig3.panel_bound on the same cells as Fig. 3c."""
    import make_fig3 as F3
    C = F3.cells()
    F3.panel_bound(F.ax(x0, y0, size, size), C, sd=SD, sheet="d")
    for i, (k, l) in enumerate((("ad", "Alzheimer's imaging"), ("soc", "social science"), ("gen", "genetics"), ("nh", "health survey"))):
        F.key(x0 + size + 4.0, y0 + 4.0 + 3.6 * i, [("dot", ps.FIELD_C[k], l)], size=5.6, gap=2.0)
    F.text(x0 + size + 4.0, y0 + 21.0, "marker shape, model\n(as in Fig. 3c); open,\ncells outside the\nlimits of Fig. 3c",
           fontsize=5.6, linespacing=1.1, va="top")


def main():
    F = ps.Fig(158.0)
    # row 1: who sets the sign
    F.label("a", 0, 0.5, "Units with a field typed wrongly (of 1,022)")
    axa = F.ax(32.0, 15.5, 56.0, 24.0)
    OLD5.panel_b(axa)
    F.label("b", 95.0, 0.5, "System-owned sign cuts direction errors")
    axd = F.ax(112.0, 8.5, 64.0, 28.0)
    OLDF2.panel_c(axd)
    amber_errors(axa, axd)
    # row 2: the same imaging units under both approaches; the bound
    y2 = 52.0
    F.label("c", 0, y2, "Same imaging units: typed falsification stays close to the reference test")
    F.key(4.4, y2 + 6.4, [("dot", ps.POPPER, "Sequential agent"), ("dot", ps.TYPED, "Typed falsification"), ("tick", ps.ORACLE, "Reference test"),
                          ("o", ps.INK, "Qwen3.8-27B"), ("v", ps.INK, "Qwen3-30B")], gap=2.4, size=5.6)
    R = panel_units(F.ax(11.0, y2 + 12.5, 88.0, 33.5))
    F.label("d", 105.0, y2, "Verdicts differ only where records differ")
    panel_f(F, 118.0, y2 + 9.0, 34.0)
    # row 3: rewording
    y3 = 113.0
    F.label("e", 0, y3, "Support rates under rewording")
    F.key(4.4, y3 + 6.9, [("o_", ps.TYPED, "original wording"), ("dot", ps.TYPED, "paraphrases"), ("o", ps.INK, "Qwen3.8-27B"),
                          ("v", ps.INK, "Qwen3-30B")], size=5.6, gap=2.2)
    OLD5.panel_c(F.ax(33.0, y3 + 14.0, 48.0, 24.0))
    F.label("f", 95.0, y3, "Rewording, by operator")
    OLDF2.panel_e(F.ax(127.0, y3 + 8.0, 49.0, 30.0))
    SD.sheets = {k: SD.sheets[k] for k in sorted(SD.sheets)}
    assert list(SD.sheets) == ["a", "b", "c", "d", "e", "f"], list(SD.sheets)
    SD.save()
    ps.save(F, "ED2")
    print(R[["endpoint", "model", "n", "sequential", "typed", "correct_test"]].to_string(index=False))


if __name__ == "__main__":
    main()
