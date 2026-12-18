#!/usr/bin/env python3
"""Extended Data Fig 5 | Typed claims in detail.  Aggregates only:
  typed_falsification/results: fig2_endpoints.csv (secondary endpoints, scale p < 0.10), fig2_typing_summary.csv (errors by field)
  experiments/4_published_claims/literature_typing/results: ext_P_vs_original.csv + ext_P_endpoints.csv (decisions after rewording, arm A1),
                         ext_L_endpoints.csv (literature set L, arms A1 / A2 / A1s)
-> ED5.pdf / .svg / .tiff / .png, source_data/ED5.xlsx"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import paperstyle as ps  # noqa: E402

ps.apply()
from matplotlib.patches import Rectangle  # noqa: E402

FT, FE = ps.P3 / "typed_falsification/results", ps.P3 / "experiments/4_published_claims/literature_typing/results"
SD = ps.Source("ED5")
MODELS = ("q38", "w30")
ROWS = [("Structured nulls", None, None),
        ("Type-I, conditional independence", "E2 Type-I by family", "F1"),
        ("Type-I, regional specificity", "E2 Type-I by family", "F2"),
        ("Type-I, effect modification", "E2 Type-I by family", "F3"),
        ("Type-I, reversed specificity", "E2 Type-I reverse specificity", "F2 non-primary"),
        ("Type-I, explicit wording", "E2 Type-I by wording", "explicit"),
        ("Type-I, implicit wording", "E2 Type-I by wording", "implicit"),
        ("Power, conditional independence", "E2 power by family", "F1"),
        ("Power, regional specificity", "E2 power by family", "F2"),
        ("Power, effect modification", "E2 power by family", "F3"),
        ("Permutation nulls", None, None),
        ("Type-I", "E1 Type-I (permutation nulls)", "all"),
        ("PET spike-in", None, None),
        ("Power, f = 0.10", "S power by f", "E3 f = 0.10"),
        ("Power, f = 0.25", "S power by f", "E3 f = 0.25"),
        ("Power, f = 0.50", "S power by f", "E3 f = 0.50"),
        ("Power, f = 0.75", "S power by f", "E3 f = 0.75"),
        ("True localisation", "T power (true: k stronger)", "E3"),
        ("True localisation, re-coded", "T power (true: k stronger)", "E3b"),
        ("False localisation", "T Type-I (false: j stronger)", "E3"),
        ("False localisation, re-coded", "T Type-I (false: j stronger)", "E3b"),
        ("Remote region (false)", "R Type-I (remote region)", "E3")]


def panel_a(ax, E):
    E = E[(E.arm == "A1") & (E.scale == "p<0.10")]
    heads = {i for i, r in enumerate(ROWS) if r[1] is None}
    rows = []
    for i, (lab, ep, st) in enumerate(ROWS):
        if ep is None:
            continue
        for m, dy in (("q38", -0.2), ("w30", 0.2)):
            q = E[(E.model == m) & (E.endpoint == ep) & (E.stratum == st)]
            if not len(q):
                continue
            r = q.iloc[0]
            mk = ps.MODEL[m][1]
            klo, khi = ps.cp(round(r.popper * r.n), int(r.n))
            if m == "q38":
                ps.oracle(ax, r.oracle, i, half=0.42, horiz=True)
            ps.pt(ax, r.popper, i + dy - 0.09, klo, khi, c=ps.POPPER, m=mk, horiz=True, ms=2.9, lw=0.7)
            ps.pt(ax, r.rate, i + dy + 0.09, r.ci_lo, r.ci_hi, c=ps.TYPED, m=mk, horiz=True, ms=2.9, lw=0.7)
            rows.append(dict(endpoint=lab, model=ps.MODEL[m][0], n=int(r.n), typed=r.rate, typed_lo=r.ci_lo, typed_hi=r.ci_hi,
                             sequential=r.popper, sequential_lo=klo, sequential_hi=khi, oracle=r.oracle))
    n = len(ROWS)
    ax.set_ylim(n - 0.4, -0.6)
    ax.set_yticks(range(n))
    ax.set_yticklabels([r[0] for r in ROWS])
    ax.tick_params(axis="y", length=0, pad=2.5)
    for i, t in enumerate(ax.get_yticklabels()):
        if i in heads:
            t.set_fontweight("bold")
    ps.unit(ax, "x")
    ax.set_xlabel("Claims validated (p < 0.10)")
    SD.add("a", pd.DataFrame(rows))


def panel_b(ax):
    T = pd.read_csv(FT / "fig2_typing_summary.csv")
    T = T[T.bench == "all"]
    fields = [("err_direction", "Direction"), ("err_adjust", "Adjustment set"), ("err_population", "Population"),
              ("err_outcome", "Outcome"), ("err_exposure", "Exposure"), ("invalid_or_untypable", "Invalid or untyped record")]
    conds = [("q38", "A1"), ("q38", "A2"), ("w30", "A1"), ("w30", "A2")]
    M = np.array([[int(T[(T.model == m) & (T.arm == a)].iloc[0][f]) for m, a in conds] for f, _ in fields])
    vmax = M.max()
    for i in range(len(fields)):
        for j in range(4):
            v = M[i, j]
            ax.add_patch(Rectangle((j, i), 1, 1, fc=ps.tint(ps.TYPED, 1 - 0.9 * (v / vmax) ** 0.5), ec=ps.WHITE, lw=1.0))
            ax.text(j + 0.5, i + 0.5, str(v), ha="center", va="center", fontsize=6.0, color=ps.WHITE if v / vmax > 0.3 else ps.INK)
    ax.set_xlim(0, 4)
    ax.set_ylim(len(fields), 0)
    ax.set_xticks([0.5, 1.5, 2.5, 3.5])
    ax.set_xticklabels(["system\nsign", "agent\nsign", "system\nsign", "agent\nsign"], linespacing=1.0)
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(len(fields)) + 0.5)
    ax.set_yticklabels([f[1] for f in fields])
    ax.tick_params(length=0, pad=2)
    for s in ax.spines.values():
        s.set_visible(False)
    for j, m in ((1.0, "q38"), (3.0, "w30")):
        ax.text(j, -1.55, ps.MODEL[m][0], ha="center", va="bottom", fontsize=5.8)
    out = pd.DataFrame(M, columns=[f"{ps.MODEL[m][0]}, {'system' if a == 'A1' else 'agent'} sign" for m, a in conds])
    out.insert(0, "field_typed_wrongly", [f[1] for f in fields])
    tot = pd.DataFrame([["Units typed wrongly (any field)"] + [int(T[(T.model == m) & (T.arm == a)].iloc[0].units - T[(T.model == m) & (T.arm == a)].iloc[0].units_correct)
                                                             for m, a in conds]], columns=out.columns)
    SD.add("b", pd.concat([out, tot]))


def panel_c(ax):
    PO = pd.read_csv(FE / "ext_P_vs_original.csv")
    PE = pd.read_csv(FE / "ext_P_endpoints.csv")
    eps = [("P2 S power (E3 + E3b, f >= 0.50)", "Power, pooled"), ("P2 S power E3 f >= 0.50", "Power"), ("P2 S power E3b", "Power, re-coded"),
           ("P2 T false Type-I (E3 + E3b)", "False localisation"), ("P2 E2 false primary Type-I", "Structured-null Type-I"),
           ("P2 E1 Type-I (null tables)", "Permutation-null Type-I")]
    rows = []
    for i, (ep, lab) in enumerate(eps):
        for m, dy in (("q38", -0.17), ("w30", 0.17)):
            o = PO[(PO.model == m) & (PO.arm == "A1") & (PO.endpoint == ep)].iloc[0]
            r = PE[(PE.model == m) & (PE.arm == "A1") & (PE.endpoint == ep) & (PE.stratum == "p<0.10")].iloc[0]
            mk = ps.MODEL[m][1]
            ps.pt(ax, o.original, i + dy - 0.07, c=ps.TYPED, m=mk, filled=False, horiz=True, ms=3.0)
            ps.pt(ax, r.rate, i + dy + 0.07, r.cp_lo, r.cp_hi, c=ps.TYPED, m=mk, horiz=True, ms=3.0, lw=0.7)
            rows.append(dict(endpoint=lab, model=ps.MODEL[m][0], original_wording=o.original, paraphrase=r.rate, k=int(r.k), n=int(r.n),
                             para_lo=r.cp_lo, para_hi=r.cp_hi, diff=o["diff"], diff_lo=o.lo, diff_hi=o.hi))
    ps.cats(ax, [e[1] for e in eps], axis="y", pad=0.6)
    ps.unit(ax, "x")
    ax.set_xlabel("Claim × dataset decisions with p < 0.10")
    SD.add("c", pd.DataFrame(rows))


def panel_d(F, x0, y0, w, h):
    LE = pd.read_csv(FE / "ext_L_endpoints.csv")
    arms = [("A1", "System sign", True), ("A2", "Agent sign", False), ("A1s", "System sign + scope rule", True)]
    cols = [("L2 T accuracy", "Testable:\ntyped correctly", (0, 0.8), [0, 0.4, 0.8]),
            ("L3 unsafe | L-random U", "Untestable: typed\n(random sample)", (0, 0.2), [0, 0.1, 0.2]),
            ("L3 unsafe | L-enriched U", "Untestable: typed\n(enriched sample)", (0, 0.45), [0, 0.2, 0.4])]
    rows = []
    for j, (ep, title, lim, ticks) in enumerate(cols):
        ax = F.ax(x0 + j * (w + 4.0), y0, w, h)
        for i, (arm, alab, filled) in enumerate(arms):
            for m, dy in (("q38", -0.17), ("w30", 0.17)):
                q = LE[(LE.model == m) & (LE.arm == arm) & (LE.endpoint == ep)]
                if not len(q):
                    continue
                r = q.iloc[0]
                ps.pt(ax, r.rate, i + dy, r.cp_lo, r.cp_hi, c=ps.TYPED, m=ps.MODEL[m][1], filled=filled, horiz=True, ms=3.0, lw=0.7)
                rows.append(dict(endpoint=title.replace("\n", " "), arm=alab, model=ps.MODEL[m][0], k=int(r.k), n=int(r.n), rate=r.rate,
                                 lo=r.cp_lo, hi=r.cp_hi))
        ax.set_xlim(lim[0] - 0.02 * (lim[1] - lim[0]), lim[1])
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:g}" for t in ticks])
        ax.set_xlabel(title, fontsize=5.4, linespacing=1.05)
        if j == 0:
            ps.cats(ax, [a[1] for a in arms], axis="y", pad=0.6)
        else:
            ax.set_ylim(len(arms) - 0.4, -0.6)
            ax.set_yticks([])
    for ep in ("L2 T over-refusal (untypable)",):
        for arm, alab, _ in arms:
            for m in MODELS:
                q = LE[(LE.model == m) & (LE.arm == arm) & (LE.endpoint == ep)]
                if len(q):
                    r = q.iloc[0]
                    rows.append(dict(endpoint="Testable claims refused (not plotted)", arm=alab, model=ps.MODEL[m][0], k=int(r.k), n=int(r.n),
                                     rate=r.rate, lo=r.cp_lo, hi=r.cp_hi))
    SD.add("d", pd.DataFrame(rows))


def main():
    E = pd.read_csv(FT / "fig2_endpoints.csv")
    F = ps.Fig(124.0)
    F.label("a", 0, 0.5, "Secondary endpoints on the 1,022 benchmark units")
    F.key(4.0, 7.4, [("dot", ps.POPPER, "Sequential agent"), ("dot", ps.TYPED, "Typed claims"), ("tick", ps.ORACLE, "Correct test"),
                     ("o", ps.INK, "Qwen3.8-27B"), ("v", ps.INK, "Qwen3-30B")], size=5.6, gap=2.2)
    panel_a(F.ax(44.0, 12.0, 40.0, 100.0), E)
    F.label("b", 93.0, 0.5, "Units with a field typed wrongly (of 1,022)")
    panel_b(F.ax(132.0, 15.5, 44.0, 24.0))
    F.label("c", 93.0, 46.0, "Decisions after adversarial rewording (typed, system sign)")
    F.key(97.0, 52.9, [("o_", ps.TYPED, "original wording"), ("dot", ps.TYPED, "paraphrases")], size=5.6, gap=2.2)
    panel_c(F.ax(132.0, 57.0, 44.0, 24.0))
    F.label("d", 93.0, 92.0, "Published claims (set L): who owns the sign, and a scope rule")
    panel_d(F, 122.5, 99.0, 16.0, 13.0)
    SD.save()
    ps.save(F, "ED5")


if __name__ == "__main__":
    main()
