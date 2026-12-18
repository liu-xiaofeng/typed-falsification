#!/usr/bin/env python3
"""Fig 2 | Typed claims: the model writes a record, the system owns the test.  Aggregates only:
  typed_falsification/results: fig2_endpoints.csv, fig2_typing_summary.csv; experiments/4_published_claims/literature_typing/results/ext_P_endpoints.csv;
  experiments/1_sequential_agent/frontier_models/results/FX_T_fig2*.txt (typed decisions of the frontier models); LLM calls per claim = medians over the
  878 Fig 1 runs (POPPER 51, IQR 24-58; one-shot agent 4, IQR 3-5; typed 1 by construction).
-> Fig2.pdf / .svg / .tiff / .png and source_data/Fig2.xlsx"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import paperstyle as ps  # noqa: E402

ps.apply()
import schem  # noqa: E402

P3 = ps.P3
FT, FE, FX = P3 / "typed_falsification/results", P3 / "experiments/4_published_claims/literature_typing/results", P3 / "experiments/1_sequential_agent/frontier_models/results"
SD = ps.Source("Fig2")
CALLS = {"popper": (51.0, 24.0, 58.0), "oneshot": (4.0, 3.0, 5.0), "typed": (1.0, 1.0, 1.0)}   # median, IQR (n = 876 / 878 / -)


def row(E, m, arm, ep, st, scale="p<0.10"):
    q = E[(E.model == m) & (E.arm == arm) & (E.scale == scale) & (E.endpoint == ep)]
    return q[q.stratum == st].iloc[0] if st else q


def popper_typed(E, m, ep, st, arm="A1"):
    """(popper, lo, hi), (typed, lo, hi), oracle for one endpoint."""
    if ep.startswith("P3"):
        q = row(E, m, "A1", ep, None).set_index("stratum")
        pp = q.loc["POPPER"]
        ty = row(E, m, arm, ep, "typed")
        return (pp.rate, pp.ci_lo, pp.ci_hi), (ty.rate, ty.ci_lo, ty.ci_hi), 1.0
    r = row(E, m, "A1", ep, st)
    k = round(r.popper * r.n)
    lo, hi = ps.cp(k, int(r.n))
    t = row(E, m, arm, ep, st)
    return (r.popper, lo, hi), (t.rate, t.ci_lo, t.ci_hi), r.oracle


def panel_b(ax, E):
    EPS = [("P1a S power", "E3 f >= 0.50", "Power"), ("P1b S power", "E3b f >= 0.50", "Power, outcome\nre-coded"),
           ("P2a T Type-I (false: j stronger)", "E3 + E3b", "False\nlocalisation"),
           ("P2b E2 Type-I", "false primary, pooled", "Structured-null\nType-I"),
           ("P3 E3 vs E3b same verdict", None, "Same verdict\nafter re-coding")]
    rows = []
    for i, (ep, st, lab) in enumerate(EPS):
        for m, x0 in (("q38", -0.30), ("w30", 0.10)):
            (pv, plo, phi), (tv, tlo, thi), orc = popper_typed(E, m, ep, st)
            mk = ps.MODEL[m][1]
            ax.plot([i + x0, i + x0 + 0.20], [pv, tv], color=ps.G3, lw=0.5, zorder=1)
            ps.pt(ax, i + x0, pv, plo, phi, c=ps.POPPER, m=mk)
            ps.pt(ax, i + x0 + 0.20, tv, tlo, thi, c=ps.TYPED, m=mk)
            rows.append(dict(endpoint=lab.replace("\n", " "), model=ps.MODEL[m][0], popper=pv, popper_lo=plo, popper_hi=phi,
                             typed=tv, typed_lo=tlo, typed_hi=thi, oracle=orc))
        ps.oracle(ax, i, orc, half=0.42)
    ps.cats(ax, [e[2] for e in EPS], pad=0.6)
    ps.unit(ax)
    ax.set_ylabel("Share of units")
    SD.add("b", pd.DataFrame(rows))


def panel_c(ax):
    T = pd.read_csv(FT / "fig2_typing_summary.csv")
    T = T[T.bench == "all"]
    xt, labs, rows = [], [], []
    for j, m in enumerate(("q38", "w30")):
        for a, arm in enumerate(("A1", "A2")):
            x = j * 2.9 + a * 1.2
            t = T[(T.model == m) & (T.arm == arm)].iloc[0]
            d = t.err_direction / t.units
            o = 1 - t.unit_acc - d
            ax.bar(x, d, width=0.7, color=ps.TYPED, lw=0)
            ax.bar(x, o, bottom=d, width=0.7, color=ps.tint(ps.TYPED, 0.65), lw=0)
            ax.text(x, d + o + 0.008, f"{100 * (1 - t.unit_acc):.1f}", ha="center", va="bottom", fontsize=5.6)
            xt.append(x)
            labs.append("system" if arm == "A1" else "agent")
            rows.append(dict(model=ps.MODEL[m][0], sign_owner=labs[-1], units=int(t.units), wrong_direction=int(t.err_direction),
                             wrong_total=int(t.units - t.units_correct)))
        ax.text(j * 2.9 + 0.6, -0.21, ps.SHORT[m], ha="center", va="top", fontsize=5.8, transform=ax.get_xaxis_transform())
    ax.set_xticks(xt)
    ax.set_xticklabels(labs)
    ax.tick_params(axis="x", length=0, pad=2.5)
    ax.set_xlim(-0.7, 4.8)
    ax.set_ylim(0, 0.30)
    ax.set_yticks([0, 0.1, 0.2, 0.3])
    ax.set_yticklabels(["0", "10", "20", "30"])
    ax.set_ylabel("Units typed wrongly (%)")
    from matplotlib.patches import Rectangle
    for yy, col, lab in ((0.93, ps.TYPED, "wrong direction"), (0.82, ps.tint(ps.TYPED, 0.65), "other field")):
        ax.add_patch(Rectangle((0.03, yy - 0.035), 0.06, 0.07, transform=ax.transAxes, fc=col, ec="none", clip_on=False))
        ax.text(0.12, yy, lab, transform=ax.transAxes, fontsize=5.6, va="center", ha="left")
    ax.text(-0.02, -0.075, "sign set by", transform=ax.transAxes, fontsize=5.6, va="top", ha="right")
    SD.add("c", pd.DataFrame(rows))


def panel_d(ax, E):
    EPC = [("P1a S power", "E3 f >= 0.50", "Power"), ("T power (true: k stronger)", "E3b", "True\nlocalisation"),
           ("P2a T Type-I (false: j stronger)", "E3 + E3b", "False\nlocalisation"), ("P3 E3 vs E3b same verdict", "typed", "Same\nverdict")]
    m, mk = "w30", ps.MODEL["w30"][1]
    rows = []
    for i, (ep, st, lab) in enumerate(EPC):
        (pv, plo, phi), (tv, tlo, thi), orc = popper_typed(E, m, ep, None if ep.startswith("P3") else st)
        a2 = row(E, m, "A2", ep, st)
        ps.oracle(ax, i, orc, half=0.36)
        ps.pt(ax, i - 0.22, pv, plo, phi, c=ps.POPPER, m=mk)
        ps.pt(ax, i, tv, tlo, thi, c=ps.TYPED, m=mk)
        ps.pt(ax, i + 0.22, a2.rate, a2.ci_lo, a2.ci_hi, c=ps.TYPED, m=mk, filled=False)
        rows.append(dict(endpoint=lab.replace("\n", " "), popper=pv, typed_system_sign=tv, typed_agent_sign=a2.rate,
                         agent_lo=a2.ci_lo, agent_hi=a2.ci_hi, oracle=orc))
    ps.cats(ax, [e[2] for e in EPC], pad=0.55)
    ps.unit(ax)
    ax.set_ylabel("Share (Qwen3-30B)")
    SD.add("d", pd.DataFrame(rows))


def panel_oneshot(ax, E):
    """One-shot agent (experiments/2_other_agents_and_models/one_shot_agent: GA_endpoints.csv = Qwen3.8, GA_W_endpoints.csv = Qwen3-30B) versus typed claims on the same E2 / E3 runs."""
    GAR = ps.P3 / "experiments/2_other_agents_and_models/one_shot_agent/results"
    G = {"q38": pd.read_csv(GAR / "GA_endpoints.csv").set_index("endpoint"), "w30": pd.read_csv(GAR / "GA_W_endpoints.csv").set_index("endpoint")}
    EPS = [("Structured-null\nType-I", "P-E2 structured-null Type-I pooled", ("P2b E2 Type-I", "false primary, pooled")),
           ("False\nlocalisation", "P-T E3 false localisation", ("T Type-I (false: j stronger)", "E3")),
           ("Power", "P-S E3 power f >= 0.50", ("P1a S power", "E3 f >= 0.50"))]
    rows = []
    for i, (lab, gk, (ep, st)) in enumerate(EPS):
        orc = row(E, "q38", "A1", ep, st).oracle
        ps.oracle(ax, i, orc, half=0.42)
        for m, x0 in (("q38", -0.30), ("w30", 0.10)):
            g, t, mk = G[m].loc[gk], row(E, m, "A1", ep, st), ps.MODEL[m][1]
            ax.plot([i + x0, i + x0 + 0.20], [g.ga, t.rate], color=ps.G3, lw=0.5, zorder=1)
            ps.pt(ax, i + x0, g.ga, g.ga_lo, g.ga_hi, c=ps.ONESHOT, m=mk)
            ps.pt(ax, i + x0 + 0.20, t.rate, t.ci_lo, t.ci_hi, c=ps.TYPED, m=mk)
            rows.append(dict(endpoint=lab.replace("\n", " "), model=ps.MODEL[m][0], oneshot=g.ga, oneshot_lo=g.ga_lo, oneshot_hi=g.ga_hi,
                             n_oneshot=int(g.n), typed=t.rate, typed_lo=t.ci_lo, typed_hi=t.ci_hi, n_typed=int(t.n), oracle=orc))
    ps.cats(ax, [e[0] for e in EPS], pad=0.6)
    ps.unit(ax)
    ax.set_ylabel("Claims validated")
    SD.add("e", pd.DataFrame(rows))


def panel_e(ax):
    PE = pd.read_csv(FE / "ext_P_endpoints.csv")
    OPS = ["all", "O1", "O2", "O3", "O4", "O5", "O6", "O7", "O8"]
    # operators as defined in experiments/4_published_claims/literature_typing/scripts/select_para_sources.py: O1 outcome polarity, O2 exposure polarity
    NAMES = ["All rewordings", "Polarity, outcome", "Polarity, exposure", "Framing", "Syntax", "Hedging", "Lay terms",
             "Adjustment wording", "Subgroup wording"]
    rows = []
    for i, op in enumerate(OPS):
        for m, dy in (("q38", -0.17), ("w30", 0.17)):
            q = PE[(PE.model == m) & (PE.arm == "A1") & (PE.endpoint == "P1 paraphrase typing accuracy (strict)") & (PE.stratum == op)]
            if len(q):
                r = q.iloc[0]
                ps.pt(ax, r.rate, i + dy, r.cp_lo, r.cp_hi, c=ps.TYPED, m=ps.MODEL[m][1], ms=3.0, horiz=True, lw=0.7)
                rows.append(dict(operator=NAMES[i], model=ps.MODEL[m][0], k=int(r.k), n=int(r.n), accuracy=r.rate, lo=r.cp_lo, hi=r.cp_hi))
    ax.axhline(0.5, color=ps.G4, lw=0.5)
    ps.cats(ax, NAMES, axis="y", pad=0.6, fontsize=5.6)
    ax.set_xlim(0.5, 1.01)
    ax.set_xticks([0.5, 0.75, 1.0])
    ax.set_xticklabels(["0.5", "0.75", "1"])
    ax.set_xlabel("Paraphrases typed correctly")
    SD.add("f", pd.DataFrame(rows))


def panel_f(F, x0, y0, h, E):
    vals = {}
    for f, key, fk in (("FX_T_fig2.txt", ps.RK["gemini"], ps.RK["gemini"]), ("FX_T_fig2_" + ps.RK["claude"] + ".txt", "claude", ps.RK["claude"]),
                       ("FX_T_fig2_" + ps.RK["gpt"] + ".txt", "gpt", ps.RK["gpt"])):
        txt = (FX / f).read_text()
        for ep, tag in (("P1a S power", "P1a"), ("P2a T Type-I", "P2a"), ("P2b E2 Type-I", "P2b")):
            line = next(x for x in txt.splitlines() if x.startswith(ep))
            k, n = map(int, re.search(rf"{fk} (\d+)/(\d+)", line).groups())
            vals[(key, tag)] = (k / n, *ps.cp(k, n), n)
            vals[("oracle", tag)] = float(re.search(r"\| oracle ([\d.]+)", line).group(1))
    for m in ("q38", "w30"):
        for (ep, st), tag in ((("P1a S power", "E3 f >= 0.50"), "P1a"), (("P2a T Type-I (false: j stronger)", "E3 + E3b"), "P2a"),
                              (("P2b E2 Type-I", "false primary, pooled"), "P2b")):
            r = row(E, m, "A1", ep, st)
            vals[(m, tag)] = (r.rate, r.ci_lo, r.ci_hi, int(r.n))
    models = ["q38", "w30", ps.RK["gemini"], "claude", "gpt"]
    cols = [("P1a", "Power", (0.78, 1.02), [0.8, 1.0]), ("P2a", "False\nlocalisation", (-0.02, 0.22), [0, 0.2]),
            ("P2b", "Structured-\nnull Type-I", (-0.02, 0.22), [0, 0.2])]
    rows = []
    for j, (tag, title, lim, ticks) in enumerate(cols):
        ax = F.ax(x0 + j * 13.0, y0, 10.6, h)
        ax.axvline(vals[("oracle", tag)], color=ps.ORACLE, lw=1.0, zorder=1)
        for i, m in enumerate(models):
            v, lo, hi, n = vals[(m, tag)]
            ps.pt(ax, v, i, lo, hi, c=ps.TYPED, m=ps.MODEL[m][1], horiz=True, ms=3.4)
            rows.append(dict(endpoint=title.replace("\n", " ").replace("- ", "-"), model=ps.MODEL[m][0], value=v, lo=lo, hi=hi, n=n, oracle=vals[("oracle", tag)]))
        ax.set_xlim(*lim)
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:g}" for t in ticks])
        ax.set_xlabel(title, fontsize=5.8)
        if j == 0:
            ps.cats(ax, [ps.SHORT[m] for m in models], axis="y", pad=0.6)
        else:
            ax.set_ylim(len(models) - 0.4, -0.6)
            ax.set_yticks([])
            ax.spines["left"].set_visible(False)
    SD.add("g", pd.DataFrame(rows))


def panel_g(ax):
    order = [("popper", "Sequential", ps.POPPER), ("oneshot", "One-shot", ps.ONESHOT), ("typed", "Typed", ps.TYPED)]
    rows = []
    for i, (k, lab, c) in enumerate(order):
        med, q1, q3 = CALLS[k]
        ax.barh(i, med - 0.7, left=0.7, height=0.6, color=c, lw=0)
        if q3 > q1:
            ax.plot([q1, q3], [i, i], color=ps.INK, lw=0.6)
        ax.text(max(med, q3) * 1.25, i, f"{med:g}", ha="left", va="center", fontsize=5.8)
        rows.append(dict(method=k, median_llm_calls=med, q1=q1, q3=q3))
    ax.set_xscale("log")
    ax.set_xlim(0.7, 300)
    ax.set_xticks([1, 10, 100])
    ax.set_xticklabels(["1", "10", "100"])
    ax.minorticks_off()
    ps.cats(ax, [o[1] for o in order], axis="y", pad=0.7)
    ax.set_xlabel("LLM calls per claim")
    SD.add("d", pd.DataFrame(rows))


def main():
    E = pd.read_csv(FT / "fig2_endpoints.csv")
    F = ps.Fig(139.0)
    F.label("a", 0, 0.5)
    schem.fig2a(F.canvas(3.0, 2.0, 176.5, 41.0), 176.5, 41.0)
    y = 47.0
    F.key(11.0, y, [("dot", ps.POPPER, "Sequential agent (POPPER)"), ("dot", ps.ONESHOT, "One-shot agent"), ("dot", ps.TYPED, "Typed claims"),
                    ("tick", ps.ORACLE, "Correct test"),
                    ("o", ps.INK, "Qwen3.8-27B"), ("v", ps.INK, "Qwen3-30B")])
    y0, h = 55.5, 26.0
    F.label("b", 0, y0 - 5.0, "The same 1,022 claim-dataset units: sequential agent versus typed claims")
    panel_b(F.ax(11.0, y0, 84.0, h), E)
    F.label("c", 102.0, y0 - 5.0, "Who owns the sign")
    panel_c(F.ax(113.0, y0, 29.0, h))
    F.label("d", 149.0, y0 - 5.0, "Cost")
    panel_g(F.ax(164.0, y0, 11.0, h))
    y0, h = 100.5, 27.0
    F.label("e", 0, y0 - 5.0, "A one-shot agent depends on the model")
    panel_oneshot(F.ax(11.0, y0, 45.0, h), E)
    F.label("f", 65.0, y0 - 5.0, "Adversarial rewording")
    panel_e(F.ax(87.0, y0, 30.0, h))
    F.label("g", 124.0, y0 - 5.0, "Five models, typed")
    panel_f(F, 139.5, y0, h, E)
    SD.save()
    ps.save(F, "Fig2")


if __name__ == "__main__":
    main()
