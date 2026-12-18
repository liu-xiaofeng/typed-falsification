#!/usr/bin/env python3
"""Fig 1 | Sequential agentic falsification is calibrated on permutation nulls but not on structured data; a one-shot
agent with the same model is.  Aggregates only, read from existing result tables:
  experiments/1_sequential_agent/imaging_test_beds/results: summary_typeI.csv, e2_mechanisms.csv, e2_gate.csv, e2_test_types.csv, oracle_tests.csv,
                             e3_endpoints_e3_q38.csv, e3_gate.csv, e3b_h1_direction.csv           (POPPER, oracle)
  experiments/2_other_agents_and_models/one_shot_agent/results/GA_endpoints.csv                                                                 (one-shot agent)
  experiments/1_sequential_agent/frontier_models/results: FX_P_multi.csv, FX_P_mechanism.csv, e3syn_gate.csv                             (frontier models)
Main panels show the main model (Qwen3.8-27B); the second open model is in Extended Data 3.
-> Fig1.pdf / .svg / .tiff / .png and source_data/Fig1.xlsx"""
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
G2, GA, FX = P3 / "experiments/1_sequential_agent/imaging_test_beds/results", P3 / "experiments/2_other_agents_and_models/one_shot_agent/results", P3 / "experiments/1_sequential_agent/frontier_models/results"
SD = ps.Source("Fig1")
D = 0.17   # half-offset between the two agents inside a category


def ci(s):
    a, b = s.strip("[]").split(",")
    return float(a), float(b)


def load():
    M = pd.read_csv(G2 / "e2_mechanisms.csv")
    M = M[M.exp == "e2_q38"].set_index("family")
    TI = pd.read_csv(G2 / "summary_typeI.csv")
    perm = TI[(TI.exp == "adni_rc1_q38") & (TI.metric == "typeI") & (TI.convention == "all_runs")].iloc[0]
    GE = pd.read_csv(GA / "GA_endpoints.csv").set_index("endpoint")
    O = pd.read_csv(G2 / "oracle_tests.csv")
    Gt = pd.read_csv(G2 / "e2_gate.csv")
    return M, perm, GE, O, Gt


def panel_b(ax, M, perm, GE, O, Gt):
    cats = [("Permutation\nnull", "perm"), ("Conditional\nindependence", "F1"), ("Regional\nspecificity", "F2"),
            ("Effect\nmodification", "F3"), ("Pooled", "ALL primary")]
    ga_key = {"perm": "P-E1 permutation-null Type-I", "F1": "P-E2 structured-null Type-I F1", "F2": "P-E2 structured-null Type-I F2",
              "F3": "P-E2 structured-null Type-I F3", "ALL primary": "P-E2 structured-null Type-I pooled"}
    rows = []
    ps.nominal(ax)
    ax.axvspan(0.5, 4.5, fc="#F5F5F5", ec="none", zorder=-5)    # structured nulls, set apart from the permutation null
    for i, (lab, k) in enumerate(cats):
        if k == "perm":
            y, lo, hi = perm.rate, perm.ci_lo, perm.ci_hi
            orc = float((O[O.table.isin([f"perm_{i:02d}" for i in range(1, 6)])].p < 0.10).mean())   # the 250 (claim, table) pairs of the runs: permutations 1-5
        else:
            y, (lo, hi) = M.loc[k].typeI, ci(M.loc[k].ci)
            g = Gt[~Gt.truth & Gt.primary] if k == "ALL primary" else Gt[(Gt.family == k) & ~Gt.truth & Gt.primary]
            orc = float((g.p_oracle < 0.10).mean())
        g_ = GE.loc[ga_key[k]]
        ps.oracle(ax, i, orc, half=0.34)
        ps.pt(ax, i - D, y, lo, hi, c=ps.POPPER)
        ps.pt(ax, i + D, g_.ga, g_.ga_lo, g_.ga_hi, c=ps.ONESHOT)
        rows.append(dict(test_bed=lab.replace("\n", " "), popper=y, popper_lo=lo, popper_hi=hi, oneshot=g_.ga, oneshot_lo=g_.ga_lo,
                         oneshot_hi=g_.ga_hi, oracle=orc, n=int(g_.n)))
    ps.cats(ax, [c[0] for c in cats])
    ax.set_ylim(0, 0.62)
    ax.set_yticks([0, 0.2, 0.4, 0.6])
    ax.set_ylabel("False claims validated")
    ax.plot([0.62, 4.38], [0.60, 0.60], color=ps.INK, lw=0.5, clip_on=False)
    ax.text(2.5, 0.61, "structured nulls", ha="center", va="bottom", fontsize=6.0)
    ax.text(4.62, 0.10, "α", fontsize=6.0, va="center", ha="left", clip_on=False)
    SD.add("b", pd.DataFrame(rows))


def panel_c(ax, GE):
    E = pd.read_csv(G2 / "e3_endpoints_e3_q38.csv")
    s = E[E.endpoint.eq("S power") & E.stratum.str.startswith("f=")].reset_index(drop=True)
    fs = [0.10, 0.25, 0.50, 0.75]
    x = np.arange(4)
    ax.plot(x, s.oracle_sim, color=ps.ORACLE, lw=1.0, zorder=2)
    g = [GE.loc[f"E3 S power f = {f:.2f}"] for f in fs]
    ax.plot(x - 0.07, s.rate, color=ps.POPPER, lw=0.7, zorder=2)
    ax.plot(x + 0.07, [r.ga for r in g], color=ps.ONESHOT, lw=0.7, zorder=2)
    for i in range(4):
        ps.pt(ax, x[i] - 0.07, s.rate[i], s.ci_lo[i], s.ci_hi[i], c=ps.POPPER)
        ps.pt(ax, x[i] + 0.07, g[i].ga, g[i].ga_lo, g[i].ga_hi, c=ps.ONESHOT)
    ax.set_xticks(x)
    ax.set_xticklabels(["0.10", "0.25", "0.50", "0.75"])
    ax.set_xlim(-0.35, 3.35)
    ps.unit(ax)
    ax.set_xlabel("Planted effect f (share of regional variance)")
    ax.set_ylabel("True claims validated")
    SD.add("c", pd.DataFrame(dict(f=fs, popper=s.rate, popper_lo=s.ci_lo, popper_hi=s.ci_hi, oneshot=[r.ga for r in g],
                                  oneshot_lo=[r.ga_lo for r in g], oneshot_hi=[r.ga_hi for r in g], oracle=s.oracle_sim, n=s.n)))


def panel_d(ax, GE):
    E = pd.read_csv(G2 / "e3_endpoints_e3_q38.csv")
    G3 = pd.read_csv(G2 / "e3_gate.csv")
    cats = [("False:\nneighbour", "T Type-I (false: j stronger than k)", "P-T E3 false localisation", "T", False),
            ("True:\ntarget", "T power (true: k stronger than j)", "E3 T power (true localisation)", "T", True),
            ("False:\nremote", "R Type-I (remote region)", "E3 R Type-I (remote region)", "R", False)]
    rows = []
    for i, (lab, ep, gk, fam, truth) in enumerate(cats):
        r = E[E.endpoint.eq(ep) & E.stratum.eq("pooled")].iloc[0]
        g = GE.loc[gk]
        orc = float((G3[G3.family.eq(fam) & G3.truth.eq(truth)].p_oracle <= 0.10).mean())
        ps.oracle(ax, i, orc, half=0.34)
        ps.pt(ax, i - D, r.rate, r.ci_lo, r.ci_hi, c=ps.POPPER)
        ps.pt(ax, i + D, g.ga, g.ga_lo, g.ga_hi, c=ps.ONESHOT)
        rows.append(dict(claim=lab.replace("\n", " "), popper=r.rate, popper_lo=r.ci_lo, popper_hi=r.ci_hi, oneshot=g.ga,
                         oneshot_lo=g.ga_lo, oneshot_hi=g.ga_hi, oracle=orc, n=int(g.n)))
    ps.cats(ax, [c[0] for c in cats])
    ps.unit(ax)
    ax.set_ylabel("Claims validated")
    SD.add("d", pd.DataFrame(rows))


def panel_e(ax):
    K = pd.read_csv(G2 / "e2_test_types.csv")
    K = K[K.exp == "e2_q38"]
    fams = [("Regional\nspecificity", "F2", "comparison"), ("Effect\nmodification", "F3", "interaction")]
    rows = []
    for i, (lab, f, kind) in enumerate(fams):
        r = K[(K.family == f) & (K.kind == kind)].iloc[0]
        k, n = int(r.crossing_n), int(r.crossing_total)
        lo, hi = ps.cp(k, n)
        ax.plot([k / n, r.base_share], [i, i], color=ps.G3, lw=0.6, zorder=1)
        ps.pt(ax, r.base_share, i, c=ps.G1, filled=False, horiz=True)
        ps.pt(ax, k / n, i, lo, hi, c=ps.POPPER, horiz=True)
        ax.text(k / n, i + 0.20, f"{k}/{n}", fontsize=5.6, va="top", ha="center")
        if i == 0:
            ax.text(k / n, i - 0.30, "decisive\nsub-test", fontsize=5.6, ha="center", va="bottom", linespacing=1.0)
            ax.text(r.base_share, i - 0.30, "all\nsub-tests", fontsize=5.6, ha="center", va="bottom", linespacing=1.0)
        rows.append(dict(family=lab.replace("\n", " "), implied_test=kind, share_all_subtests=r.base_share, n_all=int(r.n_base),
                         decisive_k=k, decisive_n=n, decisive_lo=lo, decisive_hi=hi))
    ps.cats(ax, [f[0] for f in fams], axis="y", pad=0.75)
    ps.unit(ax, "x")
    ax.set_xlabel("Share using the test the claim implies")
    SD.add("e", pd.DataFrame(rows))


def panel_f(ax):
    H = pd.read_csv(G2 / "e3b_h1_direction.csv")
    H = H[(H.by == "sign_vs_coding") & (H.family == "S")]
    segs = [("wrong", "wrong sign", ps.POPPER), ("none", "no sign", ps.G5), ("correct", "correct sign", ps.G3)]
    rows = []
    for i, (lab, exp) in enumerate((("decline\ncoded −", "e3_q38"), ("decline\ncoded +", "e3b_q38"))):
        left = 0.0
        for lv, sl, col in segs:
            r = H[(H.exp == exp) & (H.level == lv)].iloc[0]
            ax.barh(i, r.n_share, left=left, height=0.56, color=col, edgecolor=ps.WHITE, lw=0.6)
            if lv == "wrong":
                ax.text(left + r.n_share / 2, i, f"{r.n_share:.0%}", ha="center", va="center", fontsize=5.8, color=ps.WHITE, fontweight="bold")
            if i == 0:
                ax.text(left + r.n_share / 2, -0.36, sl, ha="center", va="bottom", fontsize=5.6)
            rows.append(dict(coding=lab.replace("\n", " "), sign_in_h1=lv, share=r.n_share, n_subtests=int(r.n)))
            left += r.n_share
    ps.cats(ax, ["decline\ncoded −", "decline\ncoded +"], axis="y", pad=0.75)
    ps.unit(ax, "x", lim=(0, 1.0))
    ax.set_xlabel("Sub-tests on true claims")
    SD.add("f", pd.DataFrame(rows))


def panel_g(ax, M, GE):
    ps.nominal(ax)
    rows = []
    for i, w in enumerate(("explicit", "implicit")):
        r = M.loc[f"all · {w}"]
        lo, hi = ci(r.ci)
        g = GE.loc[f"E2 Type-I pooled | {w}"]
        ps.pt(ax, i - D * 0.8, r.typeI, lo, hi, c=ps.POPPER)
        ps.pt(ax, i + D * 0.8, g.ga, g.ga_lo, g.ga_hi, c=ps.ONESHOT)
        rows.append(dict(wording=w, popper=r.typeI, popper_lo=lo, popper_hi=hi, oneshot=g.ga, oneshot_lo=g.ga_lo, oneshot_hi=g.ga_hi, n=int(g.n)))
    ps.cats(ax, ["Explicit\n('independently of Z')", "Implicit\n(as written in papers)"], pad=0.55)
    ax.set_ylim(0, 0.62)
    ax.set_yticks([0, 0.2, 0.4, 0.6])
    ax.set_ylabel("False claims validated")
    SD.add("g", pd.DataFrame(rows))


FXM = [("q38", "q38"), (ps.RK["gemini"], ps.RK["gemini"]), ("claude", ps.RK["claude"] + "+" + ps.RK["claude_fx2"]), ("gpt", ps.RK["gpt"] + "+" + ps.RK["gpt_fx2"])]


def panel_h(ax):
    P = pd.read_csv(FX / "FX_P_multi.csv")
    g3 = pd.read_csv(FX / "e3syn_gate.csv")
    s_or = float((g3[(g3.family == "S") & (g3.f >= 0.5)].p_oracle < 0.1).mean())
    t_or = float((g3[(g3.family == "T") & ~g3.truth].p_oracle < 0.1).mean())
    ax.plot([0, 1], [0, 1], color=ps.G4, lw=0.6, zorder=0)
    ax.plot(t_or, s_or, marker="*", ms=6.5, color=ps.ORACLE, mec=ps.WHITE, mew=0.3, zorder=6, clip_on=False)
    ax.annotate("oracle", (t_or, s_or), xytext=(0.05, 0.56), textcoords="data", fontsize=5.6, ha="left", va="center",
                arrowprops=dict(arrowstyle="-", lw=0.4, color=ps.INK, shrinkA=1, shrinkB=3))
    off = {"q38": (0, -19, "center"), ps.RK["gemini"]: (5, -7, "left"), "claude": (5, -13, "left"), "gpt": (5, 3, "left")}
    rows = []
    for k, m in FXM:
        s = P[(P.endpoint == "S power f>=0.50") & (P.model == m)].iloc[0]
        t = P[(P.endpoint == "T false localisation") & (P.model == m)].iloc[0]
        ax.plot([t.cp_lo, t.cp_hi], [s.rate, s.rate], color=ps.POPPER, lw=0.8, zorder=2)
        ax.plot([t.rate, t.rate], [s.cp_lo, s.cp_hi], color=ps.POPPER, lw=0.8, zorder=2)
        ax.plot(t.rate, s.rate, ps.MODEL[k][1], ms=4.0, mfc=ps.POPPER, mec=ps.WHITE, mew=0.35, zorder=4)
        dx, dy, ha = off[k]
        ax.annotate(ps.SHORT[k], (t.rate, s.rate), xytext=(dx, dy), textcoords="offset points", fontsize=5.6, ha=ha)
        rows.append(dict(model=ps.MODEL[k][0], false_localisation=t.rate, fl_lo=t.cp_lo, fl_hi=t.cp_hi, n_false=int(t.n),
                         power=s.rate, power_lo=s.cp_lo, power_hi=s.cp_hi, n_true=int(s.n)))
    ps.unit(ax)
    ps.unit(ax, "x")
    ax.set_xlabel("False localisation validated")
    ax.set_ylabel("True claims validated")
    SD.add("h", pd.DataFrame(rows))


def panel_ij(ax_i, ax_j):
    P = pd.read_csv(FX / "FX_P_multi.csv")
    T = pd.read_csv(FX / "FX_P_mechanism.csv")
    T = T[T.task == "all"].set_index("model")
    ps.nominal(ax_i, horiz=True)
    ri, rj = [], []
    for i, (k, m) in enumerate(FXM):
        a = P[(P.endpoint == "null Type-I") & (P.model == m)].iloc[0]
        b = P[(P.endpoint == "E2 pooled Type-I") & (P.model == m)].iloc[0]
        mk = ps.MODEL[k][1]
        ps.pt(ax_i, a.rate, i - 0.14, a.cp_lo, a.cp_hi, c=ps.POPPER, m=mk, filled=False, horiz=True)
        ps.pt(ax_i, b.rate, i + 0.14, b.cp_lo, b.cp_hi, c=ps.POPPER, m=mk, horiz=True)
        ri.append(dict(model=ps.MODEL[k][0], permutation_null=a.rate, pn_lo=a.cp_lo, pn_hi=a.cp_hi, n_pn=int(a.n),
                       structured_null=b.rate, sn_lo=b.cp_lo, sn_hi=b.cp_hi, n_sn=int(b.n)))
        r = T.loc[m]
        ax_j.barh(i, r.noexec_rate, height=0.52, color=ps.POPPER, lw=0)
        ax_j.plot([r.noexec_lo, r.noexec_hi], [i, i], color=ps.INK, lw=0.6)
        ax_j.text(max(r.noexec_hi, 0.0) + 0.03, i, f"{int(r.val_noexec)}/{int(r.validated)}", va="center", ha="left", fontsize=5.6)
        rj.append(dict(model=ps.MODEL[k][0], validations=int(r.validated), without_executed_code=int(r.val_noexec),
                       share=r.noexec_rate, lo=r.noexec_lo, hi=r.noexec_hi))
    ps.cats(ax_i, [ps.SHORT[k] for k, _ in FXM], axis="y", pad=0.6)
    ps.unit(ax_i, "x")
    ax_i.set_xlabel("False claims validated")
    ax_j.set_ylim(*ax_i.get_ylim())
    ax_j.set_yticks([])
    ax_j.spines["left"].set_visible(True)
    ps.unit(ax_j, "x", lim=(0, 1.0))
    ax_j.set_xlabel("Validations with no code executed")
    SD.add("i", pd.DataFrame(ri))
    SD.add("j", pd.DataFrame(rj))


def main():
    M, perm, GE, O, Gt = load()
    F = ps.Fig(180.0)
    # ---- a: schematic (also the colour key)
    F.label("a", 0, 0.5)
    schem.fig1a(F.canvas(3.0, 2.0, 176.5, 47.0), 176.5, 47.0)
    # ---- row 2: the same model on the same runs
    y = 52.8
    F.key(11.0, y - 0.3, [("dot", ps.POPPER, "Sequential agent (POPPER)"), ("dot", ps.ONESHOT, "One-shot agent"),
                          ("tick", ps.ORACLE, "Correct test"), ("dash", ps.G2, "nominal α = 0.10")])
    F.text(179.5, y - 1.5, "Qwen3.8-27B, identical runs", ha="right", fontsize=6.0)
    y0, h = 60.5, 27.0
    F.label("b", 0, y0 - 5.0, "False claims validated, by test bed")
    panel_b(F.ax(11.0, y0, 69.0, h), M, perm, GE, O, Gt)
    F.label("c", 88.0, y0 - 5.0, "Planted PET signal: power")
    panel_c(F.ax(99.0, y0, 31.0, h), GE)
    F.label("d", 137.0, y0 - 5.0, "Planted PET signal: localisation")
    panel_d(F.ax(148.0, y0, 31.5, h), GE)
    # ---- row 3: why the sequential agent fails
    y0, h = 103.5, 22.0
    F.label("e", 0, y0 - 5.0, "The decisive sub-test is not the implied one")
    panel_e(F.ax(19.0, y0, 34.0, h))
    F.label("f", 62.0, y0 - 5.0, "Direction the agent writes into its test")
    panel_f(F.ax(76.0, y0, 40.0, h))
    F.label("g", 125.0, y0 - 5.0, "Wording of the claim")
    panel_g(F.ax(136.0, y0, 43.5, h), M, GE)
    # ---- row 4: frontier models under the sequential agent (synthetic replicas)
    y0, h = 142.0, 30.0
    F.label("h", 0, y0 - 5.0, "Frontier models: localisation")
    panel_h(F.ax(11.0, y0, 33.0, h))
    F.label("i", 52.0, y0 - 5.0, "Frontier models: nulls")
    ax_i = F.ax(67.0, y0, 44.0, h)
    F.label("j", 121.0, y0 - 5.0, "Verdicts resting on numbers never computed")
    ax_j = F.ax(123.0, y0, 44.0, h)
    panel_ij(ax_i, ax_j)
    F.key(67.0, y0 - 0.2, [("o_", ps.POPPER, "permutation null"), ("dot", ps.POPPER, "structured null")], size=5.6)
    SD.save()
    ps.save(F, "Fig1")


if __name__ == "__main__":
    main()
