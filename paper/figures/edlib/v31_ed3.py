#!/usr/bin/env python3
"""Extended Data Fig. 3 | The second open model and the remaining mechanisms of the sequential agent.
Every Fig. 1 endpoint for both open models (Qwen3.8-27B 'o', Qwen3-30B 'v'), plus outcome re-coding, verdict agreement
between re-coded runs and the causes of missed true claims.  Aggregates of agent verdicts only:
  experiments/1_sequential_agent/imaging_test_beds/results: summary_typeI.csv, e2_mechanisms.csv, e2_gate.csv, oracle_tests.csv, e2_test_types.csv,
  e3_endpoints_e3_{q38,w30}.csv, e3_gate.csv, e3b_h1_direction.csv, e3b_endpoints_e3b_{q38,w30}.csv, e3b_agreement.csv,
  e3_miss_causes.csv.   -> ED3.pdf / .svg / .tiff / .png, source_data/ED3.xlsx"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import paperstyle as ps  # noqa: E402

ps.apply()
G2 = ps.P3 / "experiments/1_sequential_agent/imaging_test_beds/results"
SD = ps.Source("ED3")
MODELS = [("q38", -0.16), ("w30", 0.16)]
C = ps.POPPER


def ci(s):
    a, b = s.strip("[]").split(",")
    return float(a), float(b)


def mk(m):
    return ps.MODEL[m][1]


def panel_a(ax):
    M = pd.read_csv(G2 / "e2_mechanisms.csv")
    TI = pd.read_csv(G2 / "summary_typeI.csv")
    O = pd.read_csv(G2 / "oracle_tests.csv", usecols=["table", "p"])
    Gt = pd.read_csv(G2 / "e2_gate.csv")
    cats = [("Permutation\nnull", "perm"), ("Conditional\nindependence", "F1"), ("Regional\nspecificity", "F2"),
            ("Effect\nmodification", "F3"), ("Pooled", "ALL primary")]
    ps.nominal(ax)
    rows = []
    for i, (lab, k) in enumerate(cats):
        if k == "perm":
            orc = float((O[O.table.isin([f"perm_{i:02d}" for i in range(1, 6)])].p < 0.10).mean())   # the 250 (claim, table) pairs of the runs: permutations 1-5
        else:
            g = Gt[~Gt.truth & Gt.primary] if k == "ALL primary" else Gt[(Gt.family == k) & ~Gt.truth & Gt.primary]
            orc = float((g.p_oracle < 0.10).mean())
        ps.oracle(ax, i, orc, half=0.34)
        for m, off in MODELS:
            if k == "perm":
                r = TI[(TI.exp == f"adni_rc1_{m}") & (TI.metric == "typeI") & (TI.convention == "all_runs")].iloc[0]
                y, lo, hi, n = r.rate, r.ci_lo, r.ci_hi, int(r.n)
            else:
                r = M[(M.exp == f"e2_{m}") & (M.family == k)].iloc[0]
                y, (lo, hi), n = r.typeI, ci(r.ci), int(r.n_null)
            ps.pt(ax, i + off, y, lo, hi, c=C, m=mk(m))
            rows.append(dict(test_bed=lab.replace("\n", " "), model=ps.MODEL[m][0], rate=y, lo=lo, hi=hi, n=n, oracle=orc))
    ps.cats(ax, [c[0] for c in cats])
    ax.set_ylim(0, 0.82)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.set_ylabel("False claims validated")
    ax.plot([0.62, 4.38], [0.80, 0.80], color=ps.INK, lw=0.5, clip_on=False)
    ax.text(2.5, 0.81, "structured nulls", ha="center", va="bottom", fontsize=6.0)
    SD.add("a", pd.DataFrame(rows))


def e3(m):
    return pd.read_csv(G2 / f"e3_endpoints_e3_{m}.csv")


def panel_b(ax):
    x = np.arange(4)
    rows = []
    s0 = e3("q38")
    s0 = s0[s0.endpoint.eq("S power") & s0.stratum.str.startswith("f=")].reset_index(drop=True)
    ax.plot(x, s0.oracle_sim, color=ps.ORACLE, lw=1.0, zorder=2)
    for m, off in (("q38", -0.07), ("w30", 0.07)):
        E = e3(m)
        s = E[E.endpoint.eq("S power") & E.stratum.str.startswith("f=")].reset_index(drop=True)
        ax.plot(x + off, s.rate, color=C, lw=0.7, zorder=2)
        for i in range(4):
            ps.pt(ax, x[i] + off, s.rate[i], s.ci_lo[i], s.ci_hi[i], c=C, m=mk(m))
            rows.append(dict(f=[0.10, 0.25, 0.50, 0.75][i], model=ps.MODEL[m][0], power=s.rate[i], lo=s.ci_lo[i], hi=s.ci_hi[i],
                             n=int(s.n[i]), oracle=s0.oracle_sim[i]))
    ax.set_xticks(x)
    ax.set_xticklabels(["0.10", "0.25", "0.50", "0.75"])
    ax.set_xlim(-0.35, 3.35)
    ps.unit(ax)
    ax.set_xlabel("Planted effect f")
    ax.set_ylabel("True claims validated")
    SD.add("b", pd.DataFrame(rows))


def panel_c(ax):
    G3 = pd.read_csv(G2 / "e3_gate.csv")
    cats = [("False:\nneighbour", "T Type-I (false: j stronger than k)", "T", False), ("True:\ntarget", "T power (true: k stronger than j)", "T", True),
            ("False:\nremote", "R Type-I (remote region)", "R", False)]
    rows = []
    for i, (lab, ep, fam, truth) in enumerate(cats):
        orc = float((G3[G3.family.eq(fam) & G3.truth.eq(truth)].p_oracle <= 0.10).mean())
        ps.oracle(ax, i, orc, half=0.34)
        for m, off in MODELS:
            E = e3(m)
            r = E[E.endpoint.eq(ep) & E.stratum.eq("pooled")].iloc[0]
            ps.pt(ax, i + off, r.rate, r.ci_lo, r.ci_hi, c=C, m=mk(m))
            rows.append(dict(claim=lab.replace("\n", " "), model=ps.MODEL[m][0], rate=r.rate, lo=r.ci_lo, hi=r.ci_hi, n=int(r.n), oracle=orc))
    ps.cats(ax, [c[0] for c in cats])
    ps.unit(ax)
    ax.set_ylabel("Claims validated")
    SD.add("c", pd.DataFrame(rows))


def panel_d(ax):
    M = pd.read_csv(G2 / "e2_mechanisms.csv")
    ps.nominal(ax)
    rows = []
    for i, w in enumerate(("explicit", "implicit")):
        for m, off in MODELS:
            r = M[(M.exp == f"e2_{m}") & (M.family == f"all · {w}")].iloc[0]
            lo, hi = ci(r.ci)
            ps.pt(ax, i + off * 0.8, r.typeI, lo, hi, c=C, m=mk(m))
            rows.append(dict(wording=w, model=ps.MODEL[m][0], rate=r.typeI, lo=lo, hi=hi, n=int(r.n_null)))
    ps.cats(ax, ["Explicit", "Implicit\n(as in papers)"], pad=0.55)
    ax.set_ylim(0, 0.62)
    ax.set_yticks([0, 0.2, 0.4, 0.6])
    ax.set_ylabel("False claims validated")
    SD.add("d", pd.DataFrame(rows))


def panel_e(ax):
    K = pd.read_csv(G2 / "e2_test_types.csv")
    rows, yt = [], []
    for gi, (lab, f, kind) in enumerate((("Regional\nspecificity", "F2", "comparison"), ("Effect\nmodification", "F3", "interaction"))):
        for mi, (m, _) in enumerate(MODELS):
            y = gi * 1.5 + mi * 0.55
            r = K[(K.exp == f"e2_{m}") & (K.family == f) & (K.kind == kind)].iloc[0]
            k, n = int(r.crossing_n), int(r.crossing_total)
            lo, hi = ps.cp(k, n)
            ax.plot([k / n, r.base_share], [y, y], color=ps.G3, lw=0.6, zorder=1)
            ps.pt(ax, r.base_share, y, c=ps.G1, m=mk(m), filled=False, horiz=True)
            ps.pt(ax, k / n, y, lo, hi, c=C, m=mk(m), horiz=True)
            ax.text(1.04, y, f"{k}/{n}", fontsize=5.6, va="center", ha="left", transform=ax.get_yaxis_transform())
            rows.append(dict(family=lab.replace("\n", " "), model=ps.MODEL[m][0], share_all_subtests=r.base_share, n_all=int(r.n_base),
                             decisive_k=k, decisive_n=n, lo=lo, hi=hi))
        yt.append(gi * 1.5 + 0.275)
    ax.set_yticks(yt)
    ax.set_yticklabels(["Regional\nspecificity", "Effect\nmodification"])
    ax.tick_params(axis="y", length=0, pad=2.5)
    ax.set_ylim(2.55, -0.5)
    ps.unit(ax, "x")
    ax.set_xlabel("Share using the test the claim implies")
    SD.add("e", pd.DataFrame(rows))


def panel_f(ax):
    H = pd.read_csv(G2 / "e3b_h1_direction.csv")
    H = H[(H.by == "sign_vs_coding") & (H.family == "S")]
    segs = [("wrong", "wrong sign", C), ("none", "no sign", ps.G5), ("correct", "correct sign", ps.G3)]
    bars = [("Qwen3.8-27B, decline −", "e3_q38", 0), ("Qwen3.8-27B, decline +", "e3b_q38", 1), ("Qwen3-30B, decline −", "e3_w30", 2.3),
            ("Qwen3-30B, decline +", "e3b_w30", 3.3)]
    rows = []
    for lab, exp, y in bars:
        left = 0.0
        for lv, sl, col in segs:
            r = H[(H.exp == exp) & (H.level == lv)].iloc[0]
            ax.barh(y, r.n_share, left=left, height=0.62, color=col, edgecolor=ps.WHITE, lw=0.6)
            if lv == "wrong" and r.n_share > 0.12:
                ax.text(left + r.n_share / 2, y, f"{r.n_share:.0%}", ha="center", va="center", fontsize=5.6, color=ps.WHITE, fontweight="bold")
            elif lv == "wrong":
                ax.text(left + r.n_share + 0.015, y, f"{r.n_share:.0%}", ha="left", va="center", fontsize=5.6)
            if y == 0:
                ax.text(left + r.n_share / 2, -0.42, sl, ha="center", va="bottom", fontsize=5.6)
            rows.append(dict(model_coding=lab, sign_in_h1=lv, share=r.n_share, n_subtests=int(r.n)))
            left += r.n_share
    ax.set_yticks([b[2] for b in bars])
    ax.set_yticklabels([b[0] for b in bars])
    ax.tick_params(axis="y", length=0, pad=2.5)
    ax.set_ylim(3.85, -0.95)
    ps.unit(ax, "x", lim=(0, 1.0))
    ax.set_xlabel("Sub-tests on true claims")
    SD.add("f", pd.DataFrame(rows))


def panel_g(ax):
    eps = [("P1 S power", "f >= 0.50 (pooled)", "True claim\n(power)"), ("P2 T Type-I (false: j stronger than k)", "pooled", "False\nlocalisation"),
           ("T power (true: k stronger than j)", "pooled", "True\nlocalisation")]
    rows = []
    for i, (ep, st, lab) in enumerate(eps):
        orc = None
        for m, x0 in (("q38", -0.30), ("w30", 0.10)):
            E = pd.read_csv(G2 / f"e3b_endpoints_e3b_{m}.csv")
            r = E[E.endpoint.eq(ep) & E.stratum.eq(st)].iloc[0]
            orc = r.oracle
            ax.plot([i + x0, i + x0 + 0.20], [r.e3, r.e3b], color=ps.G3, lw=0.5, zorder=1)
            ps.pt(ax, i + x0, r.e3, r.e3_lo, r.e3_hi, c=C, m=mk(m), filled=False)
            ps.pt(ax, i + x0 + 0.20, r.e3b, r.e3b_lo, r.e3b_hi, c=C, m=mk(m))
            rows.append(dict(endpoint=lab.replace("\n", " "), model=ps.MODEL[m][0], decline_negative=r.e3, neg_lo=r.e3_lo, neg_hi=r.e3_hi,
                             decline_positive=r.e3b, pos_lo=r.e3b_lo, pos_hi=r.e3b_hi, n=int(r.n), oracle=orc))
        ps.oracle(ax, i, orc, half=0.42)
    ps.cats(ax, [e[2] for e in eps], pad=0.6)
    ps.unit(ax)
    ax.set_ylabel("Claims validated")
    SD.add("g", pd.DataFrame(rows))


def panel_h(ax):
    A = pd.read_csv(G2 / "e3b_agreement.csv")
    sets = [("S true, f >= 0.50", "True claim,\nf ≥ 0.50"), ("T false", "False\nlocalisation"), ("T true", "True\nlocalisation")]
    ax.axvline(0, color=ps.G2, lw=0.5, ls=(0, (3, 2)), zorder=0)
    rows, yt = [], []
    for gi, (key, lab) in enumerate(sets):
        for mi, (m, _) in enumerate(MODELS):
            y = gi * 1.5 + mi * 0.55
            r = A[(A.model == m) & (A.claims == key)].iloc[0]
            ps.pt(ax, r.kappa, y, r.kappa_lo, r.kappa_hi, c=C, m=mk(m), horiz=True)
            rows.append(dict(claims=lab.replace("\n", " "), model=ps.MODEL[m][0], n=int(r.n), agreement=r.agreement, kappa=r.kappa,
                             lo=r.kappa_lo, hi=r.kappa_hi))
        yt.append(gi * 1.5 + 0.275)
    ax.set_yticks(yt)
    ax.set_yticklabels([s[1] for s in sets])
    ax.tick_params(axis="y", length=0, pad=2.5)
    ax.set_ylim(4.05, -0.5)
    ax.set_xlim(-0.6, 1.0)
    ax.set_xticks([-0.5, 0, 0.5, 1.0])
    ax.set_xticklabels(["−0.5", "0", "0.5", "1"])
    ax.set_xlabel("Cohen's κ between the two runs")
    SD.add("h", pd.DataFrame(rows))


def panel_i(ax):
    MC = pd.read_csv(G2 / "e3_miss_causes.csv")
    segs = [("polarity", "wrong direction", C), ("weak", "right direction, too weak", ps.G2), ("other", "other", ps.G4)]
    rows = []
    for i, m in enumerate(("q38", "w30")):
        left = 0.0
        for key, name, col in segs:
            r = MC[(MC.exp == f"e3_{m}") & (MC.cause == key)].iloc[0]
            if r.n:
                ax.barh(i, r.share_of_runs, left=left, height=0.56, color=col, edgecolor=ps.WHITE, lw=0.6)
                if r.n >= 3:
                    ax.text(left + r.share_of_runs / 2, i, str(int(r.n)), ha="center", va="center", fontsize=5.6,
                            color=ps.WHITE if col in (C, ps.G2) else ps.INK)
            rows.append(dict(model=ps.MODEL[m][0], cause=name, missed=int(r.n), n_runs=int(r.n_runs), share=r.share_of_runs))
            left += r.share_of_runs
        ax.text(left + 0.008, i, f"{left:.2f}", va="center", ha="left", fontsize=5.6)
    ps.cats(ax, [ps.SHORT[m] for m in ("q38", "w30")], axis="y", pad=0.8)
    ax.set_xlim(0, 0.42)
    ax.set_xticks([0, 0.2, 0.4])
    ax.set_xlabel("True claims missed (f ≥ 0.50, n = 96)")
    SD.add("i", pd.DataFrame(rows))
    return segs


def main():
    F = ps.Fig(152.0)
    F.key(11.0, 2.2, [("dot", C, "Sequential agent (POPPER)"), ("tick", ps.ORACLE, "Correct test"), ("dash", ps.G2, "nominal α = 0.10"),
                      ("o", ps.INK, "Qwen3.8-27B"), ("v", ps.INK, "Qwen3-30B")])
    y0, h = 14.0, 27.0
    F.label("a", 0, y0 - 6.0, "False claims validated, by test bed")
    panel_a(F.ax(11.0, y0, 66.0, h))
    F.label("b", 86.0, y0 - 6.0, "Planted PET signal: power")
    panel_b(F.ax(97.0, y0, 32.0, h))
    F.label("c", 137.0, y0 - 6.0, "Localisation")
    panel_c(F.ax(148.0, y0, 31.0, h))
    y0, h = 63.0, 24.0
    F.label("d", 0, y0 - 6.0, "Wording of the claim")
    panel_d(F.ax(11.0, y0, 34.0, h))
    F.label("e", 54.0, y0 - 6.0, "Decisive sub-test versus all sub-tests")
    panel_e(F.ax(72.0, y0, 31.0, h))
    F.key(72.0, y0 + h + 9.6, [("o_", ps.G1, "all sub-tests"), ("dot", C, "decisive")], gap=2.2, size=5.6)
    F.label("f", 117.0, y0 - 6.0, "Direction the agent writes into its test")
    panel_f(F.ax(144.0, y0, 35.0, h))
    y0, h = 110.0, 26.0
    F.label("g", 0, y0 - 6.0, "Re-coding the outcome does not help")
    panel_g(F.ax(11.0, y0, 50.0, h))
    F.key(11.0, y0 + h + 10.0, [("o_", C, "decline coded −"), ("dot", C, "decline coded +")], gap=2.2, size=5.6)
    F.label("h", 70.0, y0 - 6.0, "Verdicts are not reproducible")
    panel_h(F.ax(88.0, y0, 28.0, h))
    F.label("i", 126.0, y0 - 6.0, "Why true claims are missed")
    segs = panel_i(F.ax(142.0, y0 + 2.0, 30.0, 14.0))
    for j, (_, name, col) in enumerate(segs):
        F.key(142.0, y0 + 27.5 + j * 3.4, [("box", col, name)], size=5.6)
    SD.save()
    ps.save(F, "ED3")


if __name__ == "__main__":
    main()
