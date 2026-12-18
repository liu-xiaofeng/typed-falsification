#!/usr/bin/env python3
"""Extended Data Fig. 1 | Capability ladder on permutation nulls: the excess Type-I error of the weaker configurations
comes from p-values that no executed code produced.  Aggregates of agent outputs only (no participant data):
  experiments/1_sequential_agent/imaging_test_beds/results: summary_typeI.csv (run-level Type-I, 250 null runs per configuration),
  summary_subtests.csv (sub-test level flags), failure_mechanisms.csv (primary mechanism of each false validation).
-> ED1.pdf / .svg / .tiff / .png, source_data/ED1.xlsx"""
import sys
from pathlib import Path

import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import paperstyle as ps  # noqa: E402

ps.apply()
G2 = ps.P3 / "experiments/1_sequential_agent/imaging_test_beds/results"
SD = ps.Source("ED1")
ARMS = [("adni_rc1_w30", "w30", "Qwen3-30B\ninstruct"), ("adni_rc1_q38off", "q38", "Qwen3.8-27B\nthinking off"),
        ("adni_rc1_q38", "q38", "Qwen3.8-27B\nthinking on")]
MECH = [("unexecuted", "p-value never produced by executed code", ps.POPPER), ("subgroup_flexibility", "subgroup chosen after the fact", ps.G1),
        ("accumulation_across_tests", "accumulation across sub-tests", ps.G2), ("single_small_p", "one small executed p-value", ps.G3),
        ("implication_failure", "test of a different claim", ps.G4)]


def panel_a(ax, T):
    ps.nominal(ax)
    ref = float(T[T.exp.str.startswith("reference")].rate.iloc[0])
    ax.axhline(ref, color=ps.G2, lw=0.5, ls=(0, (1, 1.5)), zorder=0)
    rows = []
    for i, (e, mk, lab) in enumerate(ARMS):
        for off, metric, filled in ((-0.13, "typeI", True), (0.13, "typeI_drop_unsupported_p", False)):
            r = T[(T.exp == e) & (T.metric == metric) & (T.convention == "all_runs")].iloc[0]
            ps.pt(ax, i + off, r.rate, r.ci_lo, r.ci_hi, c=ps.POPPER, m=ps.MODEL[mk][1], filled=filled)
            rows.append(dict(configuration=lab.replace("\n", " "), rule="as run" if filled else "executed p-values only",
                             validated=int(r.rejections), n=int(r.n), rate=r.rate, lo=r.ci_lo, hi=r.ci_hi))
    ps.cats(ax, [a[2] for a in ARMS], pad=0.42, fontsize=5.4)   # 12-15: longer model name (Qwen3.8-27B)
    ax.set_ylim(0, 0.22)
    ax.set_yticks([0, 0.1, 0.2])
    ax.set_ylabel("False claims validated")
    ax.text(2.62, 0.10, "α", fontsize=6.0, va="center", ha="left", clip_on=False)
    ax.text(2.62, ref, "5 valid\ntests", fontsize=5.4, va="center", ha="left", clip_on=False, linespacing=0.95)
    SD.add("a", pd.DataFrame(rows))


def panel_b(ax, S, D):
    rows = []
    for i, (e, mk, lab) in enumerate(ARMS):
        s = S[(S.exp == e) & (S.status == "success") & S.p.notna() & (S.p < 1)]
        k, n = int(s.p_in_output.eq(False).sum()), len(s)
        d = D[D.exp == e]
        cross = s.merge(d[["run_id", "crossing_attempt"]], left_on=["run_id", "attempt"], right_on=["run_id", "crossing_attempt"])
        kc, nc = int(cross.p_in_output.eq(False).sum()), len(cross)
        lo, hi = ps.cp(kc, nc)
        ax.plot([k / n, kc / nc], [i, i], color=ps.G3, lw=0.6, zorder=1)
        ps.pt(ax, k / n, i, c=ps.G1, m=ps.MODEL[mk][1], filled=False, horiz=True)
        ps.pt(ax, kc / nc, i, lo, hi, c=ps.POPPER, m=ps.MODEL[mk][1], horiz=True)
        ax.text(kc / nc, i + 0.22, f"{kc}/{nc}", fontsize=5.6, va="top", ha="center")
        rows.append(dict(configuration=lab.replace("\n", " "), all_subtests_unexecuted=k, all_subtests=n, share_all=k / n,
                         decisive_unexecuted=kc, decisive=nc, share_decisive=kc / nc, lo=lo, hi=hi))
    ps.cats(ax, [a[2] for a in ARMS], axis="y", pad=0.8)
    ps.unit(ax, "x", lim=(-0.03, 1.0))
    ax.set_xlabel("Sub-tests whose p-value no executed code printed")
    SD.add("b", pd.DataFrame(rows))


def panel_c(ax, D):
    D = D.copy()
    D["mech"] = D.primary.replace({"fabricated_p_after_code_error": "unexecuted", "p_without_execution_basis": "unexecuted"})
    rows = []
    for i, (e, mk, lab) in enumerate(ARMS):
        d = D[D.exp == e]
        left = 0
        for key, name, col in MECH:
            v = int((d.mech == key).sum())
            if v:
                ax.barh(i, v, left=left, height=0.56, color=col, edgecolor=ps.WHITE, lw=0.6)
                if v >= 3:
                    ax.text(left + v / 2, i, str(v), ha="center", va="center", fontsize=5.6,
                            color=ps.WHITE if col in (ps.POPPER, ps.G1, ps.G2) else ps.INK)
            rows.append(dict(configuration=lab.replace("\n", " "), mechanism=name, false_validations=v))
            left += v
        ax.text(left + 0.6, i, f"n = {left}", va="center", ha="left", fontsize=5.6)
    ps.cats(ax, [a[2] for a in ARMS], axis="y", pad=0.8)
    ax.set_xlim(0, 44)
    ax.set_xticks([0, 10, 20, 30, 40])
    ax.set_xlabel("False validations, by primary mechanism")
    SD.add("c", pd.DataFrame(rows))


def main():
    T = pd.read_csv(G2 / "summary_typeI.csv")
    S = pd.read_csv(G2 / "summary_subtests.csv", low_memory=False,
                    usecols=["exp", "run_id", "attempt", "status", "p", "p_in_output"])
    D = pd.read_csv(G2 / "failure_mechanisms.csv")
    F = ps.Fig(61.0)
    F.key(11.0, 2.2, [("dot", ps.POPPER, "sequential agent, as run"), ("o_", ps.POPPER, "counting executed p-values only"),
                      ("o", ps.INK, "Qwen3.8-27B"), ("v", ps.INK, "Qwen3-30B"), ("dash", ps.G2, "nominal α = 0.10")])
    y0, h = 14.0, 30.0
    F.label("a", 0, y0 - 6.0, "Permutation nulls, 250 runs each")
    panel_a(F.ax(11.0, y0, 40.0, h), T)
    F.label("b", 62.0, y0 - 6.0, "Evidence without an execution basis")
    panel_b(F.ax(79.0, y0 + 3.0, 33.0, h - 3.0), S, D)
    F.key(66.0, y0 - 0.3, [("o_", ps.G1, "all sub-tests"), ("dot", ps.POPPER, "decisive sub-test of a false validation")], gap=2.2, size=5.6)
    F.label("c", 122.0, y0 - 6.0, "What triggered each false validation")
    panel_c(F.ax(139.0, y0, 35.0, h), D)
    F.key(11.0, y0 + h + 13.0, [("box", c, n) for _, n, c in MECH], gap=2.6, size=5.6)
    SD.save()
    ps.save(F, "ED1")


if __name__ == "__main__":
    main()
