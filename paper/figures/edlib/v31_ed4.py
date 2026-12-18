#!/usr/bin/env python3
"""Extended Data Fig 4 | A one-shot code agent with the same model on the same runs, and its two follow-up arms.
Aggregates only:
  experiments/2_other_agents_and_models/one_shot_agent/results/GA_endpoints.csv    one-shot vs sequential agent, Qwen3.8-27B, 878 runs (ga_analyze.py, frozen)
  experiments/2_other_agents_and_models/one_shot_agent/results/GA_W_endpoints.csv  GA-W: the same with Qwen3-30B on its own 878 runs (ga_analyze_ext.py, frozen)
  experiments/2_other_agents_and_models/one_shot_agent/results/GA_R_summary.txt    GA-R: one-shot agent, Qwen3.8-27B, 144 re-coded-outcome runs (numbers parsed, not retyped)
  typed_falsification/results/fig2_endpoints.csv  same-verdict reference rows (endpoint 'P3 E3 vs E3b same verdict', model q38)
  experiments/2_other_agents_and_models/one_shot_agent/results/ga_q38_e{1,2,3}/<run>.json: n_tool_calls and n_llm_calls only (medians, IQR, counts per value)
GA-W and GA-R were prespecified (prespecified_GA.txt, amendment GA-B) before their runs.
-> ED4.pdf / .svg / .tiff / .png, source_data/ED4.xlsx"""
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import paperstyle as ps  # noqa: E402

ps.apply()
GA = ps.P3 / "experiments/2_other_agents_and_models/one_shot_agent/results"
FT = ps.P3 / "typed_falsification/results"
SD = ps.Source("ED4")
ROWS = [("Permutation null", None),
        ("False claims (Type-I)", "P-E1 permutation-null Type-I"),
        ("Structured null", None),
        ("Conditional independence", "P-E2 structured-null Type-I F1"),
        ("Regional specificity", "P-E2 structured-null Type-I F2"),
        ("Effect modification", "P-E2 structured-null Type-I F3"),
        ("Pooled (prespecified)", "P-E2 structured-null Type-I pooled"),
        ("Pooled, explicit wording", "E2 Type-I pooled | explicit"),
        ("Pooled, implicit wording", "E2 Type-I pooled | implicit"),
        ("True claims (power)", "E2 power (true claims)"),
        ("PET spike-in", None),
        ("False localisation (prespecified)", "P-T E3 false localisation"),
        ("True localisation", "E3 T power (true localisation)"),
        ("Remote region (false)", "E3 R Type-I (remote region)"),
        ("Power, f = 0.10", "E3 S power f = 0.10"),
        ("Power, f = 0.25", "E3 S power f = 0.25"),
        ("Power, f = 0.50", "E3 S power f = 0.50"),
        ("Power, f = 0.75", "E3 S power f = 0.75"),
        ("Power, f ≥ 0.50 (prespecified)", "P-S E3 power f >= 0.50")]
ROWS_W = [("Permutation-null Type-I", "P-E1 permutation-null Type-I"),
          ("Type-I, conditional independence", "P-E2 structured-null Type-I F1"),
          ("Type-I, regional specificity", "P-E2 structured-null Type-I F2"),
          ("Type-I, effect modification", "P-E2 structured-null Type-I F3"),
          ("Structured-null Type-I, pooled", "P-E2 structured-null Type-I pooled"),
          ("False localisation", "P-T E3 false localisation"),
          ("Power, f ≥ 0.50", "P-S E3 power f >= 0.50")]
FALSE_ROWS = [("Permutation null", "P-E1 permutation-null Type-I"), ("Conditional independence", "P-E2 structured-null Type-I F1"),
              ("Regional specificity", "P-E2 structured-null Type-I F2"), ("Effect modification", "P-E2 structured-null Type-I F3"),
              ("Structured null, pooled", "P-E2 structured-null Type-I pooled"), ("False localisation", "P-T E3 false localisation"),
              ("Remote region", "E3 R Type-I (remote region)")]


def yaxis(ax, labels, heads):
    n = len(labels)
    ax.set_ylim(n - 0.4, -0.6)
    ax.set_yticks(range(n))
    ax.set_yticklabels(labels)
    ax.tick_params(axis="y", length=0, pad=2.5)
    for i, t in enumerate(ax.get_yticklabels()):
        if i in heads:
            t.set_fontweight("bold")


def panel_pair(ax, bx, E, rows_def, marker, model, sheet):
    """Validated share (sequential, one-shot, oracle) and the paired difference, one row per endpoint."""
    labels = [r[0] for r in rows_def]
    heads = {i for i, r in enumerate(rows_def) if r[1] is None}
    rows = []
    bx.axvline(0, color=ps.G2, lw=0.5, zorder=0)
    for i, (lab, key) in enumerate(rows_def):
        if key is None:
            continue
        r = E.loc[key]
        kseq = int(round(r.popper * r.n))
        klo, khi = ps.cp(kseq, int(r.n))
        if not np.isnan(r.oracle):
            ps.oracle(ax, r.oracle, i, half=0.36, horiz=True)
        ps.pt(ax, r.popper, i - 0.15, klo, khi, c=ps.POPPER, m=marker, horiz=True, ms=3.2)
        ps.pt(ax, r.ga, i + 0.15, r.ga_lo, r.ga_hi, c=ps.ONESHOT, m=marker, horiz=True, ms=3.2)
        ps.pt(bx, r["diff"], i, r.diff_lo, r.diff_hi, c=ps.INK, m=marker, horiz=True, ms=3.0)
        bx.text(1.06, i, f"{int(r.n)}", va="center", ha="right", fontsize=5.6)
        rows.append(dict(model=model, endpoint=lab, n=int(r.n), oneshot_k=int(r.ga_k), oneshot=r.ga, oneshot_lo=r.ga_lo, oneshot_hi=r.ga_hi,
                         sequential_k=kseq, sequential=r.popper, sequential_lo=klo, sequential_hi=khi, oracle=r.oracle,
                         diff=r["diff"], diff_lo=r.diff_lo, diff_hi=r.diff_hi))
    yaxis(ax, labels, heads)
    ps.unit(ax, "x")
    ax.set_xlabel("Claims validated")
    bx.set_ylim(*ax.get_ylim())
    bx.set_yticks([])
    bx.set_xlim(-1.0, 1.08)
    bx.set_xticks([-1, -0.5, 0, 0.5])
    bx.set_xticklabels(["−1", "−0.5", "0", "0.5"])
    bx.set_xlabel("One-shot − sequential")
    bx.text(1.06, -0.75, "n", va="center", ha="right", fontsize=5.6, style="italic")
    SD.add(sheet, pd.DataFrame(rows))


def panel_c(ax, E):
    ps.nominal(ax, horiz=True)
    rows = []
    for i, (lab, key) in enumerate(FALSE_ROWS):
        r = E.loc[key]
        kp = int(round(r.ga_p_rule * r.n))
        plo, phi = ps.cp(kp, int(r.n))
        ax.plot([r.ga, r.ga_p_rule], [i, i], color=ps.G3, lw=0.5, zorder=1)
        ps.pt(ax, r.ga_p_rule, i, plo, phi, c=ps.ONESHOT, filled=False, horiz=True, ms=3.2)
        ps.pt(ax, r.ga, i, r.ga_lo, r.ga_hi, c=ps.ONESHOT, horiz=True, ms=3.2)
        rows.append(dict(false_claims=lab, n=int(r.n), stated_verdict=r.ga, verdict_lo=r.ga_lo, verdict_hi=r.ga_hi,
                         reported_p_below_010=r.ga_p_rule, p_rule_lo=plo, p_rule_hi=phi))
    ps.cats(ax, [r[0] for r in FALSE_ROWS], axis="y", pad=0.6)
    ax.set_xlim(-0.02, 0.75)
    ax.set_xticks([0, 0.25, 0.5, 0.75])
    ax.set_xticklabels(["0", "0.25", "0.5", "0.75"])
    ax.set_xlabel("False claims validated")
    SD.add("c", pd.DataFrame(rows))


def panel_d(ax):
    beds = [("ga_q38_e1", "Permutation null"), ("ga_q38_e2", "Structured null"), ("ga_q38_e3", "PET spike-in")]
    rows, hist = [], []
    for i, (e, lab) in enumerate(beds):
        tc, lc = [], []
        for f in glob.glob(str(GA / e / "*.json")):
            r = json.load(open(f))
            tc.append(r["n_tool_calls"])
            lc.append(r["n_llm_calls"])
        tc, lc = np.array(tc), np.array(lc)
        for v, dy, filled, nm in ((tc, -0.14, True, "python tool calls"), (lc, 0.14, False, "LLM calls")):
            q1, med, q3 = np.percentile(v, [25, 50, 75])
            ps.pt(ax, med, i + dy, q1, q3, c=ps.ONESHOT, filled=filled, horiz=True, ms=3.4)
            rows.append(dict(test_bed=lab, metric=nm, runs=len(v), median=med, q1=q1, q3=q3, max=int(v.max())))
        for k, c in enumerate(np.bincount(tc)):
            hist.append(dict(test_bed=lab, python_tool_calls=k, runs=int(c)))
    ps.cats(ax, [b[1] for b in beds], axis="y", pad=0.6)
    ax.set_xlim(0, 8)
    ax.set_xticks([0, 2, 4, 6, 8])
    ax.set_xlabel("Calls per run (median, IQR)")
    SD.add("d", pd.DataFrame(rows))
    SD.add("d_counts", pd.DataFrame(hist))


def parse_gar():
    """GA-R numbers from the frozen analysis output (parsed; CIs recomputed and checked against the file)."""
    txt = (GA / "GA_R_summary.txt").read_text()
    m = re.search(r"same verdict E3 vs E3b: (\d+)/(\d+) = ([\d.]+) \[([\d.]+), ([\d.]+)\]", txt)
    k, n = int(m.group(1)), int(m.group(2))
    lo, hi = ps.cp(k, n)
    assert abs(lo - float(m.group(4))) < 2e-3 and abs(hi - float(m.group(5))) < 2e-3, "GA-R CI mismatch"
    same = dict(k=k, n=n, rate=k / n, lo=lo, hi=hi)
    other = [dict(endpoint=a.strip(), oneshot_k=int(b), n=int(c), oneshot=int(b) / int(c), oneshot_lo=float(d), oneshot_hi=float(e), sequential=float(f))
             for a, b, c, d, e, f in re.findall(r"^(E3b .+?)\s+GA (\d+)/(\d+) = [\d.]+ \[([\d.]+), ([\d.]+)\] \| POPPER ([\d.]+)", txt, re.M)]
    reading = re.search(r"READING GA-R[^:]*: (.+)", txt)
    return same, other, reading.group(1).strip() if reading else ""


def panel_f(ax):
    same, other, reading = parse_gar()
    E = pd.read_csv(FT / "fig2_endpoints.csv")
    q = E[(E.model == "q38") & (E.arm == "A1") & (E.scale == "p<0.10") & (E.endpoint == "P3 E3 vs E3b same verdict")].set_index("stratum")
    items = [("Sequential", ps.POPPER, dict(k=int(q.loc["POPPER"].k), n=int(q.loc["POPPER"].n), rate=q.loc["POPPER"].rate,
                                            lo=q.loc["POPPER"].ci_lo, hi=q.loc["POPPER"].ci_hi)),
             ("One-shot", ps.ONESHOT, same),
             ("Typed", ps.TYPED, dict(k=int(q.loc["typed"].k), n=int(q.loc["typed"].n), rate=q.loc["typed"].rate,
                                      lo=q.loc["typed"].ci_lo, hi=q.loc["typed"].ci_hi))]
    rows = []
    for i, (lab, c, v) in enumerate(items):
        ps.pt(ax, v["rate"], i, v["lo"], v["hi"], c=c, horiz=True, ms=3.6)
        ax.text(v["lo"] - 0.035, i, f"{v['k']}/{v['n']}", va="center", ha="right", fontsize=5.6)
        rows.append(dict(method=lab, model="Qwen3.8-27B", same_verdict_k=v["k"], n_run_pairs=v["n"], share=v["rate"], lo=v["lo"], hi=v["hi"]))
    ps.cats(ax, [it[0] for it in items], axis="y", pad=0.65)
    ps.unit(ax, "x")
    ax.set_xlabel("Run pairs, same verdict")
    SD.add("f", pd.DataFrame(rows))
    o = pd.DataFrame(other)
    o["prespecified_reading"] = reading
    SD.add("f_recoded_runs", o)


def main():
    E = pd.read_csv(GA / "GA_endpoints.csv").set_index("endpoint")
    W = pd.read_csv(GA / "GA_W_endpoints.csv").set_index("endpoint")
    F = ps.Fig(156.0)
    F.label("a", 0, 0.5, "All prespecified endpoints, 878 identical runs (Qwen3.8-27B)")
    F.key(41.0, 7.4, [("dot", ps.POPPER, "Sequential agent (POPPER)"), ("dot", ps.ONESHOT, "One-shot agent"), ("tick", ps.ORACLE, "Correct test")])
    ax = F.ax(41.0, 12.0, 42.0, 84.0)
    F.label("b", 87.0, 0.5, "Paired difference")
    bx = F.ax(89.0, 12.0, 27.0, 84.0)
    panel_pair(ax, bx, E, ROWS, "o", "Qwen3.8-27B", "a_b")
    F.label("c", 122.0, 0.5, "The verdict step checks direction")
    F.key(124.0, 7.4, [("o_", ps.ONESHOT, "reported p < 0.10"), ("dot", ps.ONESHOT, "stated verdict")], size=5.6, gap=2.2)
    panel_c(F.ax(152.0, 12.0, 26.0, 40.0), E)
    F.label("d", 122.0, 62.0, "Cost of a run")
    F.key(124.0, 68.4, [("dot", ps.ONESHOT, "python tool calls"), ("o_", ps.ONESHOT, "LLM calls")], size=5.6, gap=2.2)
    panel_d(F.ax(152.0, 73.0, 26.0, 20.0))
    y0 = 115.0
    F.label("e", 0, y0 - 7.0, "A weaker model (Qwen3-30B) on its own 878 runs: validated share and paired difference")
    panel_pair(F.ax(41.0, y0, 42.0, 30.0), F.ax(89.0, y0, 27.0, 30.0), W, ROWS_W, "v", "Qwen3-30B", "e")
    F.label("f", 122.0, y0 - 7.0, "Same verdict after re-coding the outcome")
    panel_f(F.ax(152.0, y0, 26.0, 16.0))
    SD.save()
    ps.save(F, "ED4")


if __name__ == "__main__":
    main()
