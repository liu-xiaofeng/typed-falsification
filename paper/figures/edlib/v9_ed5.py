#!/usr/bin/env python3
"""Extended Data Fig. 5 (v5) | Frontier models: Alzheimer's synthetic replicas and real health-survey data.

All sources are aggregates of agent verdicts or test decisions:
- a-d, Alzheimer's imaging: experiments/1_sequential_agent/frontier_models/results (FX_P_multi.csv, FX_P_mechanism.csv, e2syn_gate_precise.csv, e3syn_gate.csv,
  FX_T_fig2*.txt), via edlib/v31_ed6.py (former Extended Data Fig. 6). Panel c re-draws the 'no executed code' row only.
- e-g, health survey (NHANES public data; prespecified NH-FX): experiments/1_sequential_agent/health_survey/fx/results_prespecified/NH_FX_summary_endpoints.csv and
  NH_FX_summary.txt (code-execution lines), experiments/1_sequential_agent/health_survey/typed/results/typing_A1_<model>.csv (typing outcome counts only).
  Read at run time, because the frozen analysis is re-run after the last re-runs.

Model labels: Gemini 4, Claude 5.5, GPT 6 (family names; run keys through paperstyle.RK).
Output: ED5.pdf / .svg / .tiff / .png and source_data/ED5.xlsx."""
import re

import numpy as np
import pandas as pd

import edstyle as es

ps = es.ps
SD = ps.Source("ED5")
OLD = es.old("v31_ed6", SD, {"e": "d"})
P3 = es.P3
FX = P3 / "experiments/1_sequential_agent/frontier_models/results"
NHK = [("q38", "q38"), (ps.RK["gemini_nh"], "gemini"), (ps.RK["claude_nh"], "claude"), (ps.RK["gpt_nh"], "gpt")]


def panel_c(F, x0, y0):
    T = pd.read_csv(FX / "FX_P_mechanism.csv")
    tasks = [("nullsyn", "Shuffled data"), ("e2syn", "Realistic false\nclaims"), ("e3syn", "PET spike-in")]
    rows = []
    for j, (task, tlab) in enumerate(tasks):
        ax = F.ax(x0 + j * 27.0, y0, 16.0, 20.0)
        for i, (k, m) in enumerate(OLD.FXM):
            r = T[(T.model == m) & (T.task == task)].iloc[0]
            kk, nn = int(r.val_noexec), int(r.validated)
            if nn:
                ax.barh(i, r.noexec_rate, height=0.56, color=ps.POPPER, lw=0)
                ax.plot([r.noexec_lo, r.noexec_hi], [i, i], color=ps.INK, lw=0.6)
            ax.text((r.noexec_hi if nn else 0.0) + 0.04, i, f"{kk}/{nn}", va="center", ha="left", fontsize=5.4)
            rows.append(dict(task=tlab.replace("\n", " "), model=ps.MODEL[k][0], supports=nn, without_executed_code=kk,
                             share=r.noexec_rate if nn else np.nan))
        ps.unit(ax, "x", lim=(0, 1.0))
        ax.set_xlabel(tlab, fontsize=5.6, linespacing=1.0)
        if j == 0:
            ps.cats(ax, [ps.SHORT[k] for k, _ in OLD.FXM], axis="y", pad=0.6)
        else:
            ax.set_ylim(len(OLD.FXM) - 0.4, -0.6)
            ax.set_yticks([])
    SD.add("c", pd.DataFrame(rows))


NH_EPS = [("perm", "Shuffled data"), ("F1", "Cond. independence"), ("F2", "Regional specificity"), ("F3", "Effect modification"),
          ("pooled", "Realistic false claims, pooled"), ("false_loc", "False localisation"), ("S50", "Planted signals, f ≥ 0.50 (true)")]


def panel_e(ax):
    ps.nominal(ax, horiz=True)
    rows = []
    for i, (ep, elab) in enumerate(NH_EPS):
        orc = None
        for j, (key, fam) in enumerate(NHK):
            r = es.nh(key, ep, "seq")
            orc = r["oracle"]
            ps.pt(ax, r["p"], i + (j - 1.5) * 0.19, r["lo"], r["hi"], c=ps.POPPER, m=es.mk(fam), horiz=True, ms=3.0, lw=0.7,
                  filled=(key != "q38"))
            rows.append(dict(endpoint=elab, model=es.lab(fam), run_key=key, k=r["k"], n=r["n"], sequential=r["p"], lo=r["lo"], hi=r["hi"],
                             oracle=r["oracle"]))
        ps.oracle(ax, orc, i, half=0.42, horiz=True)
    ps.cats(ax, [e[1] for e in NH_EPS], axis="y", pad=0.65, fontsize=5.6)
    ps.unit(ax, "x")
    ax.set_xlabel("Claims supported (sequential agent)")
    SD.add("e", pd.DataFrame(rows))


def nocode():
    ps.nh_check()
    t = (ps.NH_PRE / "NH_FX_summary.txt").read_text()          # 2026-12-02: prespecified rule (agent errors = not supported)
    out = {}
    for key in (ps.RK["gemini_nh"], ps.RK["claude_nh"], ps.RK["gpt_nh"]):
        blk = t.split(f"== {key}:")[1].split("\n== ")[0]
        for g, lab in (("structured nulls", "Realistic false\nclaims"), ("false localisation", "False\nlocalisation"),
                       ("permutation nulls", "Shuffled data"), ("S true", "Planted signals\n(true)")):
            m = re.search(rf"{g}[^\n]*?runs (\d+); validated (\d+); validated WITHOUT executed code (\d+)", blk)
            out[(key, lab)] = tuple(int(x) for x in m.groups())
    return out


def panel_f(F, x0, y0):
    V = nocode()
    tasks = ["Shuffled data", "Realistic false\nclaims", "False\nlocalisation", "Planted signals\n(true)"]
    rows = []
    for j, tl in enumerate(tasks):
        ax = F.ax(x0 + j * 17.0, y0, 9.0, 15.0)
        for i, (key, fam) in enumerate(NHK[1:]):
            n, v, nc = V[(key, tl)]
            hi = 0.0
            if v:
                lo, hi = ps.cp(nc, v)
                ax.barh(i, nc / v, height=0.56, color=ps.POPPER, lw=0)
                ax.plot([lo, hi], [i, i], color=ps.INK, lw=0.6)
            ax.text(hi + 0.05, i, f"{nc}/{v}", va="center", ha="left", fontsize=5.2, clip_on=False)
            rows.append(dict(task=tl.replace("\n", " "), model=es.lab(fam), runs=n, supports=v, without_executed_code=nc,
                             share=nc / v if v else np.nan))
        ps.unit(ax, "x", ticks=(0, 1.0), lim=(0, 1.0))
        ax.set_xlabel(tl, fontsize=5.4, linespacing=1.0)
        if j == 0:
            ps.cats(ax, [es.lab(f) for _, f in NHK[1:]], axis="y", pad=0.6, fontsize=5.6)
        else:
            ax.set_ylim(2.6, -0.6)
            ax.set_yticks([])
    SD.add("f", pd.DataFrame(rows))


def panel_g(ax):
    keys = [("q38", "q38"), ("gemma4", "gemma4"), ("glimmer", "glimmer"), (ps.RK["gemini_nh"], "gemini"), (ps.RK["claude_nh"], "claude"), (ps.RK["gpt_nh"], "gpt")]
    segs = [("exact", "record correct", ps.OK_C), ("adjust_superset", "correct, extra covariates", ps.PART_C),      # v12
            ("wrong", "record wrong", ps.POPPER), ("untypable", "declined to type", ps.RESID)]     # v11 (R2): wrong = red, declined = residual
    rows = []
    for i, (key, fam) in enumerate(keys):
        t = pd.read_csv(P3 / f"experiments/1_sequential_agent/health_survey/typed/results/typing_A1_{key}.csv", usecols=["verdict"])
        c = t.verdict.value_counts()
        n = len(t)
        left = 0.0
        for v, name, col in segs:
            x = int(c.get(v, 0))
            if x:
                ax.barh(i, x / n, left=left, height=0.6, color=col, edgecolor=ps.WHITE, lw=0.4)
                if v == "untypable" and x >= 15:
                    ax.text(left + x / n / 2, i, str(x), ha="center", va="center", fontsize=5.2)
            rows.append(dict(model=es.lab(fam), outcome=name, units=x, of=n))
            left += x / n
    ps.cats(ax, [es.lab(f) for _, f in keys], axis="y", pad=0.6, fontsize=5.6)
    ax.set_xlim(0, 1.0)
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_xticklabels(["0", "0.5", "1"])
    ax.set_xlabel("Typed units (388 per model)")
    SD.add("g", pd.DataFrame(rows))
    return segs


def main():
    P = pd.read_csv(FX / "FX_P_multi.csv")
    F = ps.Fig(222.0)
    F.strip(0, 0.2, "Alzheimer's imaging: synthetic replicas of the benchmark runs (individual-level data stay with the local model)")
    mkk = [(ps.MODEL[k][1], ps.INK, ps.MODEL[k][0]) for k, _ in OLD.FXM]
    F.label("a", 0, 6.0, "On synthetic replicas, frontier models fail in different ways")
    F.key(4.0, 12.6, mkk + [("tick", ps.ORACLE, "Correct test"), ("dash", ps.G2, "α = 0.10")], size=5.6, gap=2.0)
    ax = F.ax(34.0, 17.0, 50.0, 42.0)
    OLD.panel_a(ax, P, OLD.oracles())
    ax.set_xlabel("Claims supported")
    F.label("b", 98.0, 6.0, "Bridge: Qwen3.8-27B on real data versus synthetic replicas")
    F.key(102.0, 12.6, [("o_", ps.POPPER, "real cohort data"), ("dot", ps.POPPER, "synthetic replica")], size=5.6, gap=2.2)
    ax = F.ax(102.0, 17.0, 48.0, 42.0)
    OLD.panel_b(ax, P)
    ax.set_xlabel("Claims supported")
    F.text(34.0, 67.0, "* descriptive only: the synthetic-versus-real bridge failed for this family (prespecified rule).", fontsize=5.4)
    F.label("c", 0, 74.0, "Supports issued with no executed code")
    panel_c(F, 17.0, 81.0)
    F.label("d", 98.0, 74.0, "Typed claims with frontier models match the correct test")
    F.key(102.0, 80.4, [(ps.MODEL[k][1], ps.TYPED, ps.MODEL[k][0]) for k in (ps.RK["gemini"], "claude", "gpt")] + [("tick", ps.ORACLE, "Correct test")],
          size=5.6, gap=2.0)
    ax = F.ax(143.0, 85.0, 33.0, 46.0)
    OLD.panel_e(ax)
    ax.set_xlabel("Claims supported (typed, P < 0.10)")
    y = 140.0
    F.strip(0, y - 0.6, "Health survey (NHANES public data): all three approaches run with each frontier model")
    F.label("e", 0, y + 5.5, "Sequential agent, by endpoint")
    F.key(4.0, y + 12.0, [("o_", ps.POPPER, "Qwen3.8-27B (reference)")] + [(es.mk(f), ps.POPPER, es.lab(f)) for _, f in NHK[1:]]
          + [("tick", ps.ORACLE, "correct test")], size=5.6, gap=2.0)
    panel_e(F.ax(42.0, y + 16.5, 44.0, 34.0))
    F.label("f", 98.0, y + 5.5, "Supports with no executed code")
    panel_f(F, 111.0, y + 12.0)
    F.label("g", 98.0, y + 41.0, "Typed records against the gold record (388 units per model)")
    segs = panel_g(F.ax(124.0, y + 48.0, 44.0, 19.0))
    F.key(98.0, y + 77.0, [("box", c, nm) for _, nm, c in segs[:2]], size=5.4, gap=2.0)
    F.key(98.0, y + 81.0, [("box", c, nm) for _, nm, c in segs[2:]], size=5.4, gap=2.0)
    SD.save()
    ps.save(F, "ED5")


if __name__ == "__main__":
    main()
