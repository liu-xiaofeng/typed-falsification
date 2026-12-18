#!/usr/bin/env python3
"""Extended Data Fig. 3 (v5) | Open models under the sequential agent, and permutation-null configurations.

All sources are aggregates of agent verdicts:
- Panels a-c: experiments/1_sequential_agent/imaging_test_beds/results (summary_typeI.csv, summary_subtests.csv, failure_mechanisms.csv), via
  edlib/v31_ed1.py (former Extended Data Fig. 1).
- Panel d, Alzheimer's imaging: experiments/2_other_agents_and_models/one_shot_agent/results/GA_endpoints.csv and GA_W_endpoints.csv (column 'popper'), and
  experiments/2_other_agents_and_models/open_models/results/OM_<model>_pp_endpoints.csv (Gemma 4, HuatuoGPT-3, Muse Glimmer, MedGemma 1.5).
- Panel d, other fields: experiments/1_sequential_agent/social_science_and_genetics/results/XD_endpoints_*.csv and experiments/1_sequential_agent/health_survey/fx/results_prespecified/NH_FX_summary_endpoints.csv.
- Agent errors: gng2 summary_runs.csv (error or timeout flags) and the frozen summary texts of experiments/2_other_agents_and_models/open_models, experiments/1_sequential_agent/social_science_and_genetics and experiments/1_sequential_agent/health_survey.
- Panels e-f: experiments/2_other_agents_and_models/open_models pp endpoints (power by f) and gng2 e2_test_types.csv via edlib/v31_ed3.py (panel e there).

Output: ED3.pdf / .svg / .tiff / .png and source_data/ED3.xlsx."""
import re

import pandas as pd

import edstyle as es

ps = es.ps
SD = ps.Source("ED3")
OLD1 = es.old("v31_ed1", SD, {})
OLD3 = es.old("v31_ed3", SD, {})
P3 = es.P3
# 12-06: the four OM-MG2 models added to Alzheimer's imaging (their sequential agent ran there only)
ROWS = [("ad", ["q38", "w30", "gemma4", "huatuo3", "glimmer", "medgemma15", "g4_26b", "mg2_26b", "q4_35b", "g4_e4b", "mg2_e4b"]), ("soc", ["q38", "gemma4", "glimmer"]),
        ("gen", ["q38", "gemma4", "glimmer"]), ("nh", ["q38", "gemma4", "glimmer"])]


def errors(fld, key):
    """(sequential runs that ended in an agent error or without a verdict, runs)."""
    if fld == "ad" and key in ("q38", "w30"):
        d = pd.read_csv(P3 / "experiments/1_sequential_agent/imaging_test_beds/results/summary_runs.csv", low_memory=False,
                        usecols=["exp", "error", "timeout"])
        s = d[d.exp.isin([f"e2_{key}", f"e3_{key}", f"adni_rc1_{key}"])]
        return int((s.error.fillna(False).astype(bool) | s.timeout.fillna(False).astype(bool)).sum()), len(s)
    if fld == "ad":
        t = (P3 / f"experiments/2_other_agents_and_models/open_models/results/OM_{key}_pp_summary.txt").read_text()
        return int(re.search(r"with an error / no verdict: (\d+)", t).group(1)), int(re.search(r"runs: (\d+)/", t).group(1))
    if fld == "nh":
        return es.nh_errors(key)
    t = (P3 / f"experiments/1_sequential_agent/social_science_and_genetics/results/XD_{key}_summary.txt").read_text()
    blk = t.split(f"== {fld}:")[1]
    n = int(re.search(r"runs (\d+);", blk).group(1))
    return int(re.search(r"sequential: runs with an agent error (\d+)", blk).group(1)), n


def panel_d(F, x0, y0, rowh, pitch=27.0, cw=23.0, ew=17.0):
    eps = [("perm", "Shuffled data"), ("pooled", "Realistic false\nclaims"), ("false_loc", "False\nlocalisation"),
           ("S50", "Planted signals,\nf ≥ 0.50 (true)")]
    ylab, ypos, y = [], [], 0.0
    heads = []
    for fld, keys in ROWS:
        heads.append((y, es.FIELD[fld]))
        y += 1.0
        for k in keys:
            ylab.append((y, fld, k))
            y += 1.0
        y += 0.25
    n = y
    h = rowh * n
    rows = []
    axes = []
    for j, (ep, title) in enumerate(eps):
        ax = F.ax(x0 + j * pitch, y0, cw, h)
        axes.append(ax)
        if ep in ("perm", "pooled"):
            ps.nominal(ax, horiz=True)
        for yy, fld, k in ylab:
            r = es.get(fld, k, ep, "seq")
            if r is None:
                continue
            if r["oracle"] == r["oracle"]:
                ps.oracle(ax, r["oracle"], yy, half=0.36, horiz=True)
            ps.pt(ax, r["p"], yy, r["lo"], r["hi"], c=ps.POPPER, m=es.mk(k), horiz=True, ms=es.ms(k), lw=0.7,
                  bar=ps.KIND[{"perm": "shuffled", "pooled": "realistic"}.get(ep, "planted")])     # v12: bar fill = kind
            rows.append(dict(field=es.FIELD[fld], model=es.lab(k), endpoint=title.replace("\n", " "), k=r["k"], n=r["n"], sequential=r["p"], lo=r["lo"],
                             hi=r["hi"], oracle=r["oracle"]))
        ax.set_ylim(n - 0.4, -0.7)
        ax.set_yticks([])
        ps.unit(ax, "x")
        ax.set_xlabel(title, fontsize=5.8, linespacing=1.0)
        for yy, hl in heads:
            ax.axhline(yy + 0.45, color=ps.G4, lw=0.4, zorder=0)
    a0 = axes[0]
    for yy, fld, k in ylab:
        a0.text(-0.08, yy, es.lab(k), transform=a0.get_yaxis_transform(), ha="right", va="center", fontsize=5.6)
    for yy, hl in heads:
        a0.text(-0.08, yy, hl, transform=a0.get_yaxis_transform(), ha="right", va="center", fontsize=5.8, fontweight="bold")
    # agent errors
    ax = F.ax(x0 + 4 * pitch, y0, ew, h)
    rr = []
    for yy, fld, k in ylab:
        e, nn = errors(fld, k)
        lo, hi = ps.cp(e, nn)
        ax.barh(yy, e / nn, height=0.62, color=ps.tint(ps.POPPER, 0.35) if e / nn < 0.25 else ps.POPPER, lw=0)
        ax.text(max(e / nn, 0.25) + 0.04, yy, f"{e}/{nn}", va="center", ha="left", fontsize=5.2)   # v9: clear of the 0.25 line
        rr.append(dict(field=es.FIELD[fld], model=es.lab(k), runs_with_agent_error=e, runs=nn, share=e / nn, lo=lo, hi=hi))
    ax.axvline(0.25, color=ps.G2, lw=0.5, ls=(0, (3, 2)))
    ax.set_ylim(n - 0.4, -0.7)
    ax.set_yticks([])
    ax.set_xlim(0, 1.45)
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_xticklabels(["0", "0.5", "1"])
    ax.set_xlabel("Runs ending in\nan agent error", fontsize=5.8, linespacing=1.0)
    for yy, hl in heads:
        ax.axhline(yy + 0.45, color=ps.G4, lw=0.4, zorder=0)
    band, last, i = [], None, 0                      # alternate-row bands restart in every field (figure system v6)
    for yy, fld, k in ylab:
        i = 0 if fld != last else i + 1
        last = fld
        if i % 2 == 0:
            band.append(yy)
    for a in axes + [ax]:
        ps.zebra(a, rows=band, alternate=False)
    SD.add("d", pd.DataFrame(rows))
    SD.add("d_errors", pd.DataFrame(rr))
    return h


def main():
    F = ps.Fig(190.0)
    # a-c: permutation-null configurations (former ED1), unchanged layout
    F.key(11.0, 2.2, [("dot", ps.POPPER, "sequential agent, as run"), ("o_", ps.POPPER, "counting executed p-values only"),
                      ("o", ps.INK, "Qwen3.8-27B"), ("v", ps.INK, "Qwen3-30B"), ("dash", ps.G2, "nominal α = 0.10")])
    T = pd.read_csv(P3 / "experiments/1_sequential_agent/imaging_test_beds/results/summary_typeI.csv")
    S = pd.read_csv(P3 / "experiments/1_sequential_agent/imaging_test_beds/results/summary_subtests.csv", low_memory=False,
                    usecols=["exp", "run_id", "attempt", "status", "p", "p_in_output"])
    D = pd.read_csv(P3 / "experiments/1_sequential_agent/imaging_test_beds/results/failure_mechanisms.csv")
    y0, h = 14.0, 28.0
    F.label("a", 0, y0 - 6.0, "Shuffled data (AD), 250 runs each")
    OLD1.panel_a(F.ax(11.0, y0, 40.0, h), T)
    F.label("b", 62.0, y0 - 6.0, "Evidence without an execution basis")
    OLD1.panel_b(F.ax(79.0, y0 + 3.0, 33.0, h - 3.0), S, D)
    F.key(66.0, y0 - 0.3, [("o_", ps.G1, "all sub-tests"), ("dot", ps.POPPER, "decisive sub-test of a false support")], gap=2.2, size=5.6)
    F.label("c", 122.0, y0 - 6.0, "What triggered each false support")
    OLD1.panel_c(F.ax(139.0, y0, 35.0, h), D)
    F.key(11.0, y0 + h + 12.0, [("box", c, nm) for _, nm, c in OLD1.MECH], gap=2.6, size=5.6)
    # d: open models in four fields
    y0 = 72.0
    F.label("d", 0, y0 - 9.0, "Six open models under the sequential agent: failures in every field, or agent errors")
    F.key(40.0, y0 - 3.4, [("dot", ps.POPPER, "sequential agent"), ("tick", ps.ORACLE, "correct test")]
          + [(es.mk(k), ps.INK, es.lab(k)) for k in ("q38", "w30", "gemma4", "huatuo3", "glimmer", "medgemma15")], size=5.4, gap=2.0)
    hd = panel_d(F, 40.0, y0, 3.3)
    y1 = y0 + hd + 18.0
    F.label("e", 0, y1 - 6.0, "AD: decisive sub-test versus all sub-tests, two open models")
    axe = F.ax(30.0, y1, 40.0, 24.0)
    OLD3.panel_e(axe)
    axe._v6_zebra = True                             # two pairs of rows: no bands
    F.key(98.0, y1 + 4.0, [("o_", ps.G1, "all sub-tests"), ("dot", ps.POPPER, "decisive sub-test of a false support")], gap=2.2, size=5.6)
    F.key(98.0, y1 + 9.0, [("o", ps.INK, "Qwen3.8-27B"), ("v", ps.INK, "Qwen3-30B")], gap=2.2, size=5.6)
    SD.save()
    ps.save(F, "ED3")


if __name__ == "__main__":
    main()
