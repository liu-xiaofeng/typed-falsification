#!/usr/bin/env python3
"""NHANES literature audit, from eligibility to paired decisions on the same 32 claims.
Reads public paper-level outcomes in Supplementary Table 1 and unweighted sensitivity counts in the audit summary.
2026-12-17 (NMI round): panel b shows the survey-weighted support under four specifications (as written, FDR control
only, minimal adjustment only, both). The two single-change specifications are derived from the per-claim test outputs of
the frozen audit (experiments/1_sequential_agent/health_survey/audit/runs/exec_extended_q38_{b,c}/plans.jsonl + results.jsonl: P values and statistics only)
with the decision rules of experiments/1_sequential_agent/health_survey/audit/scripts/nh_analyze.py; the per-claim decisions are written to the Source Data
(sheet b_claims), which is read instead where the run outputs are absent (public release). The unweighted series is no
longer drawn (legend sentence; sheet b_unweighted). Panel a is a one-line flow strip.
No model runs or individual participant data are needed.
"""
import json
import os
import re
import sys
from pathlib import Path

import pandas as pd

import paperstyle as ps
ps.apply()
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

RUNS = ps.P3 / "experiments/1_sequential_agent/health_survey/audit/runs"
SPECS = [("as_written", "As written"), ("fdr_only", "FDR control only"), ("adjustment_only", "Minimal adjustment only"),
         ("both", "Adjustment and FDR control")]


def bh(p, q=0.05):
    """Benjamini-Hochberg step-up at q (= nh_analyze.bh)."""
    order = sorted(range(len(p)), key=lambda i: p[i])
    m, k_max = len(p), 0
    for r, i in enumerate(order, 1):
        if p[i] <= q * r / m:
            k_max = r
    sig = [False] * m
    for r, i in enumerate(order, 1):
        sig[i] = r <= k_max
    return sig


def exec_outputs(variant, ids):
    """Per-claim test outputs of the typed audit (= nh_analyze.exec_status): every atomic plan of a claim must be ok."""
    d = RUNS / f"exec_extended_q38_{variant}"
    plans, res = {}, {}
    for x in open(d / "plans.jsonl"):
        p = json.loads(x)
        plans.setdefault(p["paper_id"], []).append(p["plan_id"])
    for x in open(d / "results.jsonl"):
        r = json.loads(x)
        res[r["plan_id"]] = r
    out = {}
    for pid in ids:
        rs = [res.get(i) for i in plans[pid]]
        assert all(r and r.get("status") == "ok" for r in rs), (variant, pid)
        out[pid] = dict(p_one=[r["p_one"] for r in rs], p_two=[r.get("p_two") for r in rs], stat=[r.get("stat") for r in rs])
    return out


def four_specs(ids):
    """Decisions of the 32 claims (survey-weighted) under the four specifications. Rules of nh_analyze.py: reproduced as
    written = every atomic claim one-sided P < 0.025; with FDR control = the claim's largest two-sided P is discovered by
    Benjamini-Hochberg at q = 0.05 across the 32 claims and every atomic estimate is in the claimed direction. Specification
    B = the analysis described in the abstract, C = B plus the minimal adjustment set."""
    if os.environ.get("P3_USE_RELEASE_TABLES") or not (RUNS / "exec_extended_q38_b/results.jsonl").exists():
        sys.path.insert(0, str(ps.P3 / "paper/_pylib"))              # openpyxl, as for ps.Source.save
        D = pd.read_excel(Path(__file__).resolve().parent / "source_data/ED5.xlsx", sheet_name="b_claims")
        D = D.set_index("paper_id").loc[ids]
        return D[[k for k, _ in SPECS]].astype(bool)
    rows = {}
    for code, (one, fdr) in (("b", ("as_written", "fdr_only")), ("c", ("adjustment_only", "both"))):
        E = exec_outputs(code, ids)
        sig = bh([max(x if x is not None else 1.0 for x in E[p]["p_two"]) for p in ids])
        for p, s in zip(ids, sig):
            rows.setdefault(p, {})[one] = all(x is not None and x < 0.025 for x in E[p]["p_one"])
            rows[p][fdr] = bool(s) and all((t or 0) > 0 for t in E[p]["stat"])
    return pd.DataFrame.from_dict(rows, orient="index")[[k for k, _ in SPECS]]


def textw(s, size, bold=False):
    """Width of a string in mm (Nimbus Sans), as paperstyle's key measures its labels."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath
    fp = FontProperties(family="Nimbus Sans", size=size, weight="bold" if bold else "normal")
    return TextPath((0, 0), s, prop=fp).get_extents().width * 0.3528


def audit():
    table = Path(__file__).resolve().parents[1] / 'supplementary/ST1_NHANES.csv'
    df = pd.read_csv(table, dtype=str, keep_default_na=False)
    assert df.paper_id.is_unique
    usable = df.testable_extended.eq("testable as written")
    d = df.loc[df.typed_as_written.ne(""), ["paper_id", "typed_as_written", "typed_adjusted"]].copy()
    assert (len(df), int(usable.sum()), len(d)) == (335, 50, 32) and usable.loc[d.index].all()
    first = {"reproduced as written": "Supported", "not reproduced as written": "Unsupported"}
    second = {"reproduced with adjustment": "Supported", "not reproduced with adjustment": "Unsupported",
              "not estimable with adjustment (counted as not reproduced)": "Not estimable"}
    d["as_written"] = d.typed_as_written.map(first)
    d["adjusted"] = d.typed_adjusted.map(second)
    assert d[["as_written", "adjusted"]].notna().all().all()
    ids = list(d.paper_id)
    S = four_specs(ids)
    # the two ends of b are the decisions of Supplementary Table 1, claim by claim
    assert (S.loc[ids, "as_written"].to_numpy() == d.as_written.eq("Supported").to_numpy()).all()
    assert (S.loc[ids, "both"].to_numpy() == d.adjusted.eq("Supported").to_numpy()).all()
    counts = []
    for key, lab in SPECS:
        k = int(S[key].sum())
        lo, hi = ps.cp(k, len(ids))
        counts.append(dict(specification=lab, analysis="Survey-weighted", supported=k, n=len(ids), share=k / len(ids),
                           lower_95=lo, upper_95=hi))
    assert [r["supported"] for r in counts] == [23, 21, 14, 12], [r["supported"] for r in counts]
    summary = (ps.P3 / "experiments/1_sequential_agent/health_survey/audit/results/NH_audit_summary.txt").read_text()
    unw = []
    for code, lab in (("B", "As written"), ("C", "Adjustment and FDR control")):
        m = re.search(rf"sensitivity {code} unweighted: (?:reproduced|survives) (\d+)/(\d+)", summary)
        assert m and int(m[2]) == len(ids)
        lo, hi = ps.cp(int(m[1]), len(ids))
        unw.append(dict(specification=lab, analysis="Unweighted (sensitivity; legend only)", supported=int(m[1]), n=len(ids),
                        share=int(m[1]) / len(ids), lower_95=lo, upper_95=hi))
    assert [r["supported"] for r in unw] == [27, 21]
    claims = S.loc[ids].reset_index().rename(columns={"index": "paper_id"})
    return [len(df), int(usable.sum()), len(d)], counts, unw, claims, d[["paper_id", "as_written", "adjusted"]]


def main():
    n, stats, unw, claims, d = audit()
    src = ps.Source("ED5")
    fig = ps.Fig(85)
    # ---------------------------------------------------------------- a: flow strip
    fig.label('a', 0, .8, 'From published NHANES findings to testable claims')
    labels = ['Eligible papers', 'Main claim testable as written', 'Re-tested on public data']
    src.add('a', pd.DataFrame(dict(stage=labels, papers=n)))
    ax = fig.canvas(0, 6.0, 180, 10.0)
    for i, (caption, k) in enumerate(zip(labels, n)):
        left = 1 + 62 * i
        ax.add_patch(FancyBboxPatch((left, 0.8), 54, 8.4, boxstyle='round,pad=0.,rounding_size=1.25',
                                    facecolor=ps.tint(ps.TYPED, .935), edgecolor=ps.tint(ps.TYPED, .65), lw=.65))
        wn, wc = textw(f'{k}', 11, True), textw(caption, 6.6)          # number and caption centred in the box as one group
        x0 = left + (54 - (wn + 2.4 + wc)) / 2
        ax.text(x0 + wn, 5.0, f'{k}', fontsize=11, weight='bold', ha='right', va='center', color=ps.TYPED)
        ax.text(x0 + wn + 2.4, 5.0, caption, ha='left', va='center', fontsize=6.6, color=ps.INK)
        if i < 2:
            ax.annotate('', xy=(left + 61.4, 5.0), xytext=(left + 54.5, 5.0),
                        arrowprops=dict(arrowstyle='-|>', color=ps.INK2, lw=.7, shrinkA=0, shrinkB=0))
    # ---------------------------------------------------------------- b: four specifications, survey-weighted
    fig.label('b', 0, 21.5, 'Support under four specifications', sub='survey-weighted analyses of the 32 re-tested claims')
    ax = fig.ax(37, 31.5, 41, 38)
    for j, r in enumerate(stats):
        ps.pt(ax, r['share'], j, r['lower_95'], r['upper_95'], c=ps.TYPED, filled=True, horiz=True, ms=4, lw=.8)
        ax.text(1.04, j, f"{r['supported']}/{r['n']}", transform=ax.get_yaxis_transform(), ha='left', va='center', fontsize=6.3)
    ps.cats(ax, [s for _, s in SPECS], axis='y', pad=.5, fontsize=6.4)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, .25, .5, .75, 1])
    ax.set_xticklabels(['0', '25', '50', '75', '100'])
    ax.set_xlabel('Claims supported (%)', fontsize=6.7)
    src.add('b', pd.DataFrame(stats))
    src.add('b_unweighted', pd.DataFrame(unw))
    src.add('b_claims', claims)
    # ---------------------------------------------------------------- c: paired decisions (unchanged)
    fig.label('c', 92, 21.5, 'Paired decisions on the same 32 claims')
    grid = fig.canvas(92, 27.5, 88, 57)
    vals = []
    grid.text(55.7, 52, 'With adjustment and FDR control', fontsize=6.5, weight='bold', ha='center', va='center')
    grid.text(2, 25, 'As written', rotation=90, ha='center', va='center', weight='bold', fontsize=6.6)
    for j, after in enumerate(('Supported', 'Unsupported', 'Not estimable')):
        x = 24 + 21 * j
        grid.text(x + 10, 44, after, ha='center', va='center', fontsize=6.15)
        for i, before in enumerate(('Supported', 'Unsupported')):
            y = 25 - 15 * i
            value = int(((d.as_written == before) & (d.adjusted == after)).sum())
            vals.append(dict(as_written=before, after_adjustment=after, papers=value))
            if j == 0:
                grid.text(22.7, y + 7, before, ha='right', va='center', fontsize=6.15)
            fill = ps.TYPED if i == j == 0 else ps.tint(ps.TYPED, .80) if i == j else '#FCE6C0' if i == 0 and j == 1 else '#ECEFF2'
            grid.add_patch(Rectangle((x, y), 20, 14, fc=fill, lw=0))
            grid.text(x + 10, y + 7, str(value), fontsize=9.0, ha='center', va='center', weight='bold',
                      color=ps.WHITE if i == j == 0 else ps.INK)
    assert [v['papers'] for v in vals] == [12, 0, 9, 8, 2, 1]
    grid.text(55, 4.0, 'Survey-weighted analyses, number of claims', ha='center', va='center', fontsize=6, color=ps.INK2)
    src.add('c', pd.DataFrame(vals))
    src.add('c_papers', d)
    src.save()
    ps.save(fig, 'ED5')
    plt.close(fig.fig)


if __name__ == '__main__':
    main()
