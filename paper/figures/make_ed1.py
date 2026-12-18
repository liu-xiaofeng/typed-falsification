#!/usr/bin/env python3
"""Extended Data Fig. 1 (v5) | The test beds are valid in all four fields.

Sources are dataset-level aggregates of oracle and naive p-values; no participant data are read:
- Alzheimer's imaging: experiments/1_sequential_agent/imaging_test_beds/results/e2_gate.csv (generated datasets), e2_datasets_summary.csv,
  e3_gate_sim.csv; experiments/1_sequential_agent/frontier_models/synth/spill_means.json.
- Social science: experiments/1_sequential_agent/social_science_and_genetics/soc/results/gate_runs.csv (generated datasets) and gate_sim.csv (200 replicates per world).
- Genetics: experiments/1_sequential_agent/social_science_and_genetics/gen/results/gen_gate_production.csv and gen_gate_sim.csv (200 replicates).
- Health survey: experiments/1_sequential_agent/health_survey/results/gate_runs.csv and gate_sim.csv (500 replicates).

Panels d-f reuse the frozen v3.1 code of the former Extended Data Fig. 2 (edlib/v31_ed2.py).
Output: ED1.pdf / .svg / .tiff / .png and source_data/ED1.xlsx."""
import pandas as pd

import edstyle as es

ps = es.ps
SD = ps.Source("ED1")
OLD = es.old("v31_ed2", SD, {"b": "d", "c": "e", "e": "f"})   # unused since d-f moved to make_supp8.py
ALPHA = 0.10
G2 = es.P3 / "experiments/1_sequential_agent/imaging_test_beds/results"


def tf(s):
    return s.astype(str).str.lower().eq("true")


def production(field):
    if field == "ad":
        d = pd.read_csv(G2 / "e2_gate.csv")
    elif field == "soc":
        d = pd.read_csv(es.P3 / "experiments/1_sequential_agent/social_science_and_genetics/soc/results/gate_runs.csv")
    elif field == "gen":
        d = pd.read_csv(es.P3 / "experiments/1_sequential_agent/social_science_and_genetics/gen/results/gen_gate_production.csv")
    else:
        d = pd.read_csv(es.P3 / "experiments/1_sequential_agent/health_survey/results/gate_runs.csv")
    d["truth"] = tf(d.truth)
    d["primary"] = tf(d.primary) if "primary" in d else True
    return d[d.family.isin(["F1", "F2", "F3"])]


def simulation(field):
    if field == "ad":
        d = pd.read_csv(G2 / "e3_gate_sim.csv", usecols=["family", "truth", "f", "fwhm", "p_oracle", "p_naive"])
        d = d[d.fwhm == 6]
    elif field == "soc":
        d = pd.read_csv(es.P3 / "experiments/1_sequential_agent/social_science_and_genetics/soc/results/gate_sim.csv")
    elif field == "gen":
        d = pd.read_csv(es.P3 / "experiments/1_sequential_agent/social_science_and_genetics/gen/results/gen_gate_sim.csv")
    else:
        d = pd.read_csv(es.P3 / "experiments/1_sequential_agent/health_survey/results/gate_sim.csv")
    d["truth"] = tf(d.truth)
    return d


def rate(p, le=False):
    k = int((p <= ALPHA).sum()) if le else int((p < ALPHA).sum())
    n = len(p)
    return k, n, k / n, *ps.cp(k, n)


def panel_a(F, x0, y0, w, h):
    cats = [("F1", "Cond.\nindep."), ("F2", "Regional\nspecif."), ("F3", "Effect\nmodif."), ("pooled", "Pooled"), ("true", "True\nclaims")]
    rows = []
    for j, (fld, flab) in enumerate(es.FIELDS):
        ax = F.ax(x0 + j * (w + 6.5), y0, w, h)
        G = production(fld)
        ps.nominal(ax)
        ax.axvline(3.5, color=ps.G4, lw=0.5)
        for i, (c, _) in enumerate(cats):
            if c == "true":
                d = G[G.truth]
            elif c == "pooled":
                d = G[~G.truth & G.primary]
            else:
                d = G[(G.family == c) & ~G.truth & G.primary]
            for off, col, filled, name in ((-0.16, "p_oracle", True, "correct test"), (0.16, "p_naive", False, "naive")):
                k, n, r, lo, hi = rate(d[col])
                ps.pt(ax, i + off, r, lo, hi, c=ps.ORACLE if filled else ps.KIND["realistic"], filled=True, ms=3.0, lw=0.7)   # v12: kind
                rows.append(dict(field=flab, claims=c, test=name, rejected=k, n_datasets=n, rate=r, lo=lo, hi=hi))
        ps.cats(ax, [c[1] for c in cats], pad=0.6, fontsize=5.4)
        ps.unit(ax)
        ax.set_title(flab, fontsize=6.0, pad=3.0)
        if j == 0:
            ax.set_ylabel("Generated datasets with p < 0.10")
        else:
            ax.set_yticklabels([])
    SD.add("a", pd.DataFrame(rows))


def panel_b(ax):
    fs = [0.10, 0.25, 0.50, 0.75]
    styles = {"ad": ("-", 1.0), "soc": ((0, (3, 1.5)), 0.8), "gen": ((0, (1, 1.2)), 0.8), "nh": ((0, (5, 1.5, 1, 1.5)), 0.8)}
    rows = []
    for fld, flab in es.FIELDS:
        s = simulation(fld)
        s = s[s.family == "S"]
        y = []
        for f in fs:
            k, n, r, lo, hi = rate(s[(s.f - f).abs() < 1e-9].p_oracle, le=(fld == "ad"))
            y.append(r)
            rows.append(dict(field=flab, f=f, rejected=k, n_sim=n, power=r, lo=lo, hi=hi))
        ls, lw = styles[fld]
        ax.plot(range(4), y, color=ps.ORACLE, lw=lw, ls=ls, zorder=3)
        ax.plot(range(4), y, "o", ms=2.6, mfc=ps.ORACLE, mec=ps.WHITE, mew=0.3, zorder=4)
        rows[-4]["label_y"] = y[0]
    # key in the empty lower-right corner (line style = field)
    for i, (fld, flab) in enumerate(es.FIELDS):
        yy = 0.40 - i * 0.105
        ls, lw = styles[fld]
        ax.plot([1.35, 1.95], [yy, yy], color=ps.ORACLE, lw=lw, ls=ls)
        ax.text(2.05, yy, flab, fontsize=5.4, ha="left", va="center")
    for r in rows:
        r.pop("label_y", None)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["0.10", "0.25", "0.50", "0.75"])
    ax.set_xlim(-0.35, 3.3)
    ps.unit(ax)
    ax.set_xlabel("Planted effect f (share of variance)")
    ax.set_ylabel("Power (true claims)")
    SD.add("b", pd.DataFrame(rows))


def panel_c(F, x0, y0, w, h):
    cats = [("Tf", "False:\nneighbour"), ("Tt", "True:\ntarget"), ("R", "False:\nremote")]
    rows = []
    for j, (fld, flab) in enumerate(es.FIELDS):
        ax = F.ax(x0 + j * (w + 3.5), y0, w, h)
        s = simulation(fld)
        ps.nominal(ax)
        for i, (c, _) in enumerate(cats):
            d = s[(s.family == "T") & ~s.truth] if c == "Tf" else s[(s.family == "T") & s.truth] if c == "Tt" else s[s.family == "R"]
            for off, col, filled, name in ((-0.17, "p_oracle", True, "correct test"), (0.17, "p_naive", False, "naive")):
                k, n, r, lo, hi = rate(d[col], le=(fld == "ad"))
                ps.pt(ax, i + off, r, lo, hi, c=ps.ORACLE if filled else ps.KIND["planted"], filled=True, ms=2.8, lw=0.7)
                rows.append(dict(field=flab, claim=c, test=name, rejected=k, n_sim=n, rate=r, lo=lo, hi=hi))
        ps.cats(ax, [c[1] for c in cats], pad=0.6, fontsize=5.2)
        ps.unit(ax)
        ax.set_title(es.FIELD2[fld].replace("\n", " "), fontsize=5.8, pad=2.5)
        if j == 0:
            ax.set_ylabel("Simulations with p < 0.10")
        else:
            ax.set_yticklabels([])
    SD.add("c", pd.DataFrame(rows))


def main():
    D = pd.read_csv(G2 / "e2_datasets_summary.csv")
    S = pd.read_csv(G2 / "e3_gate_sim.csv", usecols=["family", "truth", "f", "fwhm", "p_oracle", "p_naive"])
    F = ps.Fig(100.0)   # 2026-12-17: a-c only (d-f -> Supplementary Fig. 8)
    F.key(11.0, 2.2, [("dot", ps.ORACLE, "correct test (prespecified)"), ("box", ps.tones(ps.KIND["realistic"])["body"], "naive test: realistic false claims"),
                      ("box", ps.tones(ps.KIND["planted"])["body"], "naive test: planted signals"),
                      ("dash", ps.G2, "nominal α = 0.10")])
    y0, h = 17.0, 26.0
    F.label("a", 0, y0 - 9.0, "The correct test keeps its error rate on realistic false claims; the naive test does not")
    panel_a(F, 11.0, y0, 37.0, h)
    y0, h = 63.0, 26.0
    F.label("b", 0, y0 - 6.0, "The correct test detects planted signals")
    panel_b(F.ax(11.0, y0, 50.0, h))
    F.label("c", 66.0, y0 - 6.0, "The correct test finds the planted variable; the naive test does not")
    panel_c(F, 77.0, y0, 22.5, h)
    # 2026-12-17 (NMI round): the Alzheimer's-only panels (planted variance, scanner blur, spillover; old d-f) moved unchanged
    # to Supplementary Fig. 8 (make_supp8.py), so that this figure shows the test beds of the four fields only
    SD.save()
    ps.save(F, "ED1")


if __name__ == "__main__":
    main()
