#!/usr/bin/env python3
"""Supplementary Fig. 1 | How shuffling and wording affect support for the same claims.

All sources are aggregates of agent verdicts and oracle decisions:
- Alzheimer's imaging: experiments/2_other_agents_and_models/one_shot_agent/results/GA_endpoints.csv (column 'popper' = sequential agent, Qwen3.8-27B, 878 runs);
  experiments/1_sequential_agent/imaging_test_beds/results (oracle tables).
- Social science and genetics: experiments/1_sequential_agent/social_science_and_genetics/results/XD_endpoints_*.csv (frozen xd_analyze).
- Health survey: experiments/1_sequential_agent/health_survey/fx/results_prespecified/NH_FX_summary_endpoints.csv (frozen nh_fx_analyze; read at run time).

- The two verdicts before and after shuffling, experiments/3_record_checks/consistency_checks/results/DC_summary.txt.
Output: SuppFig1.pdf / .svg / .tiff / .png and source_data/SuppFig1.xlsx."""
import re
import pandas as pd

import edstyle as es

ps = es.ps
SD = ps.Source("SuppFig1")
G2 = es.P3 / "experiments/1_sequential_agent/imaging_test_beds/results"


def ad_true_oracle():
    g = pd.read_csv(G2 / "e2_gate.csv")
    return float((g[g.truth].p_oracle < 0.10).mean())


KIND_OF_EP = {"perm": "shuffled", "F1": "realistic", "F2": "realistic", "F3": "realistic", "pooled": "realistic",
              "struct_power": "realistic", "S50": "planted", "true_loc": "planted", "false_loc": "planted", "remote": "planted",
              "ms": "shuffled"}

MS = es.P3 / "experiments/1_sequential_agent/same_claims_shuffled/results/MS_endpoints.csv"     # 2026-12-13: matched shuffle (prespecified_MS.txt, frozen analyze_ms.py)


def ms_get(fld):
    """Sequential agent on the same realistic false claims (primary set) with the outcome shuffled in each claim's own table;
    oracle = the correct test on the same shuffled copies. All-runs convention, as every other bar of panel a."""
    d = pd.read_csv(MS)
    d = d[(d.field == fld) & (d.set == "primary")]
    s = d[(d.subset == "all") & (d.arm == "sequential") & (d.condition == "shuffled")].iloc[0]
    c = d[(d.subset == "all") & (d.arm == "correct") & (d.condition == "shuffled")].iloc[0]
    return dict(p=s.rate, lo=s.ci_low, hi=s.ci_high, k=int(s.k), n=int(s.n), oracle=c.rate)


def ms_paired():
    d = pd.read_csv(MS)
    rows = []
    for fld, flab in es.FIELDS:
        x = d[(d.field == fld) & (d.set == "primary")]
        g = lambda sub, arm, cond: x[(x.subset == sub) & (x.arm == arm) & (x.condition == cond)].iloc[0]
        s, t, c = g("all", "sequential", "shuffled"), g("all", "sequential", "structured"), g("all", "correct", "shuffled")
        p = g("paired structured - shuffled", "sequential", "difference")
        rows.append(dict(field=flab, n_claims=int(s.n), sequential_shuffled=s.rate, sequential_realistic_false=t.rate,
                         correct_test_shuffled=c.rate, paired_difference=p.rate, diff_lo=p.ci_low, diff_hi=p.ci_high,
                         interval="cluster bootstrap over templates, 2,000 resamples"))
    return pd.DataFrame(rows)


def grid(F, x0, y0, w, h, gap, cats, ylab, sheet, ylim=(-0.03, 1.03), ticks=(0, 0.5, 1.0), nominal=True):
    rows = []
    for j, (fld, flab) in enumerate(es.FIELDS):
        ax = F.ax(x0 + j * (w + gap), y0, w, h)
        if nominal:
            ps.nominal(ax)
        for i, (ep, _) in enumerate(cats):
            kd = KIND_OF_EP.get(ep)                                    # v12: bar fill = kind, red estimate = sequential agent
            r = ms_get(fld) if ep == "ms" else es.get(fld, "q38", ep, "seq")
            orc = r["oracle"]
            if fld == "ad" and ep == "struct_power":
                orc = ad_true_oracle()
            if orc == orc:
                ps.oracle(ax, i, orc, half=0.34)
            ps.pt(ax, i, r["p"], r["lo"], r["hi"], c=ps.POPPER, ms=3.2, lw=0.7, bar=ps.KIND.get(kd))
            rows.append(dict(field=flab, endpoint=("same_claims_shuffled" if ep == "ms" else ep), k=r["k"], n=r["n"], sequential=r["p"], lo=r["lo"], hi=r["hi"], oracle=orc))
        ps.cats(ax, [c[1] for c in cats], pad=0.6, fontsize=5.0)
        ps.unit(ax, ticks=ticks, lim=ylim)
        ax.set_title(flab, fontsize=6.0, pad=3.0)
        if j == 0:
            ax.set_ylabel(ylab)
        else:
            ax.set_yticklabels([])
    SD.add(sheet, pd.DataFrame(rows))


def panel_c(ax):
    ps.nominal(ax)
    rows = []
    for j, (fld, flab) in enumerate(es.FIELDS):
        for i, w in enumerate(("explicit", "implicit")):
            x = j * 2.6 + i
            r = es.get(fld, "q38", w, "seq")
            if r["oracle"] == r["oracle"]:
                ps.oracle(ax, x, r["oracle"], half=0.34)
            ps.pt(ax, x, r["p"], r["lo"], r["hi"], c=ps.POPPER, ms=3.2, lw=0.7,          # v12: wording = tones of the kind
                  bar=ps.tint(ps.KIND["realistic"], 0.5) if w == "explicit" else ps.KIND["realistic"])
            rows.append(dict(field=flab, wording=w, k=r["k"], n=r["n"], sequential=r["p"], lo=r["lo"], hi=r["hi"], oracle=r["oracle"]))
        ax.text(j * 2.6 + 0.5, -0.17, es.FIELD2[fld], ha="center", va="top", fontsize=5.4, transform=ax.get_xaxis_transform())
    ax.set_xticks([j * 2.6 + i for j in range(4) for i in range(2)])
    ax.set_xticklabels(["expl.", "impl."] * 4, fontsize=5.2)
    ax.tick_params(axis="x", length=0, pad=2.0)
    ax.set_xlim(-0.6, 3 * 2.6 + 1.6)
    ax.set_ylim(0, 0.82)
    ps.zero(ax, "y")
    ax.set_yticks([0, 0.4, 0.8])
    ax.set_ylabel("False claims supported")
    SD.add("c", pd.DataFrame(rows))


def panel_d(ax):
    """Only the 534 matched tasks with a written conclusion in both runs."""
    txt=(es.P3 / 'experiments/3_record_checks/consistency_checks/results/DC_summary.txt').read_text()
    m=re.search(r'matched pairs (\d+); with both conclusions (\d+): D original (\d+), shuffled (\d+); C true original (\d+), shuffled (\d+)',txt)
    total,n,d0,d1,c0,c1=map(int,m.groups())
    assert (total,n,d0,d1,c0,c1)==(600,534,215,36,123,151)
    rows=[]
    labels=['Sequential test','Written conclusion']
    for i,(left,right) in enumerate([(d0,d1),(c0,c1)]):
        ax.plot([left/n,right/n],[i,i],lw=1.1,color=ps.G3,zorder=1)
        for k,cond,filled in [(left,'Original',True),(right,'Shuffled',False)]:
            ps.pt(ax,k/n,i,filled=filled,c=ps.POPPER,ms=4.0)
            ax.text(k/n,i-.22,str(k),ha='center',va='center',fontsize=6,color=ps.INK)
            rows.append(dict(output=labels[i],condition=cond,supported=k,paired_n=n,share=k/n))
    ax.set_xlim(0,.50)
    ax.set_xticks([0,.10,.20,.30,.40,.50]);ax.set_xticklabels(['0','10','20','30','40','50'])
    ax.set_yticks([0,1]);ax.set_yticklabels(labels,fontsize=5.8)
    ax.tick_params(axis='y',length=0,pad=2)
    ax.set_ylim(1.50,-.50)
    ax.set_xlabel('False claims supported (% of 534 pairs; numbers, counts)',fontsize=5.9)   # 12-17 NMI round
    for x,lab,filled in [(.13,'Original',True),(.55,'Shuffled',False)]:
        ax.plot(x,.50,'o',ms=3.7,mfc=ps.POPPER if filled else ps.WHITE,mec=ps.POPPER,transform=ax.transAxes)
        ax.text(x+.055,.50,lab,va='center',ha='left',transform=ax.transAxes,fontsize=5.6)
    SD.add("d",pd.DataFrame(rows))


def main():
    F = ps.Fig(154.0)
    F.key(11.0, 2.2, [("dot", ps.POPPER, "Sequential agent, Qwen3.8-27B"), ("tick", ps.ORACLE, "Correct test on the same data"),
                      ("dash", ps.G2, "nominal α = 0.10")])
    y0, h = 17.0, 25.0
    F.label("a", 0, y0 - 9.0, "False support by claim type and after shuffling the same outcomes")
    grid(F, 11.0, y0, 38.85, h, 4.0, [("perm", "Shuffled"), ("F1", "Cond.\nindep."), ("F2", "Regional\nspecif."), ("F3", "Effect\nmodif."),
                                      ("pooled", "Pooled"), ("ms", "Same,\nshuffled")], "False claims supported", "a")
    SD.add("a_matched_shuffle", ms_paired())                          # 2026-12-13: MS paired differences
    y0 = 62.0
    F.label("b", 0, y0 - 9.0, "True claims, planted signals and localization")
    grid(F, 11.0, y0, 38.85, h, 4.0, [("struct_power", "True\nclaims"), ("S50", "Planted,\nf ≥ 0.5"), ("true_loc", "True\nlocal."),
                                      ("false_loc", "False\nlocal."), ("remote", "False:\nremote")], "Claims supported", "b", nominal=False)
    y0, h = 110.0, 24.0
    F.label("c", 0, y0 - 7.0, "Explicit and implicit wording")
    panel_c(F.ax(11.0, y0, 68.0, h))
    F.label("d", 88.0, y0 - 7.0, "Two outputs on the same 534 pairs")
    panel_d(F.ax(115.5,y0,61.5,26.0))
    SD.save()
    ps.save(F, "SuppFig1")


if __name__ == "__main__":
    main()
