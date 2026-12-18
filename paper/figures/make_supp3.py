#!/usr/bin/env python3
"""Supplementary Fig. 3 | Evidence accumulated by the sequential test.

Analysis: experiments/1_sequential_agent/decisive_subtest (prespecified_MECH.txt, frozen 2026-12-02; results in experiments/1_sequential_agent/decisive_subtest/results). Inputs are aggregates of agent
outputs and per-dataset test P values on synthetic data sets; no participant-level data are read.
  a  Ville curves, Alzheimer's imaging, Qwen3.8-27B (MECH_ville.csv, set 'AD q38')                        [M2, P-M2a/b]
  b  Ville curves, social science / genetics / health survey (Qwen3.8-27B) and Alzheimer's (Qwen3-30B)    [S1]
  c  P-value fingerprint of the decisive sub-test (MECH_fingerprint.csv, model q38, realistic false claims) [M3]
  d  support of realistic false claims by thirds of naive-test strength (S3; recomputed here from gng2 summary_runs.csv and
     e2_gate.csv exactly as experiments/1_sequential_agent/decisive_subtest/scripts/mech_analyze.py s3(); the script asserts agreement with MECH_summary.txt)
Output: SuppFig3.pdf / .svg / .tiff / .png and source_data/SuppFig3.xlsx."""
import json
import re

import numpy as np
import pandas as pd

import edstyle as es

ps = es.ps
SD = ps.Source("SuppFig3")
P3 = es.P3
MR = P3 / "experiments/1_sequential_agent/decisive_subtest/results"
G2 = P3 / "experiments/1_sequential_agent/imaging_test_beds"
# v11 (R4): kinds as series - false claims warm (realistic red, localisation deep red), planted true signals cool, shuffled grey
SER = [("shuffled", "Shuffled data", ps.KIND_SERIES["shuffled"], "o", True),
       ("realistic false", "Realistic false claims", ps.KIND_SERIES["realistic"], "o", True),
       ("false localisation", "False localisation", ps.KIND_SERIES["localisation"], "s", True),
       ("planted true (f>=0.50)", "Planted true signals, f ≥ 0.50", ps.KIND_SERIES["planted"], "o", False)]
XT = [2, 10, 100, 1e3, 1e4, 1e6]
XTL = ["2", "10", "100", "1,000", "10,000", "1,000,000"]
YT = [0.001, 0.01, 0.1, 1.0]
YTL = ["0.001", "0.01", "0.1", "1"]


def ville_axes(ax, small=False):
    xs = np.array([1.5, 2.5e6])
    ax.fill_between(xs, 1e-4, np.minimum(1 / xs, 1.0), color=ps.G5, lw=0, zorder=0.5)
    ax.plot(xs, 1 / xs, color=ps.INK, lw=0.7, ls=(0, (3, 2)), zorder=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1.5, 2.5e6)
    ax.set_ylim(8e-4, 1.25)
    ax.minorticks_off()
    if small:
        ax.set_xticks([10, 1e3, 1e6])
        ax.set_xticklabels(["10", "1,000", "10⁶" if False else "1,000,000"], fontsize=5.2)
        ax.set_yticks([0.001, 0.1, 1.0])
        ax.set_yticklabels(["0.001", "0.1", "1"], fontsize=5.2)
    else:
        ax.set_xticks(XT)
        ax.set_xticklabels(XTL)
        ax.set_yticks(YT)
        ax.set_yticklabels(YTL)
    ax.grid(True, which="major", color=ps.GRID, lw=0.4, zorder=0)


def ville_series(ax, V, tag, kinds, ms=3.0, rows=None):
    for key, lab, col, mk, filled in SER:
        if key not in kinds:
            continue
        d = V[(V.set == tag) & (V.kind.str.startswith(key.split(" (")[0]))].sort_values("x")
        if not len(d):
            continue
        t = ps.tones(col)
        c = t["deep"] if not ps.neutral(col) else ps.G1
        pos = d[d.k > 0]
        ax.plot(pos.x, pos.share, color=c, lw=0.8, ls="-" if filled else (0, (2, 1.4)), zorder=3)
        for _, r in pos.iterrows():
            ax.plot([r.x, r.x], [max(r.lo, 8e-4), r.hi], color=c, lw=0.6, zorder=3)
        ax.plot(pos.x, pos.share, mk, ms=ms, mfc=(t["body"] if not ps.neutral(col) else ps.G2) if filled else ps.WHITE, mec=c,
                mew=0.6, zorder=4)
        if rows is not None:
            for _, r in d.iterrows():
                rows.append(dict(setting=tag, test_bed=lab, x=r.x, runs_with_max_E_at_least_x=int(r.k), runs=int(r.n), share=r.share,
                                 lo=r.lo, hi=r.hi, ville_bound=r.ville))


def panel_a(ax, V):
    ville_axes(ax)
    rows = []
    ville_series(ax, V, "AD q38", [s[0] for s in SER], ms=3.4, rows=rows)
    ax.text(2.1, 1.15e-3, "allowed when every\nsub-test null is true", fontsize=5.4, color=ps.INK2, ha="left", va="bottom", linespacing=1.0)
    ax.set_xlabel("Evidence level x")
    ax.set_ylabel("Runs whose evidence reached x")
    SD.add("a", pd.DataFrame(rows))


def panel_b(F, V, x0, y0, w, h, gx, gy):
    sets = [("soc q38", "Social science, Qwen3.8-27B"), ("gen q38", "Genetics, Qwen3.8-27B"), ("nh q38", "Health survey, Qwen3.8-27B"),
            ("AD w30", "Alzheimer's imaging, Qwen3-30B")]
    rows = []
    for i, (tag, title) in enumerate(sets):
        r_, c_ = divmod(i, 2)
        ax = F.ax(x0 + c_ * (w + gx), y0 + r_ * (h + gy), w, h)
        ville_axes(ax, small=True)
        ville_series(ax, V, tag, ["shuffled", "realistic false", "false localisation"], ms=2.4, rows=rows)
        ax.set_title(title, fontsize=5.6, pad=2.0, loc="left")
        if r_ == 1:
            ax.set_xlabel("Evidence level x", fontsize=5.6, labelpad=1.0)
    SD.add("b", pd.DataFrame(rows))


def panel_c(F, x0, y0, s, gap):
    FP = pd.read_csv(MR / "MECH_fingerprint.csv")
    f = FP[(FP.model == "q38") & (FP.setting == "struct")].copy()
    ymax = 20.0
    f["y"] = -f.l_p_dec
    f["yc"] = f.y.clip(upper=ymax)
    col = ps.KIND_SERIES["realistic"]
    t = dict(ps.tones(col), pale=ps.KIND_BAND["realistic"])       # v12: realistic false claims = pink
    k = int(((f.p_dec <= 0.0025) & (f.p_oracle >= 0.10)).sum())
    for j, (xcol, xlab, xmax, xt) in enumerate([("l_p_oracle", "−log10 P, correct test", 3.0, [0, 1, 2, 3]),
                                                 ("l_p_naive", "−log10 P, naive test", 45.0, [0, 10, 20, 30, 40])]):
        ax = F.ax(x0 + j * (s + gap), y0, s, s)
        xv = -f[xcol]
        ax.plot([0, ymax], [0, ymax], color=ps.G3, lw=0.6, zorder=1)
        ax.axhline(-np.log10(0.0025), color=ps.INK, lw=0.5, ls=(0, (3, 2)), zorder=1)
        if j == 0:
            ax.axvline(1.0, color=ps.INK, lw=0.5, ls=(0, (3, 2)), zorder=1)
            ax.add_patch(__import__("matplotlib.patches", fromlist=["Rectangle"]).Rectangle((0, -np.log10(0.0025)), 1.0, ymax + 1.5,
                                                                                               fc=t["pale"], ec="none", zorder=0))
            n1 = int((f.p_dec <= 0.0025).sum())   # 12-17 (NMI round): the 61 are counted among the 67 decided by one sub-test
            assert (k, n1, len(f)) == (61, 67, 74), (k, n1, len(f))
            ax.text(1.08, ymax - 0.4, f"{k} of the {n1} with\nP ≤ 0.0025 (shaded)", fontsize=5.8, fontweight="bold", color=t["deep"],
                    ha="left", va="top", linespacing=1.1)     # in the white space right of the shaded box (points inside it)
        for printed, mfc in ((True, t["body"]), (False, ps.WHITE)):
            g = f[f.printed == printed]
            gx = xv[f.printed == printed]
            inside = g.y <= ymax
            ax.plot(gx[inside], g.yc[inside], "o", ms=2.6, mfc=mfc, mec=t["deep"], mew=0.5, zorder=3)
            ax.plot(gx[~inside], g.yc[~inside] + 0.6, "^", ms=2.8, mfc=mfc, mec=t["deep"], mew=0.5, zorder=3, clip_on=False)
        ax.set_xlim(-0.05 * xmax, xmax)
        ax.set_ylim(-0.6, ymax + 1.5)
        ax.set_xticks(xt)
        ax.set_yticks([0, 5, 10, 15, 20])
        ax.set_xlabel(xlab, fontsize=5.8)
        if j == 0:
            ax.set_ylabel("−log10 P, decisive sub-test", fontsize=5.8)
        else:
            ax.set_yticklabels([])
    SD.add("c", f[["family", "p_dec", "p_oracle", "p_naive", "printed"]].rename(
        columns=dict(p_dec="P_decisive_subtest", p_oracle="P_correct_test", p_naive="P_naive_test",
                     printed="P_printed_by_executed_code")).reset_index(drop=True))
    return k, len(f), int((f.y > ymax).sum()), int((~f.printed).sum())


def thirds(model):
    T = {t["tpl_id"]: t for t in json.load(open(G2 / "scripts/e2/hypotheses_e2.json"))}
    R = pd.read_csv(G2 / "results/summary_runs.csv")
    G = pd.read_csv(G2 / "results/e2_gate.csv")
    r = R[R.exp == f"e2_{model}"]
    r = r[r.hyp_id.map(lambda h: (not T[h]["truth"]) and T[h]["primary"])]
    m = r.merge(G, left_on=["hyp_id", "perm"], right_on=["tpl_id", "seed"], how="inner")
    m["t"] = pd.qcut(np.log10(m.p_naive.clip(1e-300, 1)), 3, labels=["strongest", "middle", "weakest"])
    out = {}
    for t_, g in m.groupby("t", observed=True):
        out[str(t_)] = (int(g.res.astype(bool).sum()), len(g))
    return out


def panel_d(ax):
    summ = (MR / "MECH_summary.txt").read_text()
    order = [("weakest", "Weakest"), ("middle", "Middle"), ("strongest", "Strongest")]
    rows = []
    for m, lab, mk, off in (("q38", "Qwen3.8-27B", "o", -0.17), ("w30", "Qwen3-30B", "v", 0.17)):
        th = thirds(m)
        blk = summ.split(f"== S3 ({m})")[1].split("==")[0]
        for key, xl in order:
            kk, nn = th[key]
            mm = re.search(rf"{key}: (\d+)/(\d+)", blk)
            assert (int(mm.group(1)), int(mm.group(2))) == (kk, nn), f"S3 mismatch {m} {key}"
            lo, hi = ps.cp(kk, nn)
            i = [o[0] for o in order].index(key)
            ps.pt(ax, i + off, kk / nn, lo, hi, c=ps.POPPER, m=mk, ms=3.2, lw=0.7,          # v12: thirds = ordered pink tones
                  bar=ps.tint(ps.KIND["realistic"], (0.6, 0.3, 0.0)[i]))
            rows.append(dict(model=lab, third_of_naive_test_strength=xl, supported=kk, runs=nn, share=kk / nn, lo=lo, hi=hi))
    ps.cats(ax, [o[1] for o in order], axis="x", pad=0.55)
    ps.unit(ax, "y", ticks=(0, 0.25, 0.5, 0.75), lim=(0, 0.85))
    ax.set_xlabel("Naive-test association in the data, by thirds", fontsize=5.8)
    ax.set_ylabel("Realistic false claims supported", fontsize=5.8)
    SD.add("d", pd.DataFrame(rows))


def main():
    V = pd.read_csv(MR / "MECH_ville.csv")
    F = ps.Fig(151.0)   # 2026-12-17 (NMI round): d (thirds of the naive-test P value) left out, c enlarged
    # a
    F.label("a", 0, 0.5, "Realistic false claims exceed the bound for true sub-test nulls",
            sub="Alzheimer's imaging, Qwen3.8-27B: share of runs whose accumulated evidence E ever reached x")
    keys = [("dot", ps.G2, "shuffled data (250)"), ("dot", ps.tones(ps.KIND_SERIES["realistic"])["body"], "realistic false claims (240)"),
            ("s", ps.tones(ps.KIND_SERIES["localisation"])["body"], "false localisation (32)"),
            ("open", ps.tones(ps.KIND_SERIES["planted"])["deep"], "planted true signals (96)"),
            ("dash", ps.INK, "bound 1/x")]
    F.key(14.0, 10.2, keys[:3], size=5.4, gap=1.8)
    F.key(14.0, 13.8, keys[3:], size=5.4, gap=1.8)
    panel_a(F.ax(16.0, 18.0, 70.0, 44.0), V)
    # b
    F.label("b", 96.0, 0.5, "The same in three other fields and with a second model")
    panel_b(F, V, 106.0, 12.0, 29.0, 19.0, 10.0, 12.5)
    # c
    y0 = 87.0
    F.label("c", 0, y0 - 9.0, "Decisive and reference tests can give different P values",
            sub="each supported realistic false claim (Qwen3.8-27B); P values on the same data set")
    F.key(14.0, y0 - 1.6, [("dot", ps.tones(ps.KIND_SERIES["realistic"])["body"], "P printed by executed code"),
                           ("open", ps.tones(ps.KIND_SERIES["realistic"])["deep"], "not printed")], size=5.4, gap=1.8)
    k, n, clipped, nprint = panel_c(F, 16.0, y0 + 3.5, 50.0, 24.0)
    # d (support by thirds of the naive-test P value) removed 2026-12-17: descriptive grouping, mechanism shown by Fig. 2c and
    # the blind review; panel_d() kept above for the record
    SD.save()
    ps.save(F, "SuppFig3")
    print(f"c: {k}/{n} in the shaded quadrant; {clipped} decisive P below 1e-20 drawn as triangles; {nprint} not printed by code")


if __name__ == "__main__":
    main()
