#!/usr/bin/env python3
"""Extended Data Fig. 2 | Validity of the test beds: the oracle test is calibrated on the structured nulls and on the
PET spike-ins, the naive marginal test is not.  Dataset-level aggregates only (no participant data):
  experiments/1_sequential_agent/imaging_test_beds/results: e2_gate.csv (oracle / naive p per plasmode dataset), e2_datasets_summary.csv (realised R2),
  e3_gate_sim.csv (oracle / naive p on 200 fresh simulations per cell and PSF width);
  experiments/1_sequential_agent/frontier_models/synth/spill_means.json (cohort means of the PSF spill fractions at 6 mm FWHM; aggregates of the E3 spill tables).
-> ED2.pdf / .svg / .tiff / .png, source_data/ED2.xlsx"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import paperstyle as ps  # noqa: E402

ps.apply()
G2 = ps.P3 / "experiments/1_sequential_agent/imaging_test_beds/results"
SD = ps.Source("ED2")
ALPHA = 0.10
REG = {"posteriorcingulate": "Posterior cingulate", "precuneus": "Precuneus", "middletemporal": "Middle temporal", "entorhinal": "Entorhinal",
       "amygdala": "Amygdala", "hippocampus": "Hippocampus", "isthmuscingulate": "isthmus cingulate", "parahippocampal": "parahippocampal",
       "inferiortemporal": "inferior temporal", "superiortemporal": "superior temporal", "bankssts": "banks STS", "fusiform": "fusiform"}


def rate(p, thr=ALPHA, le=False):
    k = int((p <= thr).sum()) if le else int((p < thr).sum())
    n = len(p)
    return k, n, k / n, *ps.cp(k, n)


def panel_a(ax, G):
    cats = [("Conditional\nindependence", G[(G.family == "F1") & ~G.truth & G.primary]),
            ("Regional\nspecificity", G[(G.family == "F2") & ~G.truth & G.primary]),
            ("Effect\nmodification", G[(G.family == "F3") & ~G.truth & G.primary]), ("Pooled", G[~G.truth & G.primary]),
            ("True claims\n(all families)", G[G.truth])]
    ps.nominal(ax)
    ax.axvline(3.5, color=ps.G4, lw=0.5)
    rows = []
    for i, (lab, d) in enumerate(cats):
        for off, col, filled, name in ((-0.14, "p_oracle", True, "correct test"), (0.14, "p_naive", False, "naive")):
            k, n, r, lo, hi = rate(d[col])
            ps.pt(ax, i + off, r, lo, hi, c=ps.ORACLE if filled else ps.G2, filled=filled)
            rows.append(dict(claims=lab.replace("\n", " "), test=name, rejected=k, n_datasets=n, rate=r, lo=lo, hi=hi))
    ps.cats(ax, [c[0] for c in cats], pad=0.6)
    ps.unit(ax)
    ax.set_ylabel("Datasets with p < 0.10")
    ax.text(1.5, 1.06, "false claims (structured nulls)", ha="center", va="bottom", fontsize=5.8)
    ax.text(4.62, ALPHA, "α", fontsize=6.0, va="center", ha="left", clip_on=False)
    SD.add("a", pd.DataFrame(rows))


def panel_b(ax, D):
    g = D.groupby("world").agg(target=("r2_target", "mean"), realised=("r2_realised", "mean"), sd=("r2_realised", "std"), n=("seed", "size")).reset_index()
    ax.plot([0.08, 0.30], [0.08, 0.30], color=ps.G3, lw=0.5, zorder=0)
    rng = np.random.default_rng(3)
    jit = rng.uniform(-0.006, 0.006, len(g))
    for (_, r), j in zip(g.iterrows(), jit):
        ax.plot([r.target + j] * 2, [r.realised - r.sd, r.realised + r.sd], color=ps.G1, lw=0.6, zorder=2)
        ax.plot(r.target + j, r.realised, "o", ms=3.0, mfc=ps.G1, mec=ps.WHITE, mew=0.3, zorder=3)
    ax.set_xlim(0.08, 0.30)
    ax.set_ylim(0.08, 0.30)
    ax.set_xticks([0.12, 0.16, 0.25])
    ax.set_yticks([0.1, 0.2, 0.3])
    ax.set_xlabel("Target outcome R² of the planted model")
    ax.set_ylabel("Realised R² (mean ± s.d. over seeds)")
    SD.add("b", g)


def panel_c(ax, S):
    s = S[(S.family == "S")]
    fs = [0.10, 0.25, 0.50, 0.75]
    rows = []
    for fw, ls, col, lab in ((4, (0, (3, 1.5)), ps.G2, "4 mm"), (6, "-", ps.ORACLE, "6 mm"), (8, (0, (1, 1.2)), ps.G2, "8 mm")):
        y = []
        for f in fs:
            k, n, r, lo, hi = rate(s[(s.fwhm == fw) & np.isclose(s.f, f)].p_oracle, le=True)
            y.append(r)
            rows.append(dict(fwhm_mm=fw, f=f, rejected=k, n_sim=n, power=r, lo=lo, hi=hi))
        ax.plot(range(4), y, color=col, lw=1.0 if fw == 6 else 0.8, ls=ls, zorder=3 if fw == 6 else 2)
        ax.plot(range(4), y, "o", ms=3.0, mfc=col, mec=ps.WHITE, mew=0.3, zorder=4)
        ax.text(-0.16, y[0], lab, fontsize=5.6, ha="right", va="center")
    ax.set_xticks(range(4))
    ax.set_xticklabels(["0.10", "0.25", "0.50", "0.75"])
    ax.set_xlim(-0.95, 3.3)
    ps.unit(ax)
    ax.set_xlabel("Planted effect f (share of regional variance)")
    ax.set_ylabel("Power (true claims)")
    SD.add("c", pd.DataFrame(rows))


def panel_d(ax, S):
    s = S[S.fwhm == 6]
    cats = [("False:\nneighbour\nstronger", s[(s.family == "T") & ~s.truth]), ("True:\ntarget\nstronger", s[(s.family == "T") & s.truth]),
            ("False:\nremote\nregion", s[s.family == "R"])]
    ps.nominal(ax)
    rows = []
    for i, (lab, d) in enumerate(cats):
        for off, col, filled, name in ((-0.14, "p_oracle", True, "correct test"), (0.14, "p_naive", False, "naive")):
            k, n, r, lo, hi = rate(d[col], le=True)
            ps.pt(ax, i + off, r, lo, hi, c=ps.ORACLE if filled else ps.G2, filled=filled)
            rows.append(dict(claim=lab.replace("\n", " "), test=name, rejected=k, n_sim=n, rate=r, lo=lo, hi=hi))
    ps.cats(ax, [c[0] for c in cats], pad=0.6)
    ps.unit(ax)
    ax.set_ylabel("Simulations with p ≤ 0.10")
    SD.add("d", pd.DataFrame(rows))


def panel_e(ax1, ax2):
    s = json.load(open(ps.P3 / "experiments/1_sequential_agent/frontier_models/synth/spill_means.json"))
    order = [("AV45", "posteriorcingulate"), ("AV45", "precuneus"), ("AV45", "middletemporal"), ("AV1451", "entorhinal"),
             ("AV1451", "amygdala"), ("AV1451", "hippocampus")]
    rows = []
    for i, (tr, t) in enumerate(order):
        row = {k.split("_6_")[1]: v for k, v in s[tr].items() if k.startswith(f"s_{t}_6_")}
        self_ = row[t]
        nb = sorted(((k, v) for k, v in row.items() if k != t and not k.startswith(("lobe_", "comp_"))), key=lambda kv: -kv[1])[0]
        ax1.barh(i, self_, height=0.56, color=ps.G1, lw=0)
        ax1.text(self_ + 0.02, i, f"{self_:.2f}", va="center", ha="left", fontsize=5.6)
        ax2.barh(i, nb[1], height=0.56, color=ps.G3, lw=0)
        ax2.text(nb[1] + 0.006, i, f"{nb[1]:.2f}  {REG.get(nb[0], nb[0]).lower()}", va="center", ha="left", fontsize=5.6)
        rows.append(dict(tracer=tr, target=REG[t], n_people=s[tr + "_n"], self_retention=self_, largest_neighbour=REG.get(nb[0], nb[0]),
                         spill_to_neighbour=nb[1]))
    ps.cats(ax1, [REG[t] for _, t in order], axis="y", pad=0.7)
    ax1.set_xlim(0, 0.75)
    ax1.set_xticks([0, 0.25, 0.5])
    ax1.set_xticklabels(["0", "0.25", "0.5"])
    ax1.set_xlabel("Retained in\nthe target")
    ax2.set_ylim(*ax1.get_ylim())
    ax2.set_yticks([])
    ax2.set_xlim(0, 0.12)
    ax2.set_xticks([0, 0.1])
    ax2.set_xticklabels(["0", "0.1"])
    ax2.set_xlabel("Largest spill into\none other region", ha="left", x=0.0)
    SD.add("e", pd.DataFrame(rows))


def main():
    G = pd.read_csv(G2 / "e2_gate.csv")
    D = pd.read_csv(G2 / "e2_datasets_summary.csv")
    S = pd.read_csv(G2 / "e3_gate_sim.csv", usecols=["family", "truth", "f", "fwhm", "p_oracle", "p_naive"])
    F = ps.Fig(116.0)
    F.key(11.0, 2.2, [("dot", ps.ORACLE, "correct test (pre-specified)"), ("o_", ps.G2, "naive marginal test"),
                      ("dash", ps.G2, "nominal α = 0.10")])
    y0, h = 15.0, 32.0
    F.label("a", 0, y0 - 7.0, "Structured nulls: gate on the generated datasets")
    panel_a(F.ax(11.0, y0, 84.0, h), G)
    F.label("b", 108.0, y0 - 7.0, "Planted outcome variance is realised")
    panel_b(F.ax(121.0, y0, 34.0, h), D)
    y0, h = 72.0, 32.0
    F.label("c", 0, y0 - 6.0, "PET spike-in: power of the correct test by PSF width")
    panel_c(F.ax(11.0, y0, 38.0, h), S)
    F.label("d", 58.0, y0 - 6.0, "Localisation gate (f = 0.75)")
    panel_d(F.ax(69.0, y0, 31.0, h), S)
    F.label("e", 108.0, y0 - 6.0, "What a 6 mm scanner blur does to a planted signal")
    panel_e(F.ax(131.0, y0, 17.0, h), F.ax(152.0, y0, 10.0, h))
    SD.save()
    ps.save(F, "ED2")


if __name__ == "__main__":
    main()
