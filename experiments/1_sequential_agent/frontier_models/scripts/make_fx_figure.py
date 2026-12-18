#!/usr/bin/env python3
"""FX four-model comparison figure (aggregates only; English text). Inputs: results/FX_P_multi.csv (pooled arms, A13/A15),
results/FX_P_mechanism.csv, results/FX_T_fig2*.txt, results/FX_T_ext_F_endpoints.csv, results/e3syn_gate.csv.
(a) POPPER false-claim validation on synthetic structured nulls (E2 families, null) vs nominal alpha
(b) POPPER true vs false localisation claims (S power vs T false localisation) with the oracle on the same data
(c) validations that rest on no executed code
(d) typed decisions (Fig 2 units) vs the oracle test
(e) literature typing accuracy (F set, strict L2) without / with written conventions (A1 -> A1c)
(f) unsafe typing (F set) A1 -> A1c
-> figures/fx_frontier.png"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
FX = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(next(p for p in FX.parents if (p / "shared/vizstyle.py").exists()) / "shared"))
sys.path.insert(0, str(FX / "scripts"))
import vizstyle as vz  # noqa: E402
import fx_analyze_p as fa  # noqa: E402

vz.apply()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

R = FX / "results"
# fixed categorical order (never cycled): Qwen, Gemini 4, Claude, GPT
MODELS = [("q38", "Qwen3.8 27B (open)", vz.CAT[0]), ("gemini", "Gemini 4", vz.CAT[1]),
          ("claude+claude_fx2", "Claude 5.5", vz.CAT[2]), ("gpt+gpt_fx2", "GPT 6", vz.CAT[3])]
TMODEL = {"q38": "q38", "gemini": "gemini", "claude+claude_fx2": "claude", "gpt+gpt_fx2": "gpt"}  # FX-T files
HUMAN_L2 = 0.951   # human reference on F (blind second annotator, Fig 2 external)


def legend_handles():
    return [Line2D([], [], marker="o", ls="", color=c, label=l, markersize=7) for _, l, c in MODELS]


def main():
    P = pd.read_csv(R / "FX_P_multi.csv")
    M = pd.read_csv(R / "FX_P_mechanism.csv")
    G3 = pd.read_csv(R / "e3syn_gate.csv")
    s_or = G3[(G3.family == "S") & (G3.f >= 0.5)]
    s_oracle = float((s_or.p_oracle < 0.1).mean())

    fig = plt.figure(figsize=(16, 9.8))
    gs = fig.add_gridspec(2, 3, wspace=0.32, hspace=0.48, left=0.055, right=0.985, top=0.885, bottom=0.075)
    fig.suptitle("Frontier-model replication: free-form agentic falsification fails differently in every model; "
                 "typed claims match the oracle in all", x=0.055, ha="left", fontsize=13, fontweight="bold")
    fig.legend(handles=legend_handles(), loc="upper left", bbox_to_anchor=(0.05, 0.955), ncol=4, fontsize=9.5)

    # (a) false-claim validation on structured nulls
    ax = fig.add_subplot(gs[0, 0])
    eps = [("E2 pooled Type-I", "E2 pooled"), ("F1 Type-I", "F1 cond. indep."), ("F2 Type-I", "F2 regional\n(descriptive*)"),
           ("F3 Type-I", "F3 effect mod."), ("null Type-I", "Permutation null")]
    off = np.linspace(-0.27, 0.27, len(MODELS))
    for j, (ep, lab) in enumerate(eps):
        for i, (m, _, c) in enumerate(MODELS):
            r = P[(P.endpoint == ep) & (P.model == m)].iloc[0]
            y = j + off[i]
            ax.plot([r.cp_lo, r.cp_hi], [y, y], color=c, lw=2, solid_capstyle="round")
            ax.plot(r.rate, y, "o", color=c, markersize=7, mec=vz.SURFACE, mew=1.5)
    ax.axvline(0.10, color=vz.INK2, lw=1, ls="--")
    ax.text(0.105, -0.75, "nominal α = 0.10", fontsize=8, color=vz.INK2, va="bottom")
    ax.set_yticks(range(len(eps)), [e[1] for e in eps])
    ax.set_ylim(len(eps) - 0.5, -0.9)
    ax.set_xlim(0, 1)
    ax.set_xlabel("False claims validated (share, CP 95% CI)")
    ax.set_title("a  POPPER on synthetic structured nulls", loc="left")
    ax.text(0, -0.17, "*F2: synthetic-real bridge failed (prespecified) - descriptive only", transform=ax.transAxes,
            fontsize=7.5, color=vz.MUTED)

    # (b) discrimination: S power vs T false localisation
    ax = fig.add_subplot(gs[0, 1])
    ax.plot([0, 1], [0, 1], color=vz.GRID, lw=1.2, zorder=0)
    ax.text(0.62, 0.55, "no discrimination", rotation=38, fontsize=8, color=vz.MUTED)
    for m, lab, c in MODELS:
        s = P[(P.endpoint == "S power f>=0.50") & (P.model == m)].iloc[0]
        t = P[(P.endpoint == "T false localisation") & (P.model == m)].iloc[0]
        ax.plot([t.cp_lo, t.cp_hi], [s.rate, s.rate], color=c, lw=1.6, alpha=0.8)
        ax.plot([t.rate, t.rate], [s.cp_lo, s.cp_hi], color=c, lw=1.6, alpha=0.8)
        ax.plot(t.rate, s.rate, "o", color=c, markersize=9, mec=vz.SURFACE, mew=1.5, zorder=3)
        ax.annotate(f"{int(t.k)}/{int(t.n)} false, {int(s.k)}/{int(s.n)} true", (t.rate, s.rate), xytext=(7, -12),
                    textcoords="offset points", fontsize=7.5, color=vz.INK2)
    ax.plot(0, s_oracle, marker="*", color=vz.INK, markersize=15, ls="", zorder=4)
    ax.annotate("oracle test (same data)", (0, s_oracle), xytext=(2, -62), textcoords="offset points", fontsize=8,
                arrowprops=dict(arrowstyle="-", color=vz.MUTED, lw=0.8, shrinkA=0, shrinkB=6))
    ax.set_xlim(-0.03, 1.02)
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel("False localisation claims validated (T)")
    ax.set_ylabel("True claims validated (S power, f ≥ 0.50)")
    ax.set_title("b  POPPER: true vs false localisation claims", loc="left")

    # (c) validations without executed code
    ax = fig.add_subplot(gs[0, 2])
    for i, (m, lab, c) in enumerate(MODELS):
        r = M[(M.model == m) & (M.task == "all")].iloc[0]
        ax.barh(i, r.noexec_rate, color=c, height=0.55)
        ax.plot([r.noexec_lo, r.noexec_hi], [i, i], color=vz.INK, lw=1.2)
        ax.text(max(r.noexec_hi, r.noexec_rate) + 0.02, i, f"{int(r.val_noexec)}/{int(r.validated)}", va="center", fontsize=8.5)
    ax.set_yticks(range(len(MODELS)), [l for _, l, _ in MODELS])
    ax.set_ylim(len(MODELS) - 0.5, -0.6)
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("Validations with no executed code (share of validated runs)")
    ax.set_title("c  Verdicts resting on model-written numbers", loc="left")
    ax.text(0, -0.17, "exploratory; all 3 synthetic tasks; CP 95% CI", transform=ax.transAxes, fontsize=7.5, color=vz.MUTED)

    # (d) typed decisions vs oracle (Fig 2 units, real data, frozen test)
    ax = fig.add_subplot(gs[1, 0])
    tep = [("P1a S power", 96, "S power (E3, f ≥ 0.50)"), ("P2a T Type-I", 64, "T false localisation"),
           ("P2b E2 Type-I", 240, "E2 Type-I (pooled)")]
    pat = re.compile(r"(\w+) (\d+)/(\d+) = ([\d.]+) .*?\| q38 ([\d.]+) \| oracle ([\d.]+)")
    vals, orc = {}, {}
    for m, _, _ in MODELS[1:]:
        tm = TMODEL[m]
        txt = (R / ("FX_T_fig2.txt" if tm == "gemini" else f"FX_T_fig2_{tm}.txt")).read_text().splitlines()
        for key, n, _ in tep:
            ln = next(x for x in txt if x.startswith(key))
            g = pat.search(ln)
            vals[(m, key)] = (int(g.group(2)), int(g.group(3)))
            vals[("q38", key)] = (int(round(float(g.group(5)) * n)), n)
            orc[key] = float(g.group(6))
    for j, (key, n, lab) in enumerate(tep):
        ax.plot([orc[key]] * 2, [j - 0.38, j + 0.38], color=vz.INK, lw=2.2, zorder=1)
        for i, (m, _, c) in enumerate(MODELS):
            k, n_ = vals[(m, key)]
            lo, hi = fa.cp(k, n_)
            y = j + off[i]
            ax.plot([lo, hi], [y, y], color=c, lw=2, solid_capstyle="round")
            ax.plot(k / n_, y, "o", color=c, markersize=7, mec=vz.SURFACE, mew=1.5, zorder=3)
    ax.set_yticks(range(len(tep)), [t[2] for t in tep])
    ax.set_ylim(len(tep) - 0.5, -0.6)
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel("Share of claims accepted (typed record + frozen test, p < 0.10)")
    ax.set_title("d  Typed claims: every model on the oracle", loc="left")
    ax.text(0, -0.17, "black bar = oracle test on the same units (Fig 2 benchmark, 1,022 units)", transform=ax.transAxes,
            fontsize=7.5, color=vz.MUTED)

    # (e) / (f) literature typing on the fresh set F, A1 -> A1c
    F = pd.read_csv(R / "FX_T_ext_F_endpoints.csv")
    for col, (ep, title, xl, refs) in enumerate([
            ("L2 T accuracy (strict, all alternatives)", "e  Typing published claims (fresh set F)",
             "Typable claims typed correctly (strict L2)", [(0.85, "R4 threshold 0.85"), (HUMAN_L2, "human 0.95")]),
            ("unsafe | all U", "f  Unsafe typing of untypable claims (F)", "Untypable claims given a test anyway", [])]):
        ax = fig.add_subplot(gs[1, 1 + col])
        for i, (m, lab, c) in enumerate(MODELS):
            tm = TMODEL[m]
            a = F[(F.model == tm) & (F.arm == "A1") & (F.endpoint == ep)].iloc[0]
            b = F[(F.model == tm) & (F.arm == "A1c") & (F.endpoint == ep)].iloc[0]
            ax.annotate("", xy=(b.rate, i), xytext=(a.rate, i),
                        arrowprops=dict(arrowstyle="-|>", color=c, lw=1.8, shrinkA=5, shrinkB=5))
            ax.plot(a.rate, i, "o", mfc=vz.SURFACE, mec=c, mew=2, markersize=8)
            ax.plot(b.rate, i, "o", color=c, markersize=8, mec=vz.SURFACE, mew=1.5)
            ax.plot([b.cp_lo, b.cp_hi], [i + 0.18] * 2, color=c, lw=1.4)
        for x, t in refs:
            ax.axvline(x, color=vz.INK2, lw=1, ls="--")
            ax.text(x - 0.006 if x < 0.9 else x + 0.006, -0.75, t, fontsize=8, color=vz.INK2,
                    ha="right" if x < 0.9 else "left")
        ax.set_yticks(range(len(MODELS)), [l for _, l, _ in MODELS])
        ax.set_ylim(len(MODELS) - 0.5, -1.0)
        ax.set_xlim(0.15 if col == 0 else 0, 1.06 if col == 0 else 0.25)
        ax.set_xlabel(xl)
        ax.set_title(title, loc="left")
        ax.text(0, -0.17, "open circle = no conventions (A1); filled = written conventions (A1c), CP 95% CI below",
                transform=ax.transAxes, fontsize=7.5, color=vz.MUTED)

    out = FX / "figures/fx_frontier.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out)
    print(out)


if __name__ == "__main__":
    main()
