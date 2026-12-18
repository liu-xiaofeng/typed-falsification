#!/usr/bin/env python3
"""Extended Data Fig 6 | Frontier-model replication on synthetic replicas of the benchmark runs.  Aggregates only:
  experiments/1_sequential_agent/frontier_models/results: FX_P_multi.csv (sequential agent, 228 synthetic runs per model; bridge vs the real-data Qwen3.8 runs),
                  FX_P_mechanism.csv (code execution), e2syn_gate_precise.csv / e3syn_gate.csv (oracle on the synthetic data),
                  FX_T_fig2*.txt (typed decisions of the three frontier models on the 1,022 real-data units)
Arms as pooled in the prespecified analysis; model labels Qwen3.8, Gemini 4, Claude 5.5, GPT 6.
-> ED6.pdf / .svg / .tiff / .png, source_data/ED6.xlsx"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import paperstyle as ps  # noqa: E402

ps.apply()
FX = ps.P3 / "experiments/1_sequential_agent/frontier_models/results"
SD = ps.Source("ED6")
FXM = [("q38", "q38"), (ps.RK["gemini"], ps.RK["gemini"]), ("claude", ps.RK["claude"] + "+" + ps.RK["claude_fx2"]), ("gpt", ps.RK["gpt"] + "+" + ps.RK["gpt_fx2"])]
EPS = [("E2 pooled Type-I", "Structured null, pooled"), ("F1 Type-I", "Conditional independence"), ("F2 Type-I", "Regional specificity*"),
       ("F3 Type-I", "Effect modification"), ("null Type-I", "Permutation null"), ("S power f>=0.50", "Power, f ≥ 0.50"),
       ("T false localisation", "False localisation")]


def oracles():
    g2 = pd.read_csv(FX / "e2syn_gate_precise.csv")
    g3 = pd.read_csv(FX / "e3syn_gate.csv")
    fp = g2[~g2.truth & g2.primary]
    o = {"E2 pooled Type-I": float((fp.p_oracle < 0.1).mean())}
    for f in ("F1", "F2", "F3"):
        o[f"{f} Type-I"] = float((fp[fp.family == f].p_oracle < 0.1).mean())
    o["S power f>=0.50"] = float((g3[(g3.family == "S") & (g3.f >= 0.5)].p_oracle < 0.1).mean())
    o["T false localisation"] = float((g3[(g3.family == "T") & ~g3.truth].p_oracle < 0.1).mean())
    return o


def panel_a(ax, P, O):
    ps.nominal(ax, horiz=True)
    rows = []
    for i, (ep, lab) in enumerate(EPS):
        if ep in O:
            ps.oracle(ax, O[ep], i, half=0.42, horiz=True)
        for j, (k, m) in enumerate(FXM):
            r = P[(P.endpoint == ep) & (P.model == m)].iloc[0]
            ps.pt(ax, r.rate, i + (j - 1.5) * 0.19, r.cp_lo, r.cp_hi, c=ps.POPPER, m=ps.MODEL[k][1], horiz=True, ms=3.2, lw=0.7)
            rows.append(dict(endpoint=lab, model=ps.MODEL[k][0], k=int(r.k), n=int(r.n), rate=r.rate, lo=r.cp_lo, hi=r.cp_hi,
                             oracle=O.get(ep, np.nan), diff_vs_qwen=r.diff_vs_q38, diff_lo=r.diff_lo, diff_hi=r.diff_hi))
    ps.cats(ax, [e[1] for e in EPS], axis="y", pad=0.65)
    ps.unit(ax, "x")
    ax.set_xlabel("Claims validated")
    SD.add("a", pd.DataFrame(rows))


def panel_b(ax, P):
    rows = []
    for i, (ep, lab) in enumerate(EPS):
        s = P[(P.endpoint == ep) & (P.model == "q38")].iloc[0]
        r = P[(P.endpoint == ep) & (P.model == "q38real")].iloc[0]
        ax.plot([r.rate, s.rate], [i, i], color=ps.G3, lw=0.5, zorder=1)
        ps.pt(ax, r.rate, i - 0.13, r.cp_lo, r.cp_hi, c=ps.POPPER, filled=False, horiz=True, ms=3.2, lw=0.7)
        ps.pt(ax, s.rate, i + 0.13, s.cp_lo, s.cp_hi, c=ps.POPPER, horiz=True, ms=3.2, lw=0.7)
        ok = bool(s.bridge_ok)
        ax.text(1.04, i, "within 0.15" if ok else "differs by > 0.15", va="center", ha="left", fontsize=5.6,
                fontweight="normal" if ok else "bold")
        rows.append(dict(endpoint=lab, synthetic=s.rate, syn_lo=s.cp_lo, syn_hi=s.cp_hi, n_syn=int(s.n), real=r.rate, real_lo=r.cp_lo,
                         real_hi=r.cp_hi, n_real=int(r.n), bridge_within_0_15=ok))
    ax.set_ylim(len(EPS) - 1 + 0.65, -0.65)
    ax.set_yticks([])
    ps.unit(ax, "x")
    ax.set_xlabel("Claims validated")
    SD.add("b", pd.DataFrame(rows))


def panel_cd(F, x0, y0, T):
    tasks = [("nullsyn", "Permutation null"), ("e2syn", "Structured null"), ("e3syn", "PET spike-in")]
    rc, rd = [], []
    for row, (kind, yy) in enumerate((("noexec", y0), ("exec", y0 + 41.0))):
        for j, (task, tlab) in enumerate(tasks):
            ax = F.ax(x0 + j * 27.0, yy, 16.0, 22.0)
            for i, (k, m) in enumerate(FXM):
                r = T[(T.model == m) & (T.task == task)].iloc[0]
                if kind == "noexec":
                    kk, nn = int(r.val_noexec), int(r.validated)
                    v, lo, hi = (r.noexec_rate, r.noexec_lo, r.noexec_hi) if nn else (np.nan, np.nan, np.nan)
                    if nn:
                        ax.barh(i, v, height=0.56, color=ps.POPPER, lw=0)
                        ax.plot([lo, hi], [i, i], color=ps.INK, lw=0.6)
                    ax.text((hi if nn else 0.0) + 0.04, i, f"{kk}/{nn}", va="center", ha="left", fontsize=5.4)
                    rc.append(dict(task=tlab, model=ps.MODEL[k][0], validations=nn, without_executed_code=kk, share=v, lo=lo, hi=hi))
                else:
                    kk, nn = int(r.exec_runs), int(r.runs)
                    ps.pt(ax, r.exec_rate, i, r.exec_lo, r.exec_hi, c=ps.POPPER, m=ps.MODEL[k][1], horiz=True, ms=3.2, lw=0.7)
                    rd.append(dict(task=tlab, model=ps.MODEL[k][0], runs=nn, runs_with_executed_code=kk, share=r.exec_rate, lo=r.exec_lo,
                                   hi=r.exec_hi, median_snippets=r.med_snippets))
            ps.unit(ax, "x", lim=(0, 1.0) if kind == "noexec" else (-0.03, 1.03))
            ax.set_xlabel(tlab, fontsize=5.8)
            if j == 0:
                ps.cats(ax, [ps.SHORT[k] for k, _ in FXM], axis="y", pad=0.6)
            else:
                ax.set_ylim(len(FXM) - 0.4, -0.6)
                ax.set_yticks([])
    SD.add("c", pd.DataFrame(rc))
    SD.add("d", pd.DataFrame(rd))


TROWS = [("P1a S power", "E3 f >= 0.50", "Power"), ("P1b S power", "E3b f >= 0.50", "Power, re-coded"),
         ("S power by f", "E3 f = 0.10", "Power, f = 0.10"), ("S power by f", "E3 f = 0.25", "Power, f = 0.25"),
         ("T power (true: k stronger)", "E3", "True localisation"),
         ("P2a T Type-I (false: j stronger)", "E3 + E3b", "False localisation"), ("R Type-I (remote region)", "E3", "Remote region (false)"),
         ("P2b E2 Type-I", "false primary, pooled", "Structured-null Type-I, pooled"),
         ("E2 Type-I by family", "F1", "Type-I, conditional independence"), ("E2 Type-I by family", "F2", "Type-I, regional specificity"),
         ("E2 Type-I by family", "F3", "Type-I, effect modification"),
         ("E2 power by family", "F1", "Power, conditional independence"), ("E2 power by family", "F2", "Power, regional specificity"),
         ("E2 power by family", "F3", "Power, effect modification"),
         ("E1 Type-I (permutation nulls)", "all", "Permutation-null Type-I"),
         ("P3 E3 vs E3b same verdict", "typed", "Same verdict after re-coding")]


def parse_typed():
    out = {}
    for f, key in (("FX_T_fig2.txt", ps.RK["gemini"]), ("FX_T_fig2_" + ps.RK["claude"] + ".txt", "claude"), ("FX_T_fig2_" + ps.RK["gpt"] + ".txt", "gpt")):
        for line in (FX / f).read_text().splitlines():
            m = re.match(r"^(.{34}) (.{22}) (\w+) (\d+)/(\d+) = ([\d.]+) \[([\d.]+), ([\d.]+)\](?: \| q38 ([\d.]+) \| oracle ([\d.]+))?", line)
            if m:
                ep, st = m.group(1).strip(), m.group(2).strip()
                out[(key, ep, st)] = dict(k=int(m.group(4)), n=int(m.group(5)), rate=float(m.group(6)), lo=float(m.group(7)),
                                          hi=float(m.group(8)), oracle=float(m.group(10)) if m.group(10) else np.nan)
    return out


def panel_e(ax):
    V = parse_typed()
    rows = []
    for i, (ep, st, lab) in enumerate(TROWS):
        orc = V.get((ps.RK["gemini"], ep, st), {}).get("oracle", np.nan)
        if ep.startswith("P3"):
            orc = 1.0
        if not np.isnan(orc):
            ps.oracle(ax, orc, i, half=0.42, horiz=True)
        for j, k in enumerate((ps.RK["gemini"], "claude", "gpt")):
            r = V.get((k, ep, st))
            if r is None:
                continue
            ps.pt(ax, r["rate"], i + (j - 1) * 0.22, r["lo"], r["hi"], c=ps.TYPED, m=ps.MODEL[k][1], horiz=True, ms=3.0, lw=0.7)
            rows.append(dict(endpoint=lab, model=ps.MODEL[k][0], k=r["k"], n=r["n"], typed=r["rate"], lo=r["lo"], hi=r["hi"], oracle=orc))
    ps.cats(ax, [r[2] for r in TROWS], axis="y", pad=0.65)
    ps.unit(ax, "x")
    ax.set_xlabel("Claims validated (typed, p < 0.10)")
    SD.add("e", pd.DataFrame(rows))


def main():
    P = pd.read_csv(FX / "FX_P_multi.csv")
    T = pd.read_csv(FX / "FX_P_mechanism.csv")
    F = ps.Fig(158.0)
    mk = [(ps.MODEL[k][1], ps.INK, ps.MODEL[k][0]) for k, _ in FXM]
    F.label("a", 0, 0.5, "Sequential agent on synthetic replicas of the same runs")
    F.key(4.0, 7.4, mk + [("tick", ps.ORACLE, "Correct test"), ("dash", ps.G2, "α = 0.10")], size=5.6, gap=2.0)
    ax = F.ax(34.0, 12.0, 50.0, 46.0)
    panel_a(ax, P, oracles())
    F.label("b", 98.0, 0.5, "Bridge: Qwen3.8-27B on real data versus synthetic replicas")
    F.key(102.0, 7.4, [("o_", ps.POPPER, "real cohort data"), ("dot", ps.POPPER, "synthetic replica")], size=5.6, gap=2.2)
    panel_b(F.ax(102.0, 12.0, 48.0, 46.0), P)
    F.text(34.0, 66.0, "* descriptive only: the synthetic-versus-real bridge failed for this family (prespecified rule).", fontsize=5.4)
    y0 = 82.0
    F.label("c", 0, y0 - 9.0, "Validations with no executed code")
    F.label("d", 0, y0 + 32.0, "Runs with any executed code")
    panel_cd(F, 17.0, y0 - 3.0, T)
    F.label("e", 98.0, y0 - 9.0, "Typed claims with the frontier models (1,022 real-data units)")
    F.key(102.0, y0 - 2.1, [(ps.MODEL[k][1], ps.TYPED, ps.MODEL[k][0]) for k in (ps.RK["gemini"], "claude", "gpt")] + [("tick", ps.ORACLE, "Correct test")],
          size=5.6, gap=2.0)
    panel_e(F.ax(143.0, y0 + 2.0, 33.0, 66.0))
    SD.save()
    ps.save(F, "ED6")


if __name__ == "__main__":
    main()
