#!/usr/bin/env python3
"""Fig 2 (new, 2026-12-02) | Why the sequential agent errs.

Split from the former Fig. 1 (panels g-i) after the mechanism analysis (experiments/1_sequential_agent/decisive_subtest/provenance/prespecified_MECH.txt, frozen
2026-12-02; placement rule section 5: M1 to the main figure, Ville curves and fingerprints to Extended Data Fig. 5).
  a  principle schematic (Proposition 1): illustrative values only
  b  evidence paths, Alzheimer's imaging, Qwen3.8-27B (experiments/1_sequential_agent/decisive_subtest/results/MECH_paths.csv, set 'AD q38')       [M1]
  c  field ablation: the correct record compiled with one field removed, no model (former Fig. 1h; make_fig1.panel_h)
  d  the correct specification given to both agents (former Fig. 1i; make_fig1.panel_i)
Aggregates of agent outputs only; no participant-level data.
-> Fig2.pdf / .svg / .tiff / .png and source_data/Fig2.xlsx"""
import importlib.util
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paperstyle as ps  # noqa: E402

ps.apply()
from schem import arrow, box, txt  # noqa: E402
import schem6  # noqa: E402

SD = ps.Source("Fig2")
MR = ps.P3 / "experiments/1_sequential_agent/decisive_subtest/results"


class Remap:
    def __init__(self, sd, m):
        self.sd, self.m = sd, m

    def add(self, panel, df):
        self.sd.add(self.m.get(panel, panel), df)


spec = importlib.util.spec_from_file_location("fig1mod", HERE / "make_fig1.py")
F1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(F1)
F1.SD = Remap(SD, {"h": "c", "i": "d"})
GREY, AMB, VIO = ps.KIND["shuffled"], ps.KIND["realistic"], ps.KIND["planted"]


# ======================================================================================================= a: principle
def meter(ax, x0, w, cy, level, col, lo=-1.0, hi=3.0, thr_label=True):
    """Accumulated evidence on a log scale: track, fill up to `level` (log10 E), threshold E = 10."""
    X = lambda v: x0 + (v - lo) / (hi - lo) * w  # noqa: E731
    box(ax, x0, cy - 1.2, w, 2.4, fc=ps.G5, ec=ps.G3, lw=0.4, r=1.2, z=3)
    box(ax, x0, cy - 1.2, X(level) - x0, 2.4, fc=col, ec="none", r=1.2, z=4)
    ax.plot([X(1.0)] * 2, [cy - 2.4, cy + 2.4], color=ps.INK, lw=0.9, zorder=6, solid_capstyle="butt")
    if thr_label:
        txt(ax, X(1.0), cy + 3.7, "E = 10", size=5.2, bold=True)
    return X


def pchip(ax, cx, cy, s, col, filled=False, w=9.6, h=4.6):
    box(ax, cx - w / 2, cy - h / 2, w, h, fc=col if filled else ps.WHITE, ec=col, lw=0.7, r=0.9, z=4)
    txt(ax, cx, cy - 0.05, s, size=5.2, bold=filled, color=ps.WHITE if filled else ps.INK, z=6)


def principle(ax, W=176.5, H=38.0):
    lanes = [(20.5, GREY, "Shuffled data", "the null of every outcome-association sub-test shown here is true",   # 12-17: precise
              ["0.41", "0.73", "0.18", "0.56", "0.09"], None, "Not supported", False, "0.52"),
             (0.0, AMB, "Realistic false claim", "the claim's null is true, but a tempting sub-test's null is false",
              ["0.38", "0.0004"], 1, "Supported", True, "0.41")]
    for y, col, title, sub, ps_, hot, verdict, bad, pcor in lanes:
        E = float(np.prod([0.5 * float(p) ** -0.5 for p in ps_]))       # e = kappa p^(kappa-1), kappa = 0.5
        level = np.log10(E)
        h = 17.5
        schem6.lane(ax, 0.0, y, W, h, col, title, sub=sub, fill=0.94)   # 12-03 (author): lighter lane backgrounds
        cy = y + 6.6
        txt(ax, 3.0, cy + 4.6, "P values of the sub-tests the agent chose", size=5.0, ha="left", color=ps.INK2)
        for i, s in enumerate(ps_):
            cx = 7.8 + i * 11.0
            if hot == i:
                pchip(ax, cx, cy, s, ps.POPPER, filled=True, w=11.0)
                txt(ax, cx + 6.8, cy, "one region alone", size=5.0, ha="left", color=ps.shade(ps.POPPER, 0.3), bold=True)
            else:
                pchip(ax, cx, cy, s, ps.tones(GREY)["deep"] if col == GREY else ps.tones(AMB)["deep"])
        arrow(ax, (60.5, cy), (66.0, cy), lw=0.6, ms=4)
        X = meter(ax, 68.0, 46.0, cy, level, GREY if col == GREY else ps.POPPER)
        txt(ax, 68.0, cy - 3.9, f"accumulated evidence E = {E:.1f} (log scale)" if col == GREY
            else f"one small P carries E to {E:.0f}, over 10",
            size=5.0, ha="left", color=ps.INK2 if col == GREY else ps.shade(ps.POPPER, 0.3), bold=col != GREY)
        arrow(ax, (116.5, cy), (121.0, cy), lw=0.6, ms=4)
        if bad:
            schem6.verdict(ax, 122.0, cy, 21.0, verdict, ps.POPPER, True)
            schem6.cross(ax, 146.2, cy, s=1.2)
        else:
            schem6.verdict(ax, 122.0, cy, 21.0, verdict, ps.INK, False)
            schem6.tick(ax, 146.4, cy, s=1.2, color=ps.INK)
        box(ax, 150.5, cy - 4.4, 24.5, 8.8, fc=ps.WHITE, ec=ps.INK, lw=0.6, r=1.0, z=4)
        txt(ax, 162.75, cy + 1.7, "correct test", size=5.2, bold=True, z=6)
        txt(ax, 162.75, cy - 1.9, f"P = {pcor}: not supported", size=5.0, z=6)


# ======================================================================================================= b: evidence paths
# v11 (R4): kinds as separate series follow the outcome logic - false claims warm, shuffled data grey
PATHSETS = [("shuffled", "Shuffled data", ps.KIND_SERIES["shuffled"]), ("realistic false", "Realistic false claims", ps.KIND_SERIES["realistic"]),
            ("false localisation", "False localisation", ps.KIND_SERIES["localisation"])]
YMAX = 4.0


def panel_b(F, x0, y0, w, h, gap):
    P = pd.read_csv(MR / "MECH_paths.csv")
    P = P[P.set == "AD q38"]
    summ = (MR / "MECH_summary.txt").read_text()
    one = re.search(r"realistic false, validated runs decided by ONE sub-test \(its e alone >= 10\): (\d+)/(\d+)", summ)
    # 12-17 (NMI round): the second question about the same supported runs, the blind review of the decisive sub-test
    # (experiments/1_sequential_agent/decisive_subtest/dx/results/DX_summary.txt, DX-1; Supplementary Note 2 gives the controls)
    dx = re.search(r"DX-1 \(primary\).*?: (\d+)/(\d+) = ", (ps.P3 / "experiments/1_sequential_agent/decisive_subtest/dx/results/DX_summary.txt").read_text())
    rng = np.random.default_rng(20261202)
    rows = []
    for j, (kind, title, col) in enumerate(PATHSETS):
        ax = F.ax(x0 + j * (w + gap), y0, w, h)
        t = ps.tones(col)
        d = P[P.kind == kind]
        nrun = d.run.nunique()
        nval = int(d.groupby("run").validated.first().sum())
        ax.axhspan(-1.7, 1.0, fc="#F8F9FA", ec="none", zorder=0)   # 12-03 (author): lighter
        for val in (False, True):
            for r, g in d[d.validated == val].groupby("run"):
                g = g.sort_values("k")
                jx = g.k.to_numpy() + rng.uniform(-0.16, 0.16)
                yv = np.clip(g.log10E.to_numpy(), -1.6, YMAX + 0.4)
                c = (t["deep"] if not ps.neutral(col) else ps.G1) if val else (ps.tint(col, 0.90) if not ps.neutral(col) else ps.G5)   # 12-03: lighter haze
                ax.plot(np.r_[0.0, jx], np.r_[0.0, yv], color=c, lw=0.55 if val else 0.35, alpha=0.85 if val else 0.9,
                        zorder=3 if val else 2, solid_joinstyle="round")
                if val:
                    top = g.log10E.iloc[-1] > YMAX
                    ax.plot(jx[-1], yv[-1], "^" if top else "o", ms=2.2, mfc=t["body"] if not ps.neutral(col) else ps.G2, mec=c,
                            mew=0.4, zorder=4, clip_on=False)
        ax.axhline(1.0, color=ps.INK, lw=0.7, ls=(0, (3, 2)), zorder=5)
        ax.set_xlim(-0.2, 5.4)
        ax.set_ylim(-1.7, YMAX + 3.2)          # 12-17: headroom for the two statements about the supported runs
        ax.set_xticks([0, 1, 2, 3, 4, 5])
        ax.set_yticks([-1, 0, 1, 2, 3, 4])
        if j == 0:
            ax.set_yticklabels(["0.1", "1", "10", "100", "1,000", "10,000"])
            ax.set_ylabel("Accumulated evidence E")
        else:
            ax.set_yticklabels([])
        ax.set_xlabel("Sub-test")
        ax.grid(True, axis="y", color=ps.GRID, lw=0.4, zorder=0)
        F.text(x0 + j * (w + gap) + 1.0, y0 - 1.2, title, fontsize=6.0, fontweight="bold", va="bottom",
               color=ps.INK if ps.neutral(col) else t["deep"])
        lab = f"{nval} of {nrun} supported"
        if kind == "realistic false":
            lab += f";\n{one.group(1)} of them by one sub-test"
        ax.text(0.03, 0.97, lab, transform=ax.transAxes, fontsize=5.6, va="top", ha="left", linespacing=1.05,
                color=ps.INK if ps.neutral(col) else t["deep"], fontweight="bold", zorder=6)
        if kind == "realistic false":
            assert int(dx.group(2)) == nval, (dx.group(0), nval)
            ax.annotate(f"blind review: in {dx.group(1)} the decisive sub-test\nomitted or changed a restriction", (0.03, 0.97),
                        xycoords="axes fraction", xytext=(0, -14.2), textcoords="offset points", fontsize=5.6, va="top", ha="left",
                        linespacing=1.05, color=t["deep"], zorder=6)
        if j == 2:
            ax.text(5.35, 1.0 - 0.12, "E = 10", fontsize=5.4, ha="right", va="top", zorder=6)
        rows.append(dict(test_bed=title, runs=nrun, supported=nval,
                         decided_by_one_subtest=int(one.group(1)) if kind == "realistic false" else None,
                         decisive_subtest_omitted_or_changed_restriction_blind_review=int(dx.group(1)) if kind == "realistic false" else None))
    SD.add("b", pd.DataFrame(rows))
    SD.add("b_paths", P[["kind", "run", "k", "log10E", "validated"]].reset_index(drop=True))


# ======================================================================================================= main
def main():
    F = ps.Fig(165.0)
    F.label("a", 0, 0.5, "A sub-test can be valid and still test a different hypothesis",
            sub="Illustrative values. The agent multiplies the evidence of its sub-tests and stops when E reaches 10.")
    principle(F.canvas(3.0, 8.5, 176.5, 38.0), 176.5, 38.0)
    y0, h = 62.0, 39.0                     # 12-17: 2 mm taller (headroom for the blind-review statement)
    F.label("b", 0, y0 - 9.5, "One sub-test carries most false verdicts",
            sub="Alzheimer's imaging, Qwen3.8-27B: evidence after each sub-test of every run; dark, supported runs; "
                "triangles, above 10,000")
    panel_b(F, 13.0, y0, 52.3, h, 4.5)
    y0, h = 127.5, 24.0
    F.label("c", 0, y0 - 11.5, "Dropping one restriction reproduces false support",   # 12-17 night: no "each failure"
            sub="no model: the record of the correct test compiled with one element removed")
    F1.panel_h(F, 3.5, y0, h, w=20.0, gap=2.5, lab=29.5)   # 12-02 (author): left edge with a and b
    F.label("d", 101.0, y0 - 11.5, "Given the test, the sequential agent still errs", sub="both agents given the correct specification")
    F1.panel_i(F, 101.0, y0, h, w=29.0, gap=4.0, lab=16.0)
    F.key(3.5, y0 + h + 7.2, [("tick", ps.ORACLE, "full record"), ("box", ps.tones(ps.KIND["realistic"])["body"], "realistic false claims"),
                               ("box", ps.tones(ps.KIND["planted"])["body"], "false localisation"),
                               ("box", ps.tones(ps.KIND_SERIES["shuffled"])["body"], "shuffled")], size=5.6, gap=1.8)   # v11 (R5)
    # 12-17: 'sequential, without it' (as in the legend) so that the key ends inside the page ('reference test' was clipped)
    F.key(101.0, y0 + h + 7.2, [("open", ps.POPPER, "sequential, without it"), ("dot", ps.POPPER, "sequential, given it"),
                                ("dot", ps.ONESHOT, "one-shot, given it"), ("tick", ps.ORACLE, "correct test")],
          size=5.4, gap=1.4)
    SD.save()
    ps.save(F, "Fig2")


if __name__ == "__main__":
    main()
