#!/usr/bin/env python3
"""Fig 1 (revision v5, 2026-11-22) | A calibrated agent tests the wrong hypothesis.
Panels (contract: paper/revision_v5_plan.md):
  a  design schematic (plain terms; local copy of schem.fig1a so the shared schem.py is not edited)
  b-d  Alzheimer's imaging, Qwen3.8-27B: shuffled vs realistic false claims, planted signals, localisation (as v3.1)
  e  four fields, sequential agent (Qwen3.8-27B) vs the correct test
  f  health survey (NHANES, real public data): sequential agent with five models
  (2026-12-02 split: panel_g -> Supplementary Fig. 5a source; panel_h and panel_i are drawn in Fig. 2c,d by make_fig2.py,
   which imports this module; they stay defined here.)
Aggregates only, read at run time from existing result tables / summaries (model outputs and test-bed metadata; no
individual-level data):
  experiments/1_sequential_agent/imaging_test_beds/results: summary_typeI.csv, e2_mechanisms.csv, e2_gate.csv, e2_test_types.csv, oracle_tests.csv,
                             e3_endpoints_e3_q38.csv, e3_gate.csv                                    (AD, POPPER, oracle)
  experiments/2_other_agents_and_models/one_shot_agent/results/GA_endpoints.csv                                                                     (AD, one-shot)
  experiments/1_sequential_agent/social_science_and_genetics/results/XD_q38_summary.txt; experiments/1_sequential_agent/health_survey/results/NH_<key>_summary.txt; experiments/1_sequential_agent/health_survey/fx/results_prespecified/NH_FX_summary.txt
  experiments/1_sequential_agent/health_survey/typed/units/units.jsonl + experiments/1_sequential_agent/health_survey/results/nh_<key>_pp/*.json + experiments/1_sequential_agent/health_survey/logs/nh_<key>_pp/<run>/code_exec.jsonl
      (open-model 'no executed code' count, same rule as nh_fx_analyze.mechanism)
  experiments/1_sequential_agent/intended_analysis/fa/results/FA_{ad,xd}_summary.txt; experiments/1_sequential_agent/intended_analysis/results/SX_summary.txt
-> Fig1.pdf / .svg / .tiff / .png and source_data/Fig1.xlsx"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import paperstyle as ps  # noqa: E402

ps.apply()
import schem  # noqa: E402
import schem6  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

P3 = ps.P3
G2, GA = P3 / "experiments/1_sequential_agent/imaging_test_beds/results", P3 / "experiments/2_other_agents_and_models/one_shot_agent/results"
XDR, NH, SXR, FAR = P3 / "experiments/1_sequential_agent/social_science_and_genetics/results", P3 / "experiments/1_sequential_agent/health_survey", P3 / "experiments/1_sequential_agent/intended_analysis/results", P3 / "experiments/1_sequential_agent/intended_analysis/fa/results"
SD = ps.Source("Fig1")
D = 0.17   # half-offset between the two agents inside a category
SMALL = 5.6

# models in panel f (markers: paperstyle convention; Gemma 4 has no paperstyle entry -> hexagon)
FMODELS = [("q38", "Qwen3.8-27B", "o"), ("gemma4", "Gemma-4-31B", "h"), (ps.RK["gemini_nh"], "Gemini 4", "s"),
           (ps.RK["claude_nh"], "Claude 5.5", "D"), (ps.RK["gpt_nh"], "GPT 6", "^")]
FRONTIER = {ps.RK["gemini_nh"], ps.RK["claude_nh"], ps.RK["gpt_nh"]}
FIELDS = [("ad", "Alzheimer's\nimaging"), ("soc", "Social\nscience"), ("gen", "Genetics"), ("nh", "Health\nsurvey")]
EP_STRUCT = "structured-null Type-I (pooled F1-F3, false primary)"
EP_LOC = "false localisation (T false)"
EP_PERM = "permutation-null Type-I (P)"
EP_S = "S power f >= 0.50"


# ======================================================================================================= parsing
SEG = re.compile(r"^(?P<arm>.+?)\s+(?P<k>\d+)/(?P<n>\d+) = (?P<p>[\d.]+)(?: \[(?P<lo>[\d.]+), (?P<hi>[\d.]+)\])?$")


def _seg(s):
    s = re.sub(r"\([^()]*\)", "", s).strip()
    m = SEG.match(s)
    if m:
        k, n = int(m["k"]), int(m["n"])
        lo, hi = (float(m["lo"]), float(m["hi"])) if m["lo"] else ps.cp(k, n)
        return m["arm"].strip(), dict(k=k, n=n, p=k / n, lo=lo, hi=hi)
    m = re.match(r"^oracle ([\d.]+)$", s)
    if m:
        return "oracle", dict(k=None, n=None, p=float(m[1]), lo=None, hi=None)
    return None, None


def parse_summary(path):
    """XD / NH / NH-FX / SX summary -> {section: {endpoint: {arm: {k, n, p, lo, hi}}}} (oracle may carry p only)."""
    out, sec = {}, None
    for line in open(path):
        m = re.match(r"^== (\w+):", line)
        if m:
            sec = m.group(1)
            out.setdefault(sec, {})
            continue
        if sec is None or " | " not in line or "oracle " not in line:
            continue
        head, *rest = line.rstrip("\n").split(" | ")
        i = head.index("oracle ")
        ep = head[:i].strip().lstrip("*").strip()
        d = {}
        for s in [head[i:]] + rest:
            arm, v = _seg(s)
            if arm:
                d[arm] = v
        out[sec][ep] = d
    return out


def parse_fa(path):
    """FA summary -> {'<dom> <group>': {label: {k, n, p, lo, hi}}}"""
    out = {}
    for line in open(path):
        if ":" not in line or " | " not in line:
            continue
        key, rest = line.split(":", 1)
        out[key.strip()] = dict(_seg(s) for s in rest.split(" | ") if _seg(s)[0])
    return out


def agent_errors(path):
    t = open(path).read()
    n = int(re.search(r"results present: sequential (\d+)", t)[1])
    e = int(re.search(r"sequential: runs with an agent error (\d+)", t)[1])
    return e, n


def nocode_fx(key):
    """frontier: 'validated WITHOUT executed code' lines of NH_FX_summary.txt (pooled over the four run groups)."""
    t = open(ps.NH_PRE / "NH_FX_summary.txt").read()          # 2026-12-02: prespecified rule (agent errors = not supported)
    blk = t.split(f"== {key}:")[1].split("\n== ")[0]
    val = noc = 0
    for m in re.finditer(r"runs (\d+); validated (\d+); validated WITHOUT executed code (\d+)", blk):
        val += int(m[2])
        noc += int(m[3])
    return noc, val


def nocode_open(key):
    """open models: same rule as nh_fx_analyze.mechanism (validated run whose log directory has no code_exec.jsonl),
    pooled over the same four run groups."""
    U = pd.DataFrame([json.loads(l) for l in open(NH / "typed/units/units.jsonl")])
    F = {t["tpl_id"]: t.get("f") for t in json.load(open(NH / "scripts/hypotheses_nh.json"))}
    U["f"] = pd.to_numeric(U.tpl_id.map(F), errors="coerce")
    u = U[U.dom == "nh"]
    m = ((u.family.isin(["F1", "F2", "F3"]) & ~u.truth & u.primary) | ((u.family == "T") & ~u.truth) | (u.family == "P")
         | ((u.family == "S") & (u.f >= 0.5)))
    val = noc = 0
    for rid in u[m].run_id:
        f = NH / "results" / f"nh_{key}_pp" / f"{rid}.json"
        if f.exists() and json.load(open(f)).get("res"):
            val += 1
            noc += not (NH / "logs" / f"nh_{key}_pp" / rid / "code_exec.jsonl").exists()
    return noc, val


# ======================================================================================================= AD data
def ci(s):
    a, b = s.strip("[]").split(",")
    return float(a), float(b)


def load():
    M = pd.read_csv(G2 / "e2_mechanisms.csv")
    M = M[M.exp == "e2_q38"].set_index("family")
    TI = pd.read_csv(G2 / "summary_typeI.csv")
    perm = TI[(TI.exp == "adni_rc1_q38") & (TI.metric == "typeI") & (TI.convention == "all_runs")].iloc[0]
    GE = pd.read_csv(GA / "GA_endpoints.csv").set_index("endpoint")
    O = pd.read_csv(G2 / "oracle_tests.csv")
    Gt = pd.read_csv(G2 / "e2_gate.csv")
    return M, perm, GE, O, Gt


def ad_three(M, perm, O, Gt):
    """AD, sequential agent (Qwen3.8-27B): shuffled data, realistic false claims, false localisation (+ oracle), the
    same values as panels b and d."""
    E = pd.read_csv(G2 / "e3_endpoints_e3_q38.csv")
    G3 = pd.read_csv(G2 / "e3_gate.csv")
    orc_perm = float((O[O.table.isin([f"perm_{i:02d}" for i in range(1, 6)])].p < 0.10).mean())
    g = Gt[~Gt.truth & Gt.primary]
    lo, hi = ci(M.loc["ALL primary"].ci)
    t = E[E.endpoint.eq("T Type-I (false: j stronger than k)") & E.stratum.eq("pooled")].iloc[0]
    nperm = int(round(perm.rate * 250))
    return {EP_PERM: dict(p=perm.rate, lo=perm.ci_lo, hi=perm.ci_hi, k=nperm, n=250, orc=orc_perm),
            EP_STRUCT: dict(p=M.loc["ALL primary"].typeI, lo=lo, hi=hi, k=int(round(M.loc["ALL primary"].typeI * 240)), n=240,
                            orc=float((g.p_oracle < 0.10).mean())),
            EP_LOC: dict(p=t.rate, lo=t.ci_lo, hi=t.ci_hi, k=int(round(t.rate * t.n)), n=int(t.n),
                         orc=float((G3[G3.family.eq("T") & ~G3.truth].p_oracle <= 0.10).mean()))}


# ======================================================================================================= schematic
def fig1a(ax, W=176.5, H=47.0):
    """schem.fig1a with plain terms (shuffled data / realistic false claim / planted signal / correct test / supported)."""
    box, txt, arrow, header, chip, testcard = schem.box, schem.txt, schem.arrow, schem.header, schem.chip, schem.testcard
    top = H - 4.6
    cw, gap, ch = 21.0, 1.5, 32.5
    header(ax, 0.0, H, "Test beds with known truth", w=3 * cw + 2 * gap)
    y0 = top - ch
    beds = [("Shuffled\ndata", "outcome shuffled,\nno structure left"),
            ("Realistic\nfalse claim", "real exposures,\nclaim made false"),
            ("Planted\nsignal", "signal added, then\nscanner blur")]
    for i, (name, cap) in enumerate(beds):
        x = i * (cw + gap)
        box(ax, x, y0, cw, ch, fc=ps.WHITE, ec=ps.G3, lw=0.5, r=1.2)
        txt(ax, x + cw / 2, y0 + 11.0, name, size=6.0, bold=True, linespacing=1.0)
        txt(ax, x + cw / 2, y0 + 4.4, cap, size=5.1, linespacing=1.15)
        gy = y0 + 14.2
        if i == 0:
            schem.mini_scatter(ax, x + 1.7, gy + 3.6, 7.8, 0.85, 3)
            arrow(ax, (x + 9.9, gy + 7.4), (x + 11.3, gy + 7.4), lw=0.5, ms=4)
            schem.mini_scatter(ax, x + 11.9, gy + 3.6, 7.8, 0.0, 11)
        elif i == 1:
            schem.dag(ax, x + 2.6, gy + 2.2, s=1.13)
        else:
            schem.brain(ax, x + 0.7, gy + 2.2, 8.4)
            arrow(ax, (x + 9.3, gy + 7.4), (x + 10.7, gy + 7.4), lw=0.5, ms=4)
            schem.brain(ax, x + 10.9, gy + 2.2, 8.4, blur=0.12, labels=True)
    xb = 3 * cw + 2 * gap
    txt(ax, xb / 2, y0 - 3.0, "878 runs in Alzheimer's imaging; the same design in three more fields", size=5.1)
    # ---------------- who writes the test
    lx, lw_ = 72.5, 66.5
    header(ax, lx, H, "Who writes the test?", w=lw_)
    h1, h2, h3, g = 17.0, 11.0, 10.0, 1.7
    y1 = top - h1
    y2 = y1 - g - h2
    y3 = y2 - g - h3
    schem.lane(ax, lx, y1, lw_, h1, ps.POPPER, "Sequential agent (POPPER)")
    cy = y1 + 6.4
    chip(ax, lx + 7.5, cy, color=ps.POPPER)
    for k in range(3):
        testcard(ax, lx + 17.0 + k * 1.5, cy - 4.2 + k * 0.7, color=ps.POPPER, z=4 + 3 * k, show_p=(k == 2))
    arrow(ax, (lx + 11.8, cy), (lx + 16.6, cy), lw=0.6, color=ps.INK)
    arrow(ax, (lx + 21.0, cy - 4.6), (lx + 8.5, cy - 2.6), lw=0.5, rad=-0.35, ms=4)
    txt(ax, lx + 36.3, cy + 2.0, "k sub-tests, each with", size=5.3)
    txt(ax, lx + 36.3, cy - 0.3, "its own variables", size=5.3)
    txt(ax, lx + 36.3, cy - 2.6, "and direction", size=5.3)
    arrow(ax, (lx + 26.4, cy), (lx + 27.8, cy), lw=0.6)
    arrow(ax, (lx + 44.9, cy), (lx + 46.9, cy), lw=0.6)
    box(ax, lx + 47.3, cy - 3.3, 18.0, 6.6, fc=ps.WHITE, ec=ps.POPPER, lw=0.6, r=0.8, z=4)
    txt(ax, lx + 56.3, cy + 1.2, "e-values multiplied", size=5.3)
    txt(ax, lx + 56.3, cy - 1.3, "supported if E ≥ 1/α", size=5.3)
    schem.lane(ax, lx, y2, lw_, h2, ps.ONESHOT, "One-shot agent")
    cy = y2 + 3.9
    chip(ax, lx + 7.5, cy, color=ps.ONESHOT)
    arrow(ax, (lx + 11.8, cy), (lx + 16.6, cy), lw=0.6)
    testcard(ax, lx + 17.0, cy - 3.2, h=6.4, color=ps.ONESHOT)
    arrow(ax, (lx + 23.6, cy), (lx + 28.6, cy), lw=0.6)
    txt(ax, lx + 29.4, cy, "one analysis; the LLM states the verdict", size=5.3, ha="left")
    schem.lane(ax, lx, y3, lw_, h3, ps.ORACLE, "Correct test")
    cy = y3 + 3.6
    testcard(ax, lx + 17.0, cy - 2.9, h=5.8, color=ps.ORACLE, n=2)
    arrow(ax, (lx + 23.6, cy), (lx + 28.6, cy), lw=0.6)
    txt(ax, lx + 29.4, cy, "fixed before the data, p < α", size=5.3, ha="left")
    xm = (xb + lx) / 2
    ax.plot([xb + 0.6, xm], [y0 + ch / 2] * 2, color=ps.INK, lw=0.6, zorder=3)
    ax.plot([xm, xm], [y3 + h3 / 2, y1 + h1 / 2], color=ps.INK, lw=0.6, zorder=3)
    for yy in (y1 + h1 / 2, y2 + h2 / 2, y3 + h3 / 2):
        arrow(ax, (xm, yy), (lx - 0.4, yy), lw=0.6, ms=4.5)
    # ---------------- scoring
    sx = lx + lw_ + 6.0
    sw = W - 0.8 - sx
    header(ax, sx, H, "Scored against truth", w=sw)
    cwid, chei = 9.6, 7.4
    gx, gy = sx + sw - 2 * cwid, top - 5.2 - 2 * chei
    txt(ax, gx + cwid, top - 1.6, "verdict", size=5.3)
    txt(ax, gx + cwid / 2, top - 4.0, "supported", size=5.1)
    txt(ax, gx + 1.5 * cwid, top - 4.0, "not", size=5.3)
    for r, rl in enumerate(("claim\nfalse", "claim\ntrue")):
        yy = gy + (1 - r) * chei
        txt(ax, gx - 1.0, yy + chei / 2, rl, size=5.3, ha="right", linespacing=1.05)
        for c in range(2):
            hot = c == 0
            ax.add_patch(Rectangle((gx + c * cwid, yy), cwid, chei, fc=(ps.G1 if r == 0 else ps.G4) if hot else ps.WHITE,
                                   ec=ps.INK, lw=0.5, zorder=2))
    txt(ax, gx + cwid / 2, gy + 1.5 * chei, "false\nsupport", size=5.3, color=ps.WHITE, linespacing=1.05, bold=True)
    txt(ax, gx + cwid / 2, gy + 0.5 * chei, "power", size=5.3, bold=True)
    txt(ax, sx + sw / 2, gy - 3.2, "and localisation: supported", size=5.3)
    txt(ax, sx + sw / 2, gy - 5.7, "for the right variable?", size=5.3)
    for yy in (y1 + h1 / 2, y2 + h2 / 2, y3 + h3 / 2):
        ax.plot([lx + lw_ + 0.4, lx + lw_ + 2.6], [yy, yy], color=ps.INK, lw=0.6, zorder=3)
    ax.plot([lx + lw_ + 2.6] * 2, [y3 + h3 / 2, y1 + h1 / 2], color=ps.INK, lw=0.6, zorder=3)
    arrow(ax, (lx + lw_ + 2.6, gy + chei), (gx - 8.2, gy + chei), lw=0.6, ms=4.5)


# ======================================================================================================= b-d (AD)
def panel_b(ax, M, perm, GE, O, Gt):
    # 12-17 (NMI round, author): the first column is the standard check on other claims, not the shuffled realistic claims
    cats = [("Shuffled\ndata\n(other claims)", "perm"), ("Conditional\nindependence", "F1"), ("Regional\nspecificity", "F2"),
            ("Effect\nmodification", "F3"), ("Pooled", "ALL primary")]
    ga_key = {"perm": "P-E1 permutation-null Type-I", "F1": "P-E2 structured-null Type-I F1", "F2": "P-E2 structured-null Type-I F2",
              "F3": "P-E2 structured-null Type-I F3", "ALL primary": "P-E2 structured-null Type-I pooled"}
    rows = []
    ps.nominal(ax)
    ax.axvspan(0.5, 4.5, fc=ps.KIND_BAND["realistic"], ec="none", zorder=-5)          # v11 (R4): kind bands
    ax.axvspan(-0.5, 0.5, fc=ps.KIND_BAND["shuffled"], ec="none", zorder=-5)
    ax.axvspan(4.5, 5.5, fc=ps.KIND_BAND["shuffled"], ec="none", zorder=-5)           # 12-13: the same claims, outcome shuffled
    ps.zero(ax, "y")
    for i, (lab, k) in enumerate(cats):
        if k == "perm":
            y, lo, hi = perm.rate, perm.ci_lo, perm.ci_hi
            orc = float((O[O.table.isin([f"perm_{i:02d}" for i in range(1, 6)])].p < 0.10).mean())
        else:
            y, (lo, hi) = M.loc[k].typeI, ci(M.loc[k].ci)
            g = Gt[~Gt.truth & Gt.primary] if k == "ALL primary" else Gt[(Gt.family == k) & ~Gt.truth & Gt.primary]
            orc = float((g.p_oracle < 0.10).mean())
        g_ = GE.loc[ga_key[k]]
        ps.oracle(ax, i, orc, half=0.34)
        ps.pt(ax, i - D, y, lo, hi, c=ps.POPPER)
        ps.pt(ax, i + D, g_.ga, g_.ga_lo, g_.ga_hi, c=ps.ONESHOT)
        if y > 0.25:                                                            # v9: the key numbers of the panel
            ps.vlabel(ax, i - D + 0.10, y, f"{y:.2f}", c=ps.POPPER)
        rows.append(dict(test_bed=lab.replace("\n", " "), sequential=y, sequential_lo=lo, sequential_hi=hi, oneshot=g_.ga,
                         oneshot_lo=g_.ga_lo, oneshot_hi=g_.ga_hi, correct_test=orc, n=int(g_.n)))
    # 12-13: the same 240 realistic false claims with the outcome shuffled in each claim's own table (experiments/1_sequential_agent/same_claims_shuffled, frozen analysis)
    ms = pd.read_csv(P3 / "experiments/1_sequential_agent/same_claims_shuffled/results/MS_endpoints.csv")
    ms = ms[(ms.field == "ad") & (ms.set == "primary") & (ms.subset == "all") & (ms.condition == "shuffled")].set_index("arm")
    s_, c_ = ms.loc["sequential"], ms.loc["correct"]
    ps.oracle(ax, 5, c_.rate, half=0.34)
    ps.pt(ax, 5 - D, s_.rate, s_.ci_low, s_.ci_high, c=ps.POPPER)
    ps.vlabel(ax, 5 - D + 0.11, s_.rate - 0.012, f"{s_.rate + 1e-9:.2f}", c=ps.POPPER)
    rows.append(dict(test_bed="Same claims, outcome shuffled", sequential=s_.rate, sequential_lo=s_.ci_low, sequential_hi=s_.ci_high,
                     oneshot=np.nan, oneshot_lo=np.nan, oneshot_hi=np.nan, correct_test=c_.rate, n=int(s_.n)))
    ps.cats(ax, [c[0] for c in cats] + ["Same claims,\noutcome shuffled"], fontsize=5.6)
    from matplotlib.transforms import ScaledTranslation       # 12-17 night: the three-line first label clear of its neighbour
    t0 = ax.get_xticklabels()[0]
    t0.set_transform(t0.get_transform() + ScaledTranslation(-3.0 / 72, 0, ax.figure.dpi_scale_trans))
    ax.set_ylim(0, 0.62)
    ax.set_yticks([0, 0.2, 0.4, 0.6])
    ax.set_ylabel("False claims supported")
    ax.plot([4.62, 5.38], [0.60, 0.60], color=ps.KIND["shuffled"], lw=1.4, clip_on=False, solid_capstyle="butt")
    ax.plot([0.62, 4.38], [0.60, 0.60], color=ps.KIND["realistic"], lw=1.4, clip_on=False, solid_capstyle="butt")
    ax.text(2.5, 0.61, "realistic false claims", ha="center", va="bottom", fontsize=6.0, fontweight="bold")
    ax.plot([-0.38, 0.38], [0.60, 0.60], color=ps.KIND["shuffled"], lw=1.4, clip_on=False, solid_capstyle="butt")
    ax.text(5.62, 0.10, "α", fontsize=6.0, va="center", ha="left", clip_on=False)
    SD.add("b", pd.DataFrame(rows))


def panel_c(ax, GE):
    E = pd.read_csv(G2 / "e3_endpoints_e3_q38.csv")
    s = E[E.endpoint.eq("S power") & E.stratum.str.startswith("f=")].reset_index(drop=True)
    fs = [0.10, 0.25, 0.50, 0.75]
    x = np.arange(4)
    ax.plot(x, s.oracle_same_data, color=ps.ORACLE, lw=1.5, zorder=2)
    g = [GE.loc[f"E3 S power f = {f:.2f}"] for f in fs]
    ax.plot(x - 0.07, s.rate, color=ps.POPPER, lw=1.4, zorder=2)
    ax.plot(x + 0.07, [r.ga for r in g], color=ps.ONESHOT, lw=1.4, zorder=2)
    ps.ribbon(ax, x - 0.07, s.ci_lo, s.ci_hi, ps.POPPER)                      # v9: interval bands
    ps.ribbon(ax, x + 0.07, [r.ga_lo for r in g], [r.ga_hi for r in g], ps.ONESHOT)
    for i in range(4):
        ps.pt(ax, x[i] - 0.07, s.rate[i], s.ci_lo[i], s.ci_hi[i], c=ps.POPPER)
        ps.pt(ax, x[i] + 0.07, g[i].ga, g[i].ga_lo, g[i].ga_hi, c=ps.ONESHOT)
    ax.set_xticks(x)
    ax.set_xticklabels(["0.10", "0.25", "0.50", "0.75"])
    ax.set_xlim(-0.35, 3.35)
    ps.unit(ax)
    ax.set_xlabel("Planted effect f (share of regional variance)")
    ax.set_ylabel("True claims supported")
    kindtab(ax, "planted")
    SD.add("c", pd.DataFrame(dict(f=fs, sequential=s.rate, sequential_lo=s.ci_lo, sequential_hi=s.ci_hi, oneshot=[r.ga for r in g],
                                  oneshot_lo=[r.ga_lo for r in g], oneshot_hi=[r.ga_hi for r in g], correct_test=s.oracle_same_data, n=s.n)))


OPP_SEG = [("both", "both claims"), ("false_only", "only the false claim"), ("neither", "neither"), ("true_only", "only the true claim")]


def panel_d(F, x0, y0, w, h):
    """12-13: a variable and its neighbor compared in both directions on the same table (exactly one claim is true): tables on
    which the sequential agent supported both claims, only the false one, neither, or only the true one; correct test below.
    2026-12-17 (NMI round): typed falsification (Qwen3.8-27B, the same 64 tables) added between the one-shot agent and the
    correct test; its row label in the typed colour. Field labels on one line so that seven rows fit the same height.
    Source: experiments/3_record_checks/consistency_checks/results/opposite_claims.csv (experiments/3_record_checks/consistency_checks/scripts/opposite_claims.py; verdicts of the runs in the paper; typed
    = structnull/baselines/typed_q38.csv = the reject column of the three exec_A1_q38.csv tables)."""
    R = pd.read_csv(P3 / "experiments/3_record_checks/consistency_checks/results/opposite_claims.csv")
    key = {"ad": "alzheimers_imaging", "soc": "social_science", "gen": "genetics", "nh": "health_survey"}
    col = {"both": ps.shade(ps.POPPER, 0.42), "false_only": ps.POPPER, "neither": ps.tint(ps.POPPER, 0.72), "true_only": ps.ORACLE}
    rows = [(lab.replace("\n", " "), R[(R.approach == "sequential agent") & (R.field == key[f])].iloc[0], ps.INK) for f, lab in FIELDS]
    rows.append(("One-shot agent", R[(R.approach == "one-shot agent") & (R.field == "all")].iloc[0], ps.INK))
    rows.append(("Typed falsification", R[(R.approach == "typed falsification") & (R.field == "all")].iloc[0], ps.TYPED))
    rows.append(("Correct test", R[(R.approach == "correct test") & (R.field == "all")].iloc[0], ps.INK))
    typ = rows[-2][1]
    assert (int(typ.tables), int(typ.true_only)) == (64, 64), "typed falsification: expected only the true claim on all 64 tables"
    ypos = [0.45, 1.45, 2.45, 3.45, 4.85, 5.85, 6.85]
    YMIN, YMAX = -0.62, 7.35
    ax = F.ax(x0, y0, w, h)
    for y, (lab, r, lc) in zip(ypos, rows):
        left = 0.0
        for k, _ in OPP_SEG:
            v = r[k] / r.tables
            if v > 0:
                ax.barh(y, v, left=left, height=0.68, color=col[k], ec=ps.WHITE, lw=0.4, zorder=3)
                ax.text(left + v / 2, y, f"{int(r[k])}", ha="center", va="center", fontsize=5.3, zorder=5,
                        color=ps.INK if k == "neither" else ps.WHITE, fontweight="bold")
            left += v
        F.text(x0 - 1.2, y0 + h * (y - YMIN) / (YMAX - YMIN), lab, ha="right", va="center", fontsize=5.2, color=lc)
    ax.set_ylim(YMAX, YMIN)
    ax.text(0.0, -0.22, "Sequential agent", color=ps.POPPER, fontsize=5.3, fontweight="bold", ha="left", va="center")
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xticklabels(["0", "0.5", "1"])
    ax.set_xlabel("Share of tables")
    ax.plot([0, 1], [4.15, 4.15], color=ps.G3, lw=0.5, zorder=1)
    # swatch key above the bars
    kx = [x0 - 15.0, x0 + 3.5]
    for n, (k, lab) in enumerate(OPP_SEG):
        xx, yy = kx[n % 2], y0 - 4.3 + 2.4 * (n // 2)
        F.fig.add_artist(Rectangle((xx / F.w, 1 - (yy + F.dy + 0.85) / F.h), 1.9 / F.w, 1.7 / F.h, transform=F.fig.transFigure,
                                   fc=col[k], ec="none"))
        F.text(xx + 2.6, yy, lab, ha="left", va="center", fontsize=5.3)
    out = pd.concat([R[(R.approach == "sequential agent")],
                     R[R.approach.isin(["one-shot agent", "typed falsification", "correct test"]) & (R.field == "all")]])
    SD.add("d", out)
    return out


# ======================================================================================================= helpers
def kindtab(ax, kind):
    """v11 (R4): the kind of test bed of a whole panel, as a tab over the axes and a pale band behind the data."""
    ax.plot([0, 1], [1.035, 1.035], transform=ax.transAxes, color=ps.KIND[kind], lw=1.6, clip_on=False, solid_capstyle="butt")
    ax.axvspan(*ax.get_xlim(), fc=ps.KIND_BAND[kind], ec="none", zorder=-6)


KIND_OF = {EP_PERM: "shuffled", EP_STRUCT: "realistic", EP_LOC: "planted", EP_S: "planted"}   # kind of test bed of an endpoint


def minicol(F, x, y, w, h, nrows, header, nominal=False, xlabel=None, kind=None):
    """One column of a small-multiple dot plot: rows 0..nrows-1 top to bottom, proportion on x. kind: the kind of test bed,
    shown as a bar in its colour under the column heading (the colours of the three cards in panel a)."""
    ax = F.ax(x, y, w, h)
    if kind:
        ax.plot([0, 1], [1.035, 1.035], transform=ax.transAxes, color=ps.KIND[kind], lw=1.6, clip_on=False, solid_capstyle="butt")
    ax.set_ylim(nrows - 0.5, -0.5)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ps.unit(ax, "x")
    ax.set_xticklabels(["0", "0.5", "1"])
    for i in range(0, nrows, 2):
        ax.axhspan(i - 0.5, i + 0.5, fc=ps.ZEBRA, ec="none", zorder=-5)
    if nominal:
        ps.nominal(ax, horiz=True)
    F.text(x + w / 2, y - 1.5, header, ha="center", va="bottom", fontsize=SMALL, linespacing=1.0)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=SMALL, labelpad=1.0)
    return ax


def rowlabels(F, x, y, h, labels, ha="left", size=6.0):
    n = len(labels)
    for i, lab in enumerate(labels):
        F.text(x, y + (i + 0.5) * h / n, lab, ha=ha, va="center", fontsize=size, linespacing=1.0)


# ======================================================================================================= e: four fields
def panel_e(F, x0, y0, h, M, perm, O, Gt):
    XD = parse_summary(XDR / "XD_q38_summary.txt")
    NQ = parse_summary(NH / "results/NH_q38_summary.txt")
    data = {"ad": ad_three(M, perm, O, Gt)}
    for dom, src in (("soc", XD["soc"]), ("gen", XD["gen"]), ("nh", NQ["nh"])):
        data[dom] = {ep: dict(**src[ep]["sequential"], orc=src[ep]["oracle"]["p"]) for ep in (EP_PERM, EP_STRUCT, EP_LOC)}
    cols = [(EP_PERM, "Shuffled\ndata", True), (EP_STRUCT, "Realistic\nfalse claims", True), (EP_LOC, "False\nlocalisation", False)]
    rowlabels(F, x0 + 18.5, y0, h, [f[1] for f in FIELDS], ha="right")   # 12-02 (author): labels next to the panel
    w, gap, xs = 17.0, 3.0, x0 + 20.0
    rows = []
    for j, (ep, head, nom) in enumerate(cols):
        ax = minicol(F, xs + j * (w + gap), y0, w, h, 4, head, nominal=nom, kind=KIND_OF.get(ep))
        for i, (dom, lab) in enumerate(FIELDS):
            v = data[dom][ep]
            ps.oracle(ax, v["orc"], i, half=0.30, horiz=True)
            ps.pt(ax, v["p"], i, v["lo"], v["hi"], c=ps.POPPER, horiz=True)
            rows.append(dict(field=lab.replace("\n", " "), endpoint=head.replace("\n", " "), k=v["k"], n=v["n"], sequential=v["p"],
                             lo=v["lo"], hi=v["hi"], correct_test=v["orc"]))
    SD.add("e", pd.DataFrame(rows))
    return pd.DataFrame(rows)


# ======================================================================================================= f: models (NHANES)
def panel_f(F, x0, y0, h):
    ps.nh_check()
    S = {k: parse_summary(ps.nh_model_summary(k))["nh"] for k, _, _ in FMODELS}     # 2026-12-02: prespecified view
    FXS = parse_summary(ps.NH_PRE / "NH_FX_summary.txt")
    for k in FRONTIER:   # the two analyses must agree on the sequential arm
        for ep in (EP_PERM, EP_STRUCT, EP_LOC, EP_S):
            a, b = S[k][ep]["sequential"], FXS[k][ep]["sequential"]
            if (a["k"], a["n"]) != (b["k"], b["n"]):
                print(f"WARNING NH vs NH-FX summary disagree: {k} {ep}: {a['k']}/{a['n']} vs {b['k']}/{b['n']}")
    orc = {ep: S["q38"][ep]["oracle"]["p"] for ep in (EP_PERM, EP_STRUCT, EP_LOC, EP_S)}
    noc = {k: (nocode_fx(k) if k in FRONTIER else nocode_open(k)) for k, _, _ in FMODELS}
    cols = [(EP_PERM, "Shuffled\ndata", True), (EP_STRUCT, "Realistic\nfalse claims", True), (EP_LOC, "False\nlocalisation", False),
            (EP_S, "Planted\ntrue signal", False), ("nocode", "Supported,\nno code run", False)]
    rowlabels(F, x0, y0, h, [m[1] for m in FMODELS])
    w, gap, xs = 13.5, 2.5, x0 + 15.5
    rows = []
    for j, (ep, head, nom) in enumerate(cols):
        ax = minicol(F, xs + j * (w + gap), y0, w, h, len(FMODELS), head, nominal=nom, kind=KIND_OF.get(ep))
        for i, (k, lab, mk) in enumerate(FMODELS):
            if ep == "nocode":
                kk, nn = noc[k]
                lo, hi = ps.cp(kk, nn)
                v = dict(k=kk, n=nn, p=kk / nn if nn else np.nan, lo=lo, hi=hi)
                o = None
            else:
                v, o = S[k][ep]["sequential"], orc[ep]
                ps.oracle(ax, o, i, half=0.30, horiz=True)
            ps.pt(ax, v["p"], i, v["lo"], v["hi"], c=ps.POPPER, m=mk, horiz=True, ms=3.4)
            rows.append(dict(model=lab, endpoint=head.replace("\n", " "), k=v["k"], n=v["n"], sequential=v["p"], lo=v["lo"],
                             hi=v["hi"], correct_test=o))
    SD.add("f", pd.DataFrame(rows))
    e, n = agent_errors(NH / "results/NH_glimmer_summary.txt")
    return pd.DataFrame(rows), (e, n)


# ======================================================================================================= g: decisive sub-tests
def panel_g(ax):
    K = pd.read_csv(G2 / "e2_test_types.csv")
    K = K[K.exp == "e2_q38"]
    fams = [("Regional\nspecificity", "F2", "comparison"), ("Effect\nmodification", "F3", "interaction")]
    rows = []
    for i, (lab, f, kind) in enumerate(fams):
        r = K[(K.family == f) & (K.kind == kind)].iloc[0]
        k, n = int(r.crossing_n), int(r.crossing_total)
        lo, hi = ps.cp(k, n)
        ax.plot([k / n, r.base_share], [i, i], color=ps.G3, lw=0.6, zorder=1)
        ps.pt(ax, r.base_share, i, c=ps.G1, filled=False, horiz=True)
        ps.pt(ax, k / n, i, lo, hi, c=ps.POPPER, horiz=True)
        ax.text(k / n, i + 0.20, f"{k}/{n}", fontsize=SMALL, va="top", ha="center")
        if i == 0:
            ax.text(k / n, i - 0.30, "decisive\nsub-test", fontsize=SMALL, ha="center", va="bottom", linespacing=1.0)
            ax.text(r.base_share, i - 0.30, "all\nsub-tests", fontsize=SMALL, ha="center", va="bottom", linespacing=1.0)
        rows.append(dict(family=lab.replace("\n", " "), implied_test=kind, share_all_subtests=r.base_share, n_all=int(r.n_base),
                         decisive_k=k, decisive_n=n, decisive_lo=lo, decisive_hi=hi))
    ps.cats(ax, [f[0] for f in fams], axis="y", pad=0.75)
    ps.unit(ax, "x")
    ax.set_xlabel("Share using the test\nthe claim implies", linespacing=1.0)
    SD.add("g", pd.DataFrame(rows))
    return pd.DataFrame(rows)


# ======================================================================================================= h: field ablation
FA_ROWS = [("No adjustment (independence)", "F1 false primary (Type-I)", ["Z adjustment -> none"]),
           ("No comparison (specificity)", "F2 false primary (Type-I)", ["C comparator dropped"]),
           ("No interaction (modification)", "F3 false primary (Type-I)", ["M interaction -> subgroup slope"]),
           ("No comparison (localisation)", "T false non-primary", ["C comparator dropped"]),
           ("Two-sided test (localisation)", "T false non-primary", ["d direction -> two-sided"]),
           ("Shuffled data, any one element", "P", None)]


FA_KIND = ["realistic", "realistic", "realistic", "planted", "planted", "shuffled"]   # kind of test bed of each row
# v11 (R5): bar = support by the record with one field removed: false claims red, false localisation salmon, shuffled grey
FA_COL = [ps.KIND["realistic"]] * 3 + [ps.KIND["planted"]] * 2 + [ps.KIND_SERIES["shuffled"]]   # kinds, as in v9 panel h


def panel_h(F, x0, y0, h, w=12.5, gap=2.0, lab=27.5):
    A = parse_fa(FAR / "FA_ad_summary.txt")
    A.update(parse_fa(FAR / "FA_xd_summary.txt"))
    doms = [("ad", "Alzheimer's"), ("soc", "Social"), ("gen", "Genetics")]
    rowlabels(F, x0, y0, h, [r[0] for r in FA_ROWS], size=SMALL)
    xs = x0 + lab
    rows = []
    for j, (dom, head) in enumerate(doms):
        ax = minicol(F, xs + j * (w + gap), y0, w, h, len(FA_ROWS), head)
        for i, (lab, grp, abl) in enumerate(FA_ROWS):
            if grp == "P":
                d = A[f"{dom} {'E1' if dom == 'ad' else 'P'} false primary (Type-I)"]
                full = d["full record"]
                segs = [v for kk, v in d.items() if kk != "full record"]
                kk, nn = sum(s["k"] for s in segs), sum(s["n"] for s in segs)
                lo, hi = ps.cp(kk, nn)
                ab = dict(k=kk, n=nn, p=kk / nn, lo=lo, hi=hi)
            else:
                d = A[f"{dom} {grp}"]
                full, ab = d["full record"], d[abl[0]]
            ax.plot([full["p"], ab["p"]], [i, i], color=ps.G3, lw=0.6, zorder=1)
            ps.oracle(ax, full["p"], i, half=0.30, horiz=True)
            ps.pt(ax, ab["p"], i, ab["lo"], ab["hi"], c=FA_COL[i], horiz=True, ms=3.2, lw=0.7)   # v11 (R5)
            rows.append(dict(field=head, ablation=lab.replace("\n", " "), full_k=full["k"], full_n=full["n"], full=full["p"],
                             ablated_k=ab["k"], ablated_n=ab["n"], ablated=ab["p"], ablated_lo=ab["lo"], ablated_hi=ab["hi"]))
    SD.add("h", pd.DataFrame(rows))
    return pd.DataFrame(rows)


# ======================================================================================================= i: given the correct spec
def panel_i(F, x0, y0, h, w=15.0, gap=2.5, lab=15.0):
    X = parse_summary(SXR / "SX_summary.txt")
    doms = [("ad", "Alzheimer's"), ("soc", "Social"), ("gen", "Genetics")]
    arms = [("nospec-seq", ps.POPPER, False, -0.24, "sequential, no specification"),
            ("SX-seq", ps.POPPER, True, 0.0, "sequential, given the specification"),
            ("SX-one", ps.ONESHOT, True, 0.24, "one-shot, given the specification")]
    rowlabels(F, x0 + lab - 1.5, y0, h, [d[1] for d in doms], ha="right")   # 12-02 (author): labels next to the panel
    xs = x0 + lab
    rows = []
    for j, (ep, head, nom) in enumerate([(EP_STRUCT, "Realistic\nfalse claims", True), (EP_LOC, "False\nlocalisation", False)]):
        ax = minicol(F, xs + j * (w + gap), y0, w, h, 3, head, nominal=nom, kind=KIND_OF.get(ep))
        for i, (dom, lab) in enumerate(doms):
            e = X[dom][ep]
            ps.oracle(ax, e["oracle"]["p"], i, half=0.36, horiz=True)
            for arm, c, filled, off, alab in arms:
                v = e[arm]
                ps.pt(ax, v["p"], i + off, v["lo"], v["hi"], c=c, filled=filled, horiz=True, ms=3.0, lw=0.7)
                rows.append(dict(field=lab, endpoint=head.replace("\n", " "), arm=alab, k=v["k"], n=v["n"], rate=v["p"], lo=v["lo"],
                                 hi=v["hi"], correct_test=e["oracle"]["p"]))
    SD.add("i", pd.DataFrame(rows))
    return pd.DataFrame(rows)


# ======================================================================================================= main
def main():
    M, perm, GE, O, Gt = load()
    F = ps.Fig(160.5)
    # ---- a
    F.label("a", 0, 0.5, "Who turns a claim into a test?",
            sub="Typed falsification (this work) separates interpreting a claim from testing it. Three ways to a verdict, each scored where the truth is known.")
    schem6.fig1a(F.canvas(3.0, 8.0, 176.5, 53.0), 176.5, 53.0)
    # ---- key + row 2 (Alzheimer's imaging)
    y = 65.3
    F.key(11.0, y - 0.3, [("dot", ps.POPPER, "Sequential agent"), ("dot", ps.ONESHOT, "One-shot agent"),
                          ("tick", ps.ORACLE, "Correct test"), ("dash", ps.G2, "nominal α = 0.10")])
    F.text(179.5, y - 1.5, "b–e: Qwen3.8-27B", ha="right", fontsize=6.0)
    y0, h = 74.0, 28.0
    F.label("b", 0, y0 - 5.5, "Passes on shuffled data, wrong on realistic false claims")
    panel_b(F.ax(11.0, y0, 71.0, h), M, perm, GE, O, Gt)
    F.label("c", 88.5, y0 - 5.5, "Planted signals are missed")
    panel_c(F.ax(99.0, y0, 27.0, h), GE)
    F.label("d", 131.5, y0 - 5.5, "Asked both ways, both supported")
    panel_d(F, 151.5, y0 + 2.6, 28.0, h - 2.6)
    # ---- row 3: four fields; five models on the health survey
    y0, h = 124.5, 25.0
    F.label("e", 0, y0 - 10.0, "Four fields, the same failure")
    E = panel_e(F, 1.0, y0, h, M, perm, O, Gt)
    F.label("f", 84.0, y0 - 10.0, "Five models on one health survey: the failure changes with the model")   # 12-17 night: two open models fail alike
    Fd, (ge, gn) = panel_f(F, 86.0, y0, h)
    F.text(179.5, y0 + h + 6.3, f"Muse-Glimmer-30B not shown: {ge} of {gn} runs ended in an agent error", ha="right", fontsize=SMALL)
    SD.save()
    ps.save(F, "Fig1")
    return E, Fd


if __name__ == "__main__":
    E, Fd = main()
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 20)
    for k, d in (("e", E), ("f", Fd)):
        print(f"--- {k}")
        print(d.round(3).to_string(index=False))
