#!/usr/bin/env python3
"""Fig 3 (NMI round, 2026-12-17) | Typed falsification tracks the reference test across models. Aggregates and per-unit model
outputs only (typed records, their compiled P values and the reference test's P value; no individual-level data rows are read):
  a  design schematic, drawn here (the regional comparison of the Introduction and Fig. 1a, and its reversed sentence)
  b  typed_falsification/results/fig2_endpoints.csv (Qwen3.8-27B, Qwen3-30B; sequential agent and typed falsification)
  c  typed_falsification/results: typing_A1_<m>.csv + exec_A1_<m>.csv (AD, per unit); compiler_gate.csv (reference test)
     experiments/1_sequential_agent/social_science_and_genetics/typed/results, experiments/1_sequential_agent/health_survey/typed/results: typing_A1_<m>.csv + exec_A1_<m>.csv (p_oracle per unit)
     readings: experiments/2_other_agents_and_models/open_models/results/OM_<m>_typed_fig2.txt, experiments/1_sequential_agent/frontier_models/results/FX_T_fig2*.txt (AD R3), experiments/1_sequential_agent/social_science_and_genetics/results/XD_<m>_summary.txt,
               experiments/1_sequential_agent/health_survey/results/NH_<m>_summary.txt (T-hold)
  d  experiments/3_record_checks/consistency_checks/results: record_check_by_model.csv (reversal check), record_check_rewording_by_model.csv (rewording check),
     record_check_pairs_design.csv (experiments/3_record_checks/consistency_checks/scripts/record_check.py, record_check_explore.py; records only, no data row)
  e  experiments/3_record_checks/exclusive_claims/results/XO_endpoints.csv and the StructNull baselines (records)
Moved out of Fig. 3 on 2026-12-17: the two re-coding endpoints of the former panel b (Extended Data Fig. 2e, make_ed2.py), the
one-shot comparison of the former panel c (Extended Data Fig. 3a,c, make_ed3.py) and the checks of Extended Data Fig. 2g (now d).
The bound scatter of Extended Data Fig. 2f is drawn by panel_bound below (called from make_ed2.py).
-> Fig3.pdf / .svg / .tiff / .png and source_data/Fig3.xlsx"""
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
from matplotlib.patches import Circle, Polygon, Rectangle  # noqa: E402

P3 = ps.P3
FT = P3 / "typed_falsification/results"
SD = ps.Source("Fig3")
ALPHA = 0.10

# Model labels and marker shapes. The first five follow paperstyle.MODEL; the four further open models are defined here.
MK = {"q38": ("Qwen3.8-27B", "o"), "w30": ("Qwen3-30B", "v"), "gemma4": ("Gemma-4-31B", "h"), "glimmer": ("Muse-Glimmer-30B", "X"),
      "huatuo3": ("HuatuoGPT-3-27B", "*"), "medgemma15": ("MedGemma-1.5-4B", "p"),
      "g4_26b": ("Gemma-4-26B", ">"), "mg2_26b": ("MedGemma-2-26B", "P"), "g4_e4b": ("Gemma-4-E4B", "<"), "mg2_e4b": ("MedGemma-2-E4B", "d"),
      "gemini": ("Gemini 4", "s"), "claude": ("Claude 5.5", "D"), "gpt": ("GPT 6", "^"),
      "q4_35b": ("Qwen4-35B-A3B", "8")}
# 2026-12-09: OM-Q4 (experiments/2_other_agents_and_models/open_models/provenance/prespecified_OM_Q4.txt). Qwen4-35B-A3B joins every panel as soon as its analysis files
# exist (typed claims: OM_q4_35b_typed_fig2.txt; one-shot agent: OM_q4_35b_os_endpoints.csv); until then the figure is unchanged.
Q4_T = (P3 / "experiments/2_other_agents_and_models/open_models/results/OM_q4_35b_typed_fig2.txt").exists()
Q4_G = (P3 / "experiments/2_other_agents_and_models/open_models/results/OM_q4_35b_os_endpoints.csv").exists()
MS = {"*": 1.35, "h": 1.05, "X": 1.05, "p": 1.1, "P": 1.05, "d": 1.15, "<": 1.05, ">": 1.05}   # optical size correction for marker shapes
# 2026-12-06: OM-MG2 (experiments/2_other_agents_and_models/open_models/provenance/prespecified_OM_MG2.txt): MedGemma 2 26B / E4B and their Gemma 4 base models, each base
# above its medical fine-tune
# 2026-12-07 (author): rows of the tiles grouped by two vendor-fixed properties - general-purpose or medical fine-tune, and whether
# the model reasons before answering (thinking mode). Qwen3-30B-Instruct-2507 and MedGemma 1.5 have no thinking mode.
GROUPS = [("general,\nreasoning", ["q38"] + (["q4_35b"] if Q4_T else []) + ["gemma4", "g4_26b", "g4_e4b", "glimmer", "gemini", "claude", "gpt"]),
          ("medical,\nreasoning", ["huatuo3", "mg2_26b", "mg2_e4b"]),
          ("no\nreasoning", ["w30", "medgemma15"])]
ROWS = [r for _, g in GROUPS for r in g]
MG2 = ("g4_26b", "mg2_26b", "g4_e4b", "mg2_e4b")
WORDS = {i: w for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen".split())}
FIELDS = [("ad", "Alzheimer's\nimaging"), ("soc", "Social\nscience"), ("gen", "Genetics"), ("nh", "Health\nsurvey")]
# file key per (row, field); None = not run. 2026-12-03: w30 / huatuo3 / medgemma15 added outside AD (experiments/2_other_agents_and_models/open_models/provenance/prespecified_OM_XDNH.txt)
KEYS = {"ad": {"q38": "q38", "w30": "w30", "gemma4": "gemma4", "glimmer": "glimmer", "huatuo3": "huatuo3", "medgemma15": "medgemma15",
               "gemini": ps.RK["gemini"], "claude": ps.RK["claude"], "gpt": ps.RK["gpt"]},
        "soc": {"q38": "q38", "w30": "w30", "huatuo3": "huatuo3", "medgemma15": "medgemma15", "gemma4": "gemma4", "glimmer": "glimmer", "gemini": ps.RK["gemini"], "claude": ps.RK["claude"], "gpt": ps.RK["gpt_xd"]},
        "gen": {"q38": "q38", "w30": "w30", "huatuo3": "huatuo3", "medgemma15": "medgemma15", "gemma4": "gemma4", "glimmer": "glimmer", "gemini": ps.RK["gemini"], "claude": ps.RK["claude"], "gpt": ps.RK["gpt_xd"]},
        "nh": {"q38": "q38", "w30": "w30", "huatuo3": "huatuo3", "medgemma15": "medgemma15", "gemma4": "gemma4", "glimmer": "glimmer", "gemini": ps.RK["gemini_nh"], "claude": ps.RK["claude_nh"], "gpt": ps.RK["gpt_nh"]}}
for _f in KEYS:
    KEYS[_f].update({m: m for m in MG2})
    if Q4_T:
        KEYS[_f]["q4_35b"] = "q4_35b"


def mpt(ax, x, y, lo, hi, c, m, filled=True, ms=3.4, **kw):
    ps.pt(ax, x, y, lo, hi, c=c, m=MK[m][1], filled=filled, ms=ms * MS.get(MK[m][1], 1.0), **kw)


# ---------------------------------------------------------------------------------------------------- data
def row(E, m, arm, ep, st, scale="p<0.10"):
    q = E[(E.model == m) & (E.arm == arm) & (E.scale == scale) & (E.endpoint == ep)]
    return q[q.stratum == st].iloc[0] if st else q


def popper_typed(E, m, ep, st, arm="A1"):
    """(sequential, lo, hi), (typed, lo, hi), reference test for one endpoint."""
    if ep.startswith("P3"):
        q = row(E, m, "A1", ep, None).set_index("stratum")
        pp = q.loc["POPPER"]
        ty = row(E, m, arm, ep, "typed")
        return (pp.rate, pp.ci_lo, pp.ci_hi), (ty.rate, ty.ci_lo, ty.ci_hi), 1.0
    r = row(E, m, "A1", ep, st)
    k = round(r.popper * r.n)
    lo, hi = ps.cp(k, int(r.n))
    t = row(E, m, arm, ep, st)
    return (r.popper, lo, hi), (t.rate, t.ci_lo, t.ci_hi), r.oracle


def endpoint_n(E, m, ep, st):
    q = row(E, m, "A1", ep, st)
    return int(q.n.iloc[0] if st is None else q.n)


def units(field, key):
    """Per-unit typed decision, reference-test decision and record class for one model x field."""
    if field == "ad":
        g = pd.read_csv(FT / "compiler_gate.csv").set_index("unit_id")
        po = g.p_oracle.fillna(g.p_gold)                 # permutation nulls: the gate stores the reference test as the gold record's P
        e = pd.read_csv(FT / f"exec_A1_{key}.csv").set_index("unit_id")
        t = pd.read_csv(FT / f"typing_A1_{key}.csv").set_index("unit_id")
        o = (po < ALPHA).reindex(e.index)
        fp = (e.bench == "E2") & ~e.truth.astype(bool) & e.primary.eq(True)
        s_pow = (e.bench == "E3") & (e.family == "S") & e.truth.astype(bool) & (e.f >= 0.5)
        t_false = (e.family == "T") & ~e.truth.astype(bool)
    else:
        base = P3 / ("experiments/1_sequential_agent/health_survey/typed/results" if field == "nh" else "experiments/1_sequential_agent/social_science_and_genetics/typed/results")
        e = pd.read_csv(base / f"exec_A1_{key}.csv").set_index("unit_id")
        t = pd.read_csv(base / f"typing_A1_{key}.csv").set_index("unit_id")
        e = e[e.dom == field]
        o = e.reject_oracle.astype(bool)
        fp = e.family.isin(["F1", "F2", "F3"]) & ~e.truth.astype(bool) & e.primary.eq(True)
        s_pow = (e.family == "S") & e.truth.astype(bool) & (e.f >= 0.5)
        t_false = (e.family == "T") & ~e.truth.astype(bool)
    rej = (e.p < ALPHA) & (e.status == "ok")
    v = t.verdict.reindex(e.index)
    return dict(n=len(e), rej=rej, o=o, v=v, fp=fp, s_pow=s_pow, t_false=t_false, e=e)


def reading(field, key):
    """Pre-registered reading of each model x field: AD R3 (frontier / open-model analyses), T-hold elsewhere."""
    if field == "ad":
        f = {ps.RK["gemini"]: "experiments/1_sequential_agent/frontier_models/results/FX_T_fig2.txt", ps.RK["claude"]: "experiments/1_sequential_agent/frontier_models/results/FX_T_fig2_" + ps.RK["claude"] + ".txt",
             ps.RK["gpt"]: "experiments/1_sequential_agent/frontier_models/results/FX_T_fig2_" + ps.RK["gpt"] + ".txt"}.get(key, f"experiments/2_other_agents_and_models/open_models/results/OM_{key}_typed_fig2.txt")
        p = P3 / f
        if not p.exists():
            return None                                  # q38 (the reference) and Qwen3-30B: rule applied below
        line = next(x for x in p.read_text().splitlines() if x.startswith("READING R3"))
        return "NOT MET" not in line
    f = ps.nh_model_summary(key) if field == "nh" else P3 / ("experiments/1_sequential_agent/social_science_and_genetics/results/XD_%s_summary.txt" % key)   # typed lines identical in both NH views
    mm = re.search(rf"READING \(typed, {field}\): T-hold (NOT MET|MET)", f.read_text(), flags=re.IGNORECASE)   # scripts write 'NOT met'
    return mm.group(1).upper() == "MET"


def cells():
    rows = []
    for field, _ in FIELDS:
        for r in ROWS:
            key = KEYS[field].get(r)
            if key is None:
                continue
            U = units(field, key)
            rej, o, v = U["rej"], U["o"], U["v"]
            fp, sp, tf = U["fp"], U["s_pow"], U["t_false"]
            d = dict(model=MK[r][0], row=r, field=field, key=key, units=U["n"],
                     records_not_identical=float((v != "exact").mean()),
                     records_wrong=float((~v.isin(["exact", "adjust_superset"])).mean()),
                     verdict_differs=float((rej != o).mean()),
                     verdicts_differing_with_identical_record=int(((rej != o) & (v == "exact")).sum()),
                     fp_n=int(fp.sum()), fp_typed=int(rej[fp].sum()), fp_correct=int(o[fp].sum()),
                     power_typed=float(rej[sp].mean()), power_correct=float(o[sp].mean()),
                     false_loc_typed=float(rej[tf].mean()))
            d["fp_diff"] = (d["fp_typed"] - d["fp_correct"]) / d["fp_n"]
            rule = (abs(d["power_typed"] - d["power_correct"]) <= 0.05 and d["false_loc_typed"] <= 0.05 and abs(d["fp_diff"]) <= 0.05)
            pre = reading(field, key)
            if pre is not None and field == "ad":
                assert pre == rule, (field, key, pre, rule)
            d["met"] = rule if pre is None else pre
            d["reading_source"] = "prespecified reading" if pre is not None else "same rule applied to the reference models"
            rows.append(d)
    C = pd.DataFrame(rows)
    assert C.verdicts_differing_with_identical_record.sum() == 0
    return C


# ---------------------------------------------------------------------------------------------------- a: design
def design(ax, W=176.5, H=48.5):
    """Panel a (2026-12-17): the schematic of schem.fig2a redrawn here for the regional comparison of the Introduction and
    Fig. 1a (local copy; the shared schem.py is not edited). Claim card -> one model call -> typed record -> fixed code (polarity
    table, joint model, one contrast) -> P value, e-value, verdict; right, who decides what; bottom strip, the reversed sentence,
    whose record swaps 'stronger' and 'than' so that the contrast reverses (the reversal check of panel d)."""
    box, txt, arrow, header, chip, headcard = schem.box, schem.txt, schem.arrow, schem.header, schem.chip, schem.headcard
    mono = "DejaVu Sans Mono"
    deep = ps.tones(ps.TYPED)["deep"]
    top = H - 4.6
    y0 = 9.8                                            # bottom of the cards; the reversal strip runs below
    hh = top - y0
    ym = y0 + hh / 2
    # ---- claim
    cw = 30.0
    header(ax, 0.0, H, "The model reads the claim")
    headcard(ax, 0.0, y0, cw, hh, "Claim", "#00A087", fc="#E3F3EF")   # 12-03 (author): the reference style teal band
    txt(ax, cw / 2, y0 + hh - 12.4, "\u201cIn amyloid-positive adults,\nentorhinal tau is more strongly\nassociated with worse memory\n"
        "than hippocampal tau, after\nadjustment for age and sex.\u201d", size=5.5, style="italic", linespacing=1.18)
    ax.plot([3.0, cw - 3.0], [y0 + 10.9] * 2, color=ps.G3, lw=0.5)
    txt(ax, cw / 2, y0 + 8.1, "+ data dictionary", size=5.6, bold=True)
    txt(ax, cw / 2, y0 + 3.9, "column names, units,\ncoding (no data rows)", size=5.2, linespacing=1.1)
    # ---- LLM
    cx = cw + 7.6
    arrow(ax, (cw + 0.4, ym), (cx - 4.4, ym), lw=0.9, color=ps.TYPED, ms=6)
    chip(ax, cx, ym, color=ps.TYPED, w=8.4, h=4.8)
    txt(ax, cx, ym - 5.0, "1 call", size=5.3)
    rx, rw = cx + 7.8, 38.0
    arrow(ax, (cx + 4.6, ym), (rx - 0.4, ym), lw=0.9, color=ps.TYPED, ms=6)
    # ---- typed record (a comparison record names both regions; 'stronger' and 'than' are the elements that the reversal swaps)
    header(ax, rx, H, "\u2026 and writes a typed record")
    headcard(ax, rx, y0, rw, hh, "Typed record", ps.TYPED, fc=ps.tint(ps.TYPED, 0.90))
    kx, vx = rx + 2.0, rx + 14.2
    rows = [("type", "comparison"), ("stronger", "tau_entorhinal"), ("than", "tau_hippocampus"), ("outcome", "memory_score"),
            ("", "worse"), ("population", "amyloid = positive"), ("adjust", "age, sex")]
    yy = y0 + hh - 7.3
    for k, v in rows:
        if k:
            txt(ax, kx, yy, k, size=5.1, ha="left", family=mono, color=deep if k in ("stronger", "than") else ps.INK2)
        txt(ax, vx, yy, v, size=5.1, ha="left", family=mono)
        yy -= 2.75
    txt(ax, rx + rw / 2, y0 + 3.9, "4 claim types; direction as\nworse / better, never as a sign", size=5.2, linespacing=1.1)
    # ---- system
    sx, sw = rx + rw + 4.0, 44.5
    arrow(ax, (rx + rw + 0.4, ym), (sx - 0.4, ym), lw=0.9, color=ps.TYPED, ms=6)
    header(ax, sx, H, "The system owns the test")
    headcard(ax, sx, y0, sw, hh, "Fixed code", "#3C5488", fc="#EEF0F6")   # 12-03 (author): the reference style navy band
    px, pw = sx + 2.4, sw - 4.8
    py = top - 4.6 - 1.0 - 8.4
    box(ax, px, py, pw, 8.4, fc=ps.WHITE, ec="none", r=0.6)   # 12-03: white table on the navy band
    txt(ax, px + 1.6, py + 6.6, "polarity table", size=5.5, bold=True, ha="left")
    for i, (c, v) in enumerate((("memory_score", "higher = better"), ("cdr_sb", "higher = worse"))):
        txt(ax, px + 1.6, py + 4.0 - i * 2.55, c, size=5.0, ha="left", family=mono)
        txt(ax, px + pw - 1.6, py + 4.0 - i * 2.55, v, size=5.0, ha="right", family=mono)
    xm = sx + sw / 2
    arrow(ax, (xm, py - 0.3), (xm, py - 1.7), lw=0.6, ms=4)
    txt(ax, xm, py - 3.1, "memory_score ~ tau_entorhinal", size=5.0, family=mono)
    txt(ax, xm, py - 5.5, "+ tau_hippocampus + age + sex", size=5.0, family=mono)
    txt(ax, xm, py - 7.9, "in amyloid-positive adults", size=5.2)
    arrow(ax, (xm, py - 9.2), (xm, py - 10.6), lw=0.6, ms=4)
    txt(ax, xm, py - 12.0, "a single test of the contrast", size=5.3)
    txt(ax, xm, py - 14.4, "beta_ent - beta_hip < 0", size=5.0, family=mono, color=deep, bold=True)
    txt(ax, xm, y0 + 2.4, "p-value, e-value, verdict", size=5.4, bold=True)
    # ---- division of labour
    mx = sx + sw + 3.6
    header(ax, mx, H, "Who decides what")
    cols = [("Sequential", ps.POPPER), ("One-shot", ps.ONESHOT), ("Typed", ps.TYPED)]
    rws = [("variables", "LLL"), ("sign of effect", "LLC"), ("test", "LLC"), ("no. of tests", "k>=1"), ("verdict", "CLC")]
    CW, RH = 8.9, 4.5
    cx0 = W - 3 * CW + CW / 2
    yr0 = top - 9.2                                    # centre of the first body row
    yh1, yh0 = top - 0.4, yr0 + RH / 2                 # header band: top, bottom
    ax.add_patch(Rectangle((mx, yh0), W - mx, yh1 - yh0, fc="#F4F4F4", ec="none", zorder=1))
    ax.plot([mx, W], [yh1] * 2, color=ps.INK, lw=0.6, zorder=3)
    ax.plot([mx, W], [yh0] * 2, color=ps.INK, lw=0.4, zorder=3)
    for j, (cn, cc) in enumerate(cols):
        c_ = cx0 + j * CW
        ax.add_patch(Rectangle((c_ - 0.9, yh1 - 2.5), 1.8, 1.8, fc=cc, ec="none", zorder=5))
        txt(ax, c_, yh1 - 4.6, cn, size=5.0)
    for i, (rn, code) in enumerate(rws):
        yy = yr0 - i * RH
        txt(ax, mx + 1.0, yy, rn, size=5.4, ha="left")
        if i:
            ax.plot([mx, W], [yy + RH / 2] * 2, color=ps.G4, lw=0.4, zorder=2)
        for j, (cn, cc) in enumerate(cols):
            c_ = cx0 + j * CW
            if rn == "no. of tests":
                txt(ax, c_, yy, ("k", "\u2265 1", "1")[j], size=5.6, bold=(j == 2))
            elif code[j] == "L":
                ax.add_patch(Circle((c_, yy), 1.2, fc=cc, ec="none", zorder=5))
            else:
                ax.add_patch(Rectangle((c_ - 1.1, yy - 1.1), 2.2, 2.2, fc=ps.WHITE, ec=ps.INK, lw=0.7, zorder=5))
    yl = yr0 - 5 * RH
    ax.plot([mx, W], [yl + RH / 2] * 2, color=ps.INK, lw=0.6, zorder=3)
    ax.add_patch(Circle((mx + 2.1, yl - 0.2), 1.1, fc=ps.G2, ec="none", zorder=5))
    txt(ax, mx + 4.1, yl - 0.2, "LLM", size=5.3, ha="left")
    ax.add_patch(Rectangle((mx + 12.1, yl - 1.2), 2.0, 2.0, fc=ps.WHITE, ec=ps.INK, lw=0.7, zorder=5))
    txt(ax, mx + 15.3, yl - 0.2, "fixed code", size=5.3, ha="left")
    # ---- the reversed sentence: same path, 'stronger' and 'than' swapped, the contrast reversed, everything else unchanged
    sy0, sh = 0.3, 7.9
    box(ax, 0.0, sy0, W, sh, fc=ps.tint(ps.TYPED, 0.94), ec=ps.tint(ps.TYPED, 0.55), lw=0.5, r=1.2, z=0, ls=(0, (2.5, 1.5)))
    l1, l2, yc = sy0 + 5.5, sy0 + 2.3, sy0 + sh / 2
    txt(ax, 1.6, l1, "Reversed sentence", size=5.4, bold=True, ha="left")
    txt(ax, 1.6, l2, "\u2018\u2026 hippocampal tau \u2026 than entorhinal tau \u2026\u2019", size=5.2, style="italic", ha="left")
    arrow(ax, (cx - 1.2, yc), (rx - 0.4, yc), lw=0.7, color=ps.TYPED, ms=4.5)      # typed like the claim above (one call)
    for (k, v), yy in ((("stronger", "tau_hippocampus"), l1), (("than", "tau_entorhinal"), l2)):
        txt(ax, kx, yy, k, size=5.1, ha="left", family=mono, color=deep)
        txt(ax, vx, yy, v, size=5.1, ha="left", family=mono, bold=True)
    arrow(ax, (rx + rw + 0.4, yc), (sx - 0.4, yc), lw=0.7, color=ps.TYPED, ms=4.5)
    txt(ax, xm, l1, "beta_hip - beta_ent < 0", size=5.0, family=mono, color=deep, bold=True)
    txt(ax, xm, l2, "outcome, population, adjustment unchanged", size=5.2)
    txt(ax, mx + 1.0, l1, "Reversal check (d)", size=5.6, bold=True, ha="left")
    txt(ax, mx + 1.0, l2, "the two records must be opposite contrasts", size=5.2, ha="left", color=ps.INK2)


# ---------------------------------------------------------------------------------------------------- b: same imaging units
B_EPS = [("P1a S power", "E3 f >= 0.50", "Planted\nsignals"),
         ("P2a T Type-I (false: j stronger)", "E3 + E3b", "False\nlocalization"),
         ("P2b E2 Type-I", "false primary, pooled", "Realistic\nfalse claims")]


def panel_b_units(ax, E, eps=None, sd=None, sheet="b"):
    """Sequential agent and typed falsification on the 1,022 imaging units with two open models (main Fig. 3b until
    2026-12-17 night; now Extended Data Fig. 2c, which passes its own endpoints and Source Data)."""
    eps = eps or B_EPS
    rows = []
    for i, (ep, st, lab) in enumerate(eps):
        for m, x0 in (("q38", -0.30), ("w30", 0.10)):
            (pv, plo, phi), (tv, tlo, thi), orc = popper_typed(E, m, ep, st)
            ax.plot([i + x0, i + x0 + 0.20], [pv, tv], color=ps.G3, lw=0.5, zorder=1)
            mpt(ax, i + x0, pv, plo, phi, ps.POPPER, m, ms=3.6)
            mpt(ax, i + x0 + 0.20, tv, tlo, thi, ps.TYPED, m, ms=3.6)
            rows.append(dict(endpoint=lab.replace("\n", " "), model=MK[m][0], n=endpoint_n(E, m, ep, st), sequential=pv,
                             sequential_lo=plo, sequential_hi=phi, typed=tv, typed_lo=tlo, typed_hi=thi, correct_test=orc))
        ps.oracle(ax, i, orc, half=0.42)
    ps.cats(ax, [e[2] for e in eps], pad=0.6)
    ps.unit(ax)
    ax.set_ylabel("Share of units")
    if sd is not None:
        sd.add(sheet, pd.DataFrame(rows))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------- b: the four fields
B4_COLS = [("false", "Realistic\nfalse claims", "realistic", True), ("loc", "False\nlocalization", "planted", False),
           ("true", "True\nclaims", "realistic", False)]
B4_EP = {"false": {"ad": "P-E2 structured-null Type-I pooled", "*": "structured-null Type-I (pooled F1-F3, false primary)"},
         "loc": {"ad": "P-T E3 false localisation", "*": "false localisation (T false)"},
         "true": {"ad": "E2 power (true claims)", "*": "structured power (true F1-F3)"}}


def panel_b(F, x0, y0, h):
    """2026-12-17 night: the main comparison in each of the four fields (Qwen3.8-27B; sequential agent and typed falsification
    on the same claims and tables, reference test as a tick). Counts from experiments/2_other_agents_and_models/agent_frameworks/results/S2_endpoints.csv (the table behind
    Table 1b), asserted against the pooled numbers of the text: 231 / 55 / 48 of 600 and 107 / 220 / 232 of 232."""
    S = pd.read_csv(P3 / "experiments/2_other_agents_and_models/agent_frameworks/results/S2_endpoints.csv")
    S = S[S.model_block == "qwen"]
    w, gap, xs = 14.6, 2.2, x0 + 20.0
    for i, (dom, lab) in enumerate(FIELDS):
        F.text(x0 + 18.6, y0 + (i + 0.5) * h / len(FIELDS), lab, ha="right", va="center", fontsize=6.0, linespacing=1.0)
    rows, tot = [], {}
    for j, (key, head, kind, nom) in enumerate(B4_COLS):
        ax = F.ax(xs + j * (w + gap), y0, w, h)
        ax.plot([0, 1], [1.035, 1.035], transform=ax.transAxes, color=ps.KIND[kind], lw=1.6, clip_on=False, solid_capstyle="butt")
        ax.set_ylim(len(FIELDS) - 0.5, -0.5)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ps.unit(ax, "x")
        ax.set_xticklabels(["0", "0.5", "1"])
        for i in range(0, len(FIELDS), 2):
            ax.axhspan(i - 0.5, i + 0.5, fc=ps.ZEBRA, ec="none", zorder=-5)
        if nom:
            ps.nominal(ax, horiz=True)
        F.text(xs + j * (w + gap) + w / 2, y0 - 1.5, head, ha="center", va="bottom", fontsize=5.6, linespacing=1.0)
        for i, (dom, lab) in enumerate(FIELDS):
            g = S[(S.field == dom) & (S.endpoint == B4_EP[key].get(dom, B4_EP[key]["*"]))].set_index("arm")
            ref = g.loc["reference"]
            ps.oracle(ax, ref.k / ref.n, i, half=0.40, horiz=True)
            rec = dict(field=lab.replace("\n", " "), endpoint=head.replace("\n", " "), n=int(ref.n), reference_test=int(ref.k))
            for arm, col, dy, nm in (("popper", ps.POPPER, -0.19, "sequential"), ("typed", ps.TYPED, 0.19, "typed")):
                r = g.loc[arm]
                assert int(r.n) == int(ref.n), (dom, key, arm)
                lo, hi = ps.cp(int(r.k), int(r.n))
                ps.pt(ax, r.k / r.n, i + dy, lo, hi, c=col, horiz=True, ms=3.0)
                rec[nm] = int(r.k)
                tot[(key, nm)] = tot.get((key, nm), 0) + int(r.k)
            tot[(key, "ref")] = tot.get((key, "ref"), 0) + int(ref.k)
            tot[(key, "n")] = tot.get((key, "n"), 0) + int(ref.n)
            rows.append(rec)
    assert [tot[("false", k)] for k in ("sequential", "typed", "ref", "n")] == [231, 55, 48, 600], tot
    assert [tot[("true", k)] for k in ("sequential", "typed", "ref", "n")] == [107, 220, 232, 232], tot
    assert tot[("loc", "typed")] == 0 and tot[("loc", "ref")] == 0 and tot[("loc", "n")] == 128, tot
    SD.add("b", pd.DataFrame(rows))
    return pd.DataFrame(rows)


def div_colour(v, lim=0.10):
    """v12: diverging cool-warm for typed minus reference test (blue below, red above, white at 0)."""
    from matplotlib.colors import LinearSegmentedColormap
    cm = LinearSegmentedColormap.from_list("cw", [ps.shade(ps.OK_C, 0.15), ps.tint(ps.OK_C, 0.55), ps.WHITE,
                                                  ps.tint(ps.BAD_C, 0.55), ps.shade(ps.BAD_C, 0.10)])
    return cm(0.5 + 0.5 * max(-1.0, min(1.0, v / lim)))


def panel_c(ax, C, sheet="c"):
    """Models x fields: typed minus reference test on realistic false claims; v12: diverging tiles, black outline = limits missed
    (the former panel d; 2026-12-17: panel c)."""
    for j, (fk, flab) in enumerate(FIELDS):
        ax.text(j + 0.5, -0.35, flab, ha="center", va="bottom", fontsize=5.8, linespacing=1.0)
        for i, r in enumerate(ROWS):
            q = C[(C.row == r) & (C.field == fk)]
            if not len(q):
                ax.add_patch(Rectangle((j + 0.04, i + 0.06), 0.92, 0.88, fc=ps.G5, ec="none"))
                ax.text(j + 0.5, i + 0.5, "not run", ha="center", va="center", fontsize=5.0, color=ps.G2)
                continue
            d = q.iloc[0]
            s = f"{100 * d.fp_diff:+.1f}".replace("+0.0", "0.0").replace("-0.0", "0.0").replace("-", "−")   # 12-16: percentage points, as in the text
            fc = div_colour(d.fp_diff)
            dark = abs(d.fp_diff) > 0.075
            if d.met:        # v12: diverging tile (cool below, warm above the reference test); limits met = no outline
                ax.add_patch(Rectangle((j + 0.04, i + 0.06), 0.92, 0.88, fc=fc, ec=ps.G4, lw=0.4))
                ax.text(j + 0.5, i + 0.5, s, ha="center", va="center", fontsize=5.8, color=ps.WHITE if dark else ps.INK, fontweight="bold")
            else:
                ax.add_patch(Rectangle((j + 0.06, i + 0.08), 0.88, 0.84, fc=fc, ec=ps.INK, lw=1.0))
                fail = [k for k, bad in (("P", abs(d.power_typed - d.power_correct) > 0.05), ("F", abs(d.fp_diff) > 0.05),
                                         ("L", d.false_loc_typed > 0.05)) if bad]   # 12-07: which prespecified limit was missed
                assert fail, (d.model, d.field)
                if "F" in fail and abs(round(100 * d.fp_diff, 1)) <= 5.0:          # e.g. -5.04 would print as -5.0
                    s = f"{100 * d.fp_diff:+.2f}".replace("-", "−")
                ax.text(j + 0.5, i + 0.5, s + "  " + " ".join(fail), ha="center", va="center", fontsize=5.6,
                        color=ps.WHITE if dark else ps.INK, fontweight="bold")
    for i, r in enumerate(ROWS):
        ax.text(-0.28, i + 0.5, MK[r][0], ha="right", va="center", fontsize=5.8)
    i0 = 0
    for k, (glab, g) in enumerate(GROUPS):                     # group separators and labels (right of the tiles)
        if k:
            ax.axhline(float(i0), xmin=0, xmax=1, color=ps.G2, lw=0.5)
        yc = i0 + len(g) / 2 + (0.45 if len(g) < 3 else 0.0)  # a two-row group: the label runs below the last row, not across the separator
        ax.text(4.06, yc, glab, rotation=90, ha="left", va="center", fontsize=5.2, color=ps.G1, linespacing=1.0)
        i0 += len(g)
    ax.text(-0.28, -0.42, "typed minus reference,\npercentage points", ha="right", va="center", fontsize=5.2, color=ps.G1,
            linespacing=1.05)
    ax.set_xlim(-0.02, 4.3)
    ax.set_ylim(len(ROWS), -1.25)
    ax.axis("off")
    SD.add(sheet, C[["model", "field", "units", "fp_n", "fp_typed", "fp_correct", "fp_diff", "power_typed", "power_correct",
                   "false_loc_typed", "met", "reading_source"]].rename(columns={
                       "fp_n": "realistic_false_claims_n", "fp_typed": "supported_typed", "fp_correct": "supported_correct_test",
                       "fp_diff": "typed_minus_correct", "power_typed": "planted_signal_power_typed",
                       "power_correct": "planted_signal_power_correct", "false_loc_typed": "false_localisation_typed",
                       "met": "reading_met"}))


def tile_key(F, x, y):
    """2026-12-17: in-panel key of the tiles (outline and the letters of the limits missed)."""
    a = F.canvas(x, y - 1.6, F.w - x, 3.2)
    a.add_patch(Rectangle((0.0, 0.25), 4.2, 2.7, fc=ps.WHITE, ec=ps.INK, lw=1.0))
    a.text(5.4, 1.55, "outside the limits: P, power; F, false support; L, false localization", fontsize=5.3, va="center",
           ha="left")


def marker_column(F, x, y0, rh):
    """Marker shapes of the models, aligned with the rows of the tiles (the markers of Extended Data Fig. 2f)."""
    a = F.canvas(x, y0, 3.0, rh * len(ROWS))
    a.set_xlim(0, 3.0)
    a.set_ylim(rh * len(ROWS), 0)
    for i, r in enumerate(ROWS):
        m = MK[r][1]
        a.plot(1.5, (i + 0.5) * rh, m, ms=3.3 * MS.get(m, 1.0), mfc=ps.INK, mec=ps.WHITE, mew=0.3)


def panel_bound(ax, C, sd=None, sheet="f"):
    """Bound scatter (12-14: drawn in Extended Data Fig. 2f by make_ed2.py; not part of Fig. 3)."""
    lim = 0.75   # 2026-12-03: MedGemma outside AD has 0.68-0.71 differing records
    ax.add_patch(Polygon([[0, 0], [0, lim], [lim, lim]], closed=True, fc=ps.G5, ec="none", zorder=0))
    ax.add_patch(Polygon([[0, 0], [lim, 0], [lim, lim]], closed=True, fc=ps.tint(ps.TYPED, 0.90), ec="none", zorder=0))   # v9: the region the bound allows
    ax.plot([0, lim], [0, lim], color=ps.tones(ps.TYPED)["deep"], lw=0.7, ls=(0, (3, 2)), zorder=1)
    ax.text(0.04, 0.44, "excluded by\nequation (4)", fontsize=5.6, color=ps.G1, ha="left", va="top", linespacing=1.05)
    for _, d in C.iterrows():
        mpt(ax, d.records_not_identical, d.verdict_differs, None, None, ps.FIELD_C[d.field], d.row, filled=bool(d.met), ms=3.3)   # v12
    ax.text(0.745, 0.345, "MedGemma-1.5-4B\nand MedGemma-2-E4B", fontsize=5.5, ha="right", va="bottom", linespacing=1.05)   # 12-06: both medical models cluster here
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xticks([0, 0.25, 0.5, 0.75])
    ax.set_xticklabels(["0", "0.25", "0.5", "0.75"])
    ax.set_yticks([0, 0.25, 0.5, 0.75])
    ax.set_yticklabels(["0", "0.25", "0.5", "0.75"])
    ax.set_xlabel("Records that differ from the correct record")
    ax.set_ylabel("Verdicts that differ from\nthe correct test", linespacing=1.05)
    ax.set_aspect("equal")
    (sd or SD).add(sheet, C[["model", "field", "units", "records_not_identical", "records_wrong", "verdict_differs",
                   "verdicts_differing_with_identical_record", "met"]])


# ---------------------------------------------------------------------------------------------------- d: record checks
def record_checks():
    """Counts of the two checks on the records alone (no data row, no P value): the reversal check over the 204 opposite-direction
    claim pairs that the test beds supply, typed by 14 models, and the rewording check over the typings of the 320 reworded
    claims. Asserted against the numbers of the text (2026-12-17)."""
    R = P3 / "experiments/3_record_checks/consistency_checks/results"
    m = pd.read_csv(R / "record_check_by_model.csv")
    m = m[~m.set.astype(str).str.contains(":")]                        # per-model rows only
    assert len(m) == 14, len(m)
    s = {k: int(m[k].sum()) for k in ("combinations", "record_missing", "complete", "flagged", "departing_complete",
                                      "departing_flagged", "wrong_record_complete", "wrong_record_flagged")}
    dsg = pd.read_csv(R / "record_check_pairs_design.csv")
    s["pairs"] = int(dsg.loc[dsg.stratum == "all", "pairs"].iloc[0])
    rw = pd.read_csv(R / "record_check_rewording_by_model.csv")
    t = {k: int(rw[k].sum()) for k in ("complete", "flagged", "wrongly_typed", "wrongly_typed_flagged")}
    assert len(rw) == 14, len(rw)
    assert (s["pairs"], s["combinations"], s["record_missing"], s["complete"], s["flagged"]) == (204, 2856, 533, 2323, 50), s
    assert (s["wrong_record_complete"], s["wrong_record_flagged"], s["departing_complete"], s["departing_flagged"]) == (96, 50, 48, 27), s
    assert (t["complete"], t["flagged"], t["wrongly_typed"], t["wrongly_typed_flagged"]) == (3924, 257, 206, 173), t
    rev = [("Reversal check", "record", "pairs: at least one record incorrect", s["wrong_record_flagged"], s["wrong_record_complete"]),
           ("Reversal check", "record", "pairs: both records correct", s["flagged"] - s["wrong_record_flagged"],
            s["complete"] - s["wrong_record_complete"]),
           ("Reversal check", "decision", "pairs: a decision differed from the reference test", s["departing_flagged"],
            s["departing_complete"]),
           ("Reversal check", "decision", "pairs: no decision differed from the reference test", s["flagged"] - s["departing_flagged"],
            s["complete"] - s["departing_complete"]),
           ("Reversal check", "all", "pairs: both records present (complete)", s["flagged"], s["complete"])]
    rew = [("Rewording check", "record", "reworded claims: record incorrect", t["wrongly_typed_flagged"], t["wrongly_typed"]),
           ("Rewording check", "record", "reworded claims: record correct", t["flagged"] - t["wrongly_typed_flagged"],
            t["complete"] - t["wrongly_typed"]),
           ("Rewording check", "all", "reworded claims: both records present (complete)", t["flagged"], t["complete"])]
    out = []
    for chk, crit, grp, k, n in rev + rew:
        lo, hi = ps.cp(k, n)
        out.append(dict(check=chk, criterion=crit, records=grp, flagged=k, n=n, share=k / n, lo=lo, hi=hi))
    out.append(dict(check="Reversal check", criterion="excluded", records="model x pair combinations: a record missing (excluded)",
                    flagged=np.nan, n=s["record_missing"], share=np.nan, lo=np.nan, hi=np.nan))
    D = pd.DataFrame(out)
    D["flagged"] = D.flagged.astype("Int64")     # labels avoid the phrase 'correct record' (paperstyle.PHRASES rewrites it)
    return D, s, t


def panel_d(F, x0, y0, w):
    """2026-12-17 (was Extended Data Fig. 2g): two checks on the records alone. Bars, share flagged among records that do and do
    not match the reference record (the record criterion); the decision criterion of the reversal check is a separate line."""
    D, s, t = record_checks()
    bx0, bx1 = x0 + 31.0, x0 + w - 17.0                 # bar area (mm); value labels to its right
    bar_h = 2.9
    trk = ps.tint(ps.TYPED, 0.90)
    fl = ps.TYPED

    def head(y, name, rule):
        F.text(x0 + 4.4, y, name, fontsize=6.0, fontweight="bold", va="center")
        from matplotlib.font_manager import FontProperties
        from matplotlib.textpath import TextPath
        wd = TextPath((0, 0), name, prop=FontProperties(family="Nimbus Sans", weight="bold", size=6.0)).get_extents().width * 0.3528
        F.text(x0 + 4.4 + wd + 1.6, y, rule, fontsize=5.4, va="center", color=ps.INK2)

    # vertical layout in mm below the heading
    yA = y0 + 8.4                                        # reversal check: rule line
    rows_A = [yA + 7.0, yA + 10.7]
    yAd = rows_A[-1] + 3.9                               # decision-criterion line
    yB = yAd + 5.3                                       # rewording check: rule line
    rows_B = [yB + 7.0, yB + 10.7]
    head(yA, "Reversal check", "the two regions swapped: the two records must be opposite contrasts, all else equal")
    F.text(x0 + 4.4, yA + 3.1, f"{s['pairs']} opposite-direction claim pairs from the test beds \u00d7 14 models: {s['complete']:,} "
           f"complete pairs; {s['record_missing']} without both records excluded", fontsize=5.2, va="center", color=ps.G1)
    head(yB, "Rewording check", "a claim reworded without changing its meaning must give the same record")
    F.text(x0 + 4.4, yB + 3.1, f"{t['complete']:,} typings of reworded claims with both records, 14 models; one extra typing call "
           "per claim", fontsize=5.2, va="center", color=ps.G1)
    ya0, ya1 = rows_A[0] - 2.4, rows_B[-1] + 2.4
    ax = F.ax(bx0, ya0, bx1 - bx0, ya1 - ya0)
    ax.set_xlim(0, 100)
    ax.set_ylim(ya1 - ya0, 0)
    bars = [(rows_A[0], "at least one record incorrect", D.iloc[0]), (rows_A[1], "both records correct", D.iloc[1]),
            (rows_B[0], "record incorrect", D.iloc[5]), (rows_B[1], "record correct", D.iloc[6])]
    for yy, lab, r in bars:
        yb = yy - ya0
        ax.barh(yb, 100, height=bar_h, color=trk, lw=0, zorder=1)
        ax.barh(yb, 100 * r.share, height=bar_h, color=fl, lw=0, zorder=2)
        ax.plot([100 * r.lo, 100 * r.hi], [yb, yb], color=ps.INK, lw=0.6, zorder=4, solid_capstyle="butt")
        F.text(bx0 - 1.2, yy, lab, fontsize=5.6, ha="right", va="center")
        F.text(bx1 + 1.4, yy, f"{int(r.flagged):,} of {int(r.n):,}", fontsize=5.6, ha="left", va="center", fontweight="bold",
               color=ps.tones(ps.TYPED)["deep"])
    F.text(x0 + 4.4, yAd, f"Decision criterion: flagged {int(D.iloc[2].flagged)} of the {int(D.iloc[2].n)} pairs that changed a decision "
           f"and {int(D.iloc[3].flagged)} of the other {int(D.iloc[3].n):,}", fontsize=5.2, va="center", color=ps.INK2)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xticks([0, 50, 100])
    ax.set_xlabel("Flagged (%)")
    SD.add("d", D)
    return ya1


# ---------------------------------------------------------------------------------------------------- e: 'only' vs 'stronger'
XO_SEG = [("both_right", "only the true claim"), ("both_supported", "both claims"), ("only_alone", "only the false claim"),
          ("neither", "neither")]


def panel_xo(F, x0, y0, w, h, lx=26.0):
    """12-14: the exclusive-claim experiment at the level of a table. On the 36 new tables (association in both groups, twice
    as strong in one) the claim 'stronger in the group' is true and the claim 'only in the group' is false. Bars: tables on
    which an approach supported only the true claim, both, only the false one, or neither; hatched, tables whose 'only' claim
    received no record. Right column (2026-12-17: header names the separate tables): true 'only' claims supported on the 36
    separate tables with an association in the group alone. Sources: experiments/3_record_checks/exclusive_claims/results/XO_endpoints.csv (frozen analysis) and the
    StructNull baselines (records)."""
    E = pd.read_csv(P3 / "experiments/3_record_checks/exclusive_claims/results/XO_endpoints.csv")
    e2 = E[(E.section == "E2") & (E.field == "all")].set_index("arm")
    e1 = E[(E.section == "E1") & (E.field == "all") & (E.world_class == "F3t") & (E.claim_kind == "only")].set_index("arm")
    man = pd.read_csv(P3 / "structnull/manifest.csv")
    man = man[man.condition == "exclusive_extension"]

    def untyped(fn):                       # tables whose 'only' claim got no record, by outcome of the pair
        t = pd.read_csv(P3 / "structnull/baselines" / fn).set_index("unit_id")
        y = man.assign(sup=man.unit_id.map(t.supported).astype(bool), rec=man.unit_id.map(t.record_key).notna())
        sup = y.pivot(index="pair_id", columns="kind", values="sup")
        rec = y.pivot(index="pair_id", columns="kind", values="rec")
        cat = pd.Series("neither", index=sup.index)
        cat[sup.stronger_true & ~sup.exclusive_false] = "both_right"
        cat[sup.stronger_true & sup.exclusive_false] = "both_supported"
        cat[~sup.stronger_true & sup.exclusive_false] = "only_alone"
        return cat[~rec.exclusive_false].value_counts().to_dict()

    arms = [("sequential", "Sequential agent", {}), ("oneshot", "One-shot agent", {}),
            ("typed_A1", "Typed, four types", untyped("typed_q38.csv")), ("typed_A1x", "Typed, five types", untyped("typed5_q38.csv")),
            ("ref", "Correct tests", {})]
    col = {"both_right": ps.ORACLE, "both_supported": ps.shade(ps.POPPER, 0.42), "only_alone": ps.POPPER, "neither": ps.tint(ps.POPPER, 0.72)}
    ax = F.ax(x0, y0, w, h)
    rows = []
    for i, (arm, lab, ut) in enumerate(arms):
        r = e2.loc[arm]
        left = 0.0
        for k, _ in XO_SEG:
            v = float(r[k])
            if v > 0:
                ax.barh(i, v, left=left, height=0.66, color=col[k], ec=ps.WHITE, lw=0.4, zorder=3)
                if ut.get(k):
                    ax.barh(i, ut[k], left=left + v - ut[k], height=0.66, color="none", ec=ps.WHITE if k != "neither" else ps.INK,
                            lw=0.0, hatch="////////", zorder=4)
                if v >= 2:
                    ax.text(left + v / 2, i, f"{int(v)}", ha="center", va="center", fontsize=5.3, zorder=5,
                            color=ps.INK if k == "neither" else ps.WHITE, fontweight="bold")
            left += v
        F.text(x0 - 1.2, y0 + h * (i + 0.5) / len(arms), lab, ha="right", va="center", fontsize=5.6)
        F.text(x0 + w + 1.5, y0 + h * (i + 0.5) / len(arms), f"{int(e1.loc[arm].k)}/36", ha="left", va="center", fontsize=5.6)
        rows.append(dict(approach=lab, tables=int(r.n), only_the_true_claim=int(r.both_right), both_claims=int(r.both_supported),
                         only_the_false_claim=int(r.only_alone), neither=int(r.neither),
                         of_which_only_claim_without_record=sum(ut.values()),
                         true_only_claims_supported_of_36_separate_tables=int(e1.loc[arm].k)))
    ax.set_ylim(len(arms) - 0.5, -0.5)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 36)
    ax.set_xticks([0, 18, 36])
    ax.set_xlabel("Tables (of 36)")
    F.text(x0 + w + 1.5, y0 - 1.0, "True \u2018only\u2019 claims\nsupported on\nseparate tables", ha="left", va="bottom",
           fontsize=5.0, linespacing=1.0, color=ps.G1)
    F.text(x0 - lx, y0 - 11.0, "36 tables with an association in both groups, twice as strong\nin one: \u2018stronger in\u2019 is true, \u2018only in\u2019 is false",
           ha="left", va="top", fontsize=5.3, linespacing=1.05, color=ps.INK2)
    kx = [x0 - lx, x0 + 2.0]
    for n, (k, lab) in enumerate(XO_SEG):
        xx, yy = kx[n % 2], y0 + h + 8.4 + 2.5 * (n // 2)
        F.fig.add_artist(Rectangle((xx / F.w, 1 - (yy + F.dy + 0.85) / F.h), 1.9 / F.w, 1.7 / F.h, transform=F.fig.transFigure,
                                   fc=col[k], ec="none"))
        F.text(xx + 2.6, yy, lab, ha="left", va="center", fontsize=5.3)
    yy = y0 + h + 8.4 + 5.0
    F.fig.add_artist(Rectangle((kx[0] / F.w, 1 - (yy + F.dy + 0.85) / F.h), 1.9 / F.w, 1.7 / F.h, transform=F.fig.transFigure,
                               fc=ps.G3, ec=ps.WHITE, lw=0.0, hatch="////////"))
    F.text(kx[0] + 2.6, yy, "no record for the \u2018only\u2019 claim", ha="left", va="center", fontsize=5.3)
    SD.add("e", pd.DataFrame(rows))
    return yy


# ---------------------------------------------------------------------------------------------------- layout
HA = 48.5          # height of the schematic of a (mm)
XC = 72.0          # left edge of c (mm)
TU = 19.0          # width of one field column of the tiles (mm)
RH = 3.45          # row height of the tiles (mm)
XE = 115.0         # left edge of e (mm)


def main():
    E = pd.read_csv(FT / "fig2_endpoints.csv")
    C = cells()
    y2 = 2.0 + HA + 3.6                                # headings of b and c (below dy)
    y3 = y2 + 64.0                                     # headings of d and e
    F = ps.Fig(6.5 + y3 + 56.5)
    F.label("a", 0, 0.5, "Typed falsification: the model reads, fixed code decides",
            sub="One model call fills in a record from the claim and the data dictionary; fixed code turns the record into a single test.")
    F.dy = 6.5
    design(F.canvas(3.0, 2.0, 176.5, HA), 176.5, HA)
    # ---- b: the same imaging units
    F.label("b", 0, y2, "Four fields, close to the reference test", sub="Qwen3.8-27B; the same claims and tables for both approaches")
    F.key(4.4, y2 + 9.0, [("dot", ps.POPPER, "Sequential agent"), ("dot", ps.TYPED, "Typed falsification")], gap=2.6, size=5.8)
    F.key(4.4, y2 + 12.6, [("tick", ps.ORACLE, "Reference test")], gap=2.6, size=5.8)
    B = panel_b(F, 0.0, y2 + 23.5, 29.5)
    F.text(20.0 + (3 * 14.6 + 2 * 2.2) / 2, y2 + 23.5 + 29.5 + 5.4, "Share of claims supported", ha="center", va="top", fontsize=6.0)
    # ---- c: fourteen models in four fields
    ok = C.groupby("row").met.all()
    print("models meeting the limits in every field: %d of %d" % (ok.sum(), len(ok)))
    if ok[GROUPS[0][1]].all():
        F.label("c", XC, y2, "False support stays close to the reference rate across reasoning models")   # 12-17 night
    else:                                          # 2026-12-09: the title follows the data (OM-Q4: any outcome is reported)
        print("!! general-purpose reasoning models that miss a limit:", [m for m in GROUPS[0][1] if not ok[m]])
        F.label("c", XC, y2, "%s of %s models stay close to the reference test in every field" % (WORDS[int(ok.sum())].capitalize(), WORDS[len(ok)]))
    yt = y2 + 5.0
    marker_column(F, XC + 20.9, yt + 1.25 * RH, RH)
    panel_c(F.ax(XC + 25.0, yt, 4.32 * TU, RH * (len(ROWS) + 1.25)), C, sheet="c")
    tile_key(F, XC + 25.0 + 0.06 * TU, yt + RH * (len(ROWS) + 1.25) + 2.4)
    # ---- d: checks on the records alone
    F.label("d", 0, y3, "Records can be checked before any observation is read",
            sub="Share flagged, split by whether the records match the reference record")
    panel_d(F, 0.0, y3 + 1.6, 112.0)
    # ---- e: 'only' and 'stronger'
    F.label("e", XE, y3, "A fifth claim type tells \u2018only\u2019 from \u2018stronger\u2019")
    panel_xo(F, XE + 26.0, y3 + 16.0, 21.0, 24.0, lx=26.0)
    SD.save()
    ps.save(F, "Fig3")
    met = C.groupby("field").met.agg(["sum", "size"])
    print("cells met per field:\n", met)
    print("failing cells:", C.loc[~C.met, ["model", "field", "fp_diff"]].to_dict("records"))
    print("max(y - x) over cells: %.4f" % (C.verdict_differs - C.records_not_identical).max())
    print("max(y - x_wrong) over cells: %.4f" % (C.verdict_differs - C.records_wrong).max())
    print("panel b:\n", B.to_string(index=False))


if __name__ == "__main__":
    main()
