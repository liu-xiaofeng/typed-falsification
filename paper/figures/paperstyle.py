"""paperstyle v3 (2026-11-18; v6 additions 2026-11-25: ZEBRA, Fig.strip, zebra, v6_ed; v9 2026-12-02: tonal depth,
see tones/stems/ribbon/vlabel): Nature-style system for all P3 figures
(main + Extended Data).

ONE RULE FOR COLOUR - it encodes WHO DECIDES THE TEST, in every figure:
    red     sequential agentic falsification (POPPER): the LLM designs k sub-tests, evidence is aggregated
    teal    one-shot code agent (same LLM, one python tool, one verdict)
    navy    typed claims (this work): the LLM writes a record, the system compiles and runs one test
    ink     the pre-specified correct test;  grey = humans / context / non-method categories
Hues since v7 (2026-12-01) are those of the house style (NPG palette: #E64B35, #00A087, #3C5488); until v6 they
were the Wong palette (#D55E00, #009E73, #0072B2), the same three hue families.
MODELS are never a colour: they are marker shapes (o Qwen3.8, v Qwen3-30B, s Gemini, D Claude, ^ GPT) and direct labels.
Open marker = reference condition, filled = alternative (permutation -> structured; no conventions -> conventions).

Geometry: figures are 180 mm wide, laid out in millimetres from the top-left corner (Fig.ax / Fig.canvas / Fig.label).
Type: Helvetica clone (Nimbus Sans), 5-7 pt, panel letters 8 pt bold lower case; axes 0.5 pt, ticks out, no grid, no box.
Export: editable PDF (TrueType 42) + SVG (live text) + TIFF 600 dpi + PNG preview; QA on every save; source data per panel."""
import sys
from pathlib import Path

import numpy as np

P3 = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent


class _Keys(dict):
    def __missing__(self, k):          # in this release the neutral name is the key
        return k


def _run_keys():
    """Neutral model names -> internal run keys (names of stored result folders and files). In this release the result
    files carry the neutral names, so the map is empty and the neutral name is the key."""
    import json
    import re
    f = P3 / "paper/run_keys.md"
    m = re.search(r"```json run-keys\n(.*?)\n```", f.read_text(encoding="utf-8"), re.S) if f.exists() else None
    return _Keys(json.loads(m.group(1)) if m else {})


RK = _run_keys()
MM = 1 / 25.4

# ---------------------------------------------------------------------------------------------------- colours
# v7 (2026-12-01): house style of an earlier paper of the authors. Three saturated
# hues of the NPG palette, cool slate inks and greys, light bands and grid. The meaning of colour is unchanged.
POPPER, ONESHOT, TYPED = "#E64B35", "#00A087", "#2D6CDF"   # v8: typed falsification in a bright cobalt (was navy #3C5488)
# v8 accents for categories that are NOT methods (kinds of test bed, classes of claims, tracer families), after the pastel,
# filled look of Jasodanand et al., Nat. Commun. 2025 (PMC12339743) and of an earlier paper of the authors
SKY, OLIVE, ROSE = "#4DBBD5", "#8FA63A", "#E0709F"
# v11 (2026-12-02): GLOBAL COLOUR SYSTEM, one correspondence in every figure (author feedback: no yellow or brown-yellow areas, no
# figure that is all red or all blue; nature-figure skill: unified families, one signal + one neutral + one accent family,
# cool/warm for agreement/deviation, light neutral for 'other', never remap a meaning to another hue).
#   R1 approaches: sequential agent red, one-shot teal, typed claims cobalt, correct test ink (ticks, dots, thin stems only),
#      Fisher-R1 (a trained agent) plum.
#   R2 outcomes: agrees / correct / testable / discovered / reproduced = cobalt (pale cobalt = correct with extras);
#      wrong / error / disagrees / differs / false discovery = red (salmon = the lighter member); declined / none / other =
#      RESID (residual only).
#   R3 amber retired. Untestable / blocked = the slate-lilac ramp of the NMI baseline palette.
#   R4 kinds of test bed = tabs, card tints and pale bands only (KIND, KIND_BAND); as separate series (KIND_SERIES) false claims
#      are warm (realistic red, localisation deep red), planted / true signals cool (cobalt), shuffled data grey.
#   R6 tracers: amyloid sky, tau slate-lilac, FDG mint, other grey.
SALMON, RED_DK = "#F39B7F", "#9E2A1E"
RESID = "#E4E6EA"
SL_DEEP, SL_MID, SL_PALE = "#484878", "#7884B4", "#B4C0E4"
FISHER = "#9A4D8E"
# v12 (2026-12-02, author: a figure dominated by one hue family is hard to read). PRINCIPLE: hue encodes the variable that varies
# within the panel. Approach hues are fixed (above); a panel with ONE approach names it in a tab and gives hue to what varies
# (kind of test bed, outcome, rule, data source, field, tracer). Distinct categories = distinct hue families; tones only for
# ordered levels or sibling conditions. The v11 names below are kept and re-pointed to v12 colours.
# 2026-12-02 (author): kinds of test bed back to the v9 colours of Fig. 1 (amber / violet), in every figure for consistency;
# no red-with-green pairing. PINK_K / GREEN_K keep their v12 values for their other uses (tracer, annotator group, field).
PINK_K, GREEN_K = "#D6619B", "#4DA167"
AMBER_K, VIOLET_K = "#EE8A2E", "#7B55B0"   # 12-03 (author): the reference style tracer colours (FBP orange, FTP violet)                   # realistic false claims (amber); planted signal & localisation (violet)
SLATE_K = "#8491B4"                        # 12-03: shuffled data = the reference style slate (was grey)
KIND = {"shuffled": SLATE_K, "realistic": AMBER_K, "planted": VIOLET_K}                 # tabs, card edges, series, bar fills
KIND_BAND = {"shuffled": "#F0F2F7", "realistic": "#FEF5EC", "planted": "#F5F1FA"}   # 12-02 (author): lighter bands      # pale bands and card fills
KIND_SERIES = {"shuffled": SLATE_K, "realistic": AMBER_K, "localisation": VIOLET_K, "planted": VIOLET_K}
# outcomes (every figure)
OK_C, BAD_C, PART_C = "#2D6CDF", "#E64B35", "#4DBBD5"      # correct / wrong / partial (defensible, correct with extras)
# literature figures
MINT, PINK_L, NAVY, VIOLET_T = "#66C2A5", "#E78AC3", "#3C5488", "#7E57C2"
UNTEST = {"dict": MINT, "form": PINK_L, "vague": RESID}    # variable or population absent; logical form; direction unstated
TRACER = {"amyloid": GREEN_K, "tau": VIOLET_T, "fdg": "#4DBBD5", "other": "#B0B6BF"}     # tau violet: circles / tiles only
FIELD_C = {"ad": NAVY, "soc": "#4DBBD5", "gen": PINK_L, "nh": "#8491B4"}   # 12-02: no mint next to pink                      # only where fields share one panel
AMBER, VIOLET = SALMON, SL_MID     # retired names (v11): aliases only, so that no old call can draw yellow or saturated violet
ORACLE = "#1F2328"
INK, INK2 = "#1F2328", "#5A6068"
G1, G2, G3, G4, G5 = "#5A6068", "#8A8F98", "#B5BAC1", "#DADDE1", "#F1F2F4"
WHITE = "#FFFFFF"
ZEBRA = "#F4F5F7"   # alternate-row band of small-multiple dot plots (v6); = BAND of the house style
GRID = "#E6E8EB"    # light grid on value axes (v7)
T_TITLE, T_SUB = 7.0, 5.6   # bold panel heading and grey sub-heading (v7)
METHOD = {"popper": ("Sequential agent (POPPER)", POPPER), "oneshot": ("One-shot agent", ONESHOT),
          "typed": ("Typed claims", TYPED), "oracle": ("Correct test", ORACLE)}
MODEL = {"q38": ("Qwen3.8-27B", "o"), "w30": ("Qwen3-30B", "v"), RK["gemini"]: ("Gemini 4", "s"),
         "claude": ("Claude 5.5", "D"), "gpt": ("GPT 6", "^")}
SHORT = {"q38": "Qwen3.8-27B", "w30": "Qwen3-30B", RK["gemini"]: "Gemini 4", "claude": "Claude 5.5", "gpt": "GPT 6"}


# ---------------------------------------------------------------------------------------------------- NHANES frontier view
# 2026-12-02 (decision of the corresponding author): the NHANES frontier sequential-agent results in the paper use the PRESPECIFIED rule - a run that
# ended in an agent error counts as not supported, and the later re-runs of errored runs are a sensitivity analysis reported in
# Supplementary Note 6 only. Summaries come from the prespecified outputs; per-run and per-claim files are the original
# (pre-re-run) files wherever a run was re-run, and the production files otherwise.
NH_PRE = P3 / "experiments/1_sequential_agent/health_survey/fx/results_prespecified"
NH_SUP = P3 / "experiments/1_sequential_agent/health_survey/_errored_superseded_20261122/results"
NH_FRONTIER = (RK["gemini_nh"], RK["claude_nh"], RK["gpt_nh"])


def nh_model_summary(key):
    """NH_<key>_summary.txt: prespecified view for the frontier models, production file for the open models."""
    return NH_PRE / f"NH_{key}_summary.txt" if key in NH_FRONTIER else P3 / f"experiments/1_sequential_agent/health_survey/results/NH_{key}_summary.txt"


def nh_run(group, name):
    """Per-run / per-claim JSON of a frontier run group (audit_pp_<key>, nh_<key>_pp): the original file if the run was re-run."""
    f = NH_SUP / group / name
    if f.exists():
        return f
    return P3 / ("experiments/1_sequential_agent/health_survey/fx/results" if group.startswith("audit_pp_") else "experiments/1_sequential_agent/health_survey/results") / group / name


# 2026-12-13 (release): the public release has no per-run files of the agents, so the prespecified verdicts on the 32
# executed NHANES claims are also kept as a per-claim table written from those files (experiments/1_sequential_agent/health_survey/audit/scripts/
# write_release_tables.py). Lab copy: the run file is read; release: the table. P3_USE_RELEASE_TABLES=1 forces the table.
NH_PP_TABLE = P3 / "experiments/1_sequential_agent/health_survey/fx/results/audit_pp_verdicts_by_paper.csv"
_NH_PP = {}


def nh_pp_supported(model, pid):
    """Prespecified verdict of the sequential agent with a frontier model (neutral name gemini_nh, claude_nh or gpt_nh) on
    executed NHANES claim pid: supported and no agent error."""
    import json
    import os
    f = nh_run(f"audit_pp_{RK[model]}", f"{pid}_s1.json")
    if f.exists() and not os.environ.get("P3_USE_RELEASE_TABLES"):
        r = json.load(open(f))
        return bool(r.get("res")) and not r.get("error")
    if not _NH_PP:
        import csv
        for row in csv.DictReader(open(NH_PP_TABLE)):
            _NH_PP[(row["model"], row["paper_id"])] = row["supported"] == "True"
    return _NH_PP[(model, pid)]


_NH_CHECKED = False


def nh_check():
    """Assert that the prespecified and the re-run analyses differ only where expected: Gemini 4 sequential realistic false
    claims (pooled, F1, F2, implicit wording) and false localisation, the no-code counts of those two groups, the agent-error
    counts of Gemini 4 and GPT 6, and the GPT 6 audit block. Anything else raises."""
    global _NH_CHECKED
    if _NH_CHECKED:
        return
    import pandas as pd
    a = pd.read_csv(NH_PRE / "NH_FX_summary_endpoints.csv")
    b = pd.read_csv(P3 / "experiments/1_sequential_agent/health_survey/fx/results/NH_FX_summary_endpoints.csv")
    m = a.merge(b, on=["key", "endpoint", "arm"], suffixes=("_p", "_r"), how="outer", indicator=True)
    assert (m._merge == "both").all()
    diff = {(r.key, r.endpoint, r.arm) for r in m.itertuples() if (r.k_p, r.n_p) != (r.k_r, r.n_r)}
    exp = {(RK["gemini_nh"], e, "sequential") for e in ("structured-null Type-I (pooled F1-F3, false primary)", "Type-I F1", "Type-I F2",
                                                   "Type-I implicit wording (F1-F3)", "false localisation (T false)")}
    assert diff == exp, f"unexpected NH endpoint differences: {sorted(diff ^ exp)}"

    def lines_diff(f1, f2):
        x, y = Path(f1).read_text().splitlines(), Path(f2).read_text().splitlines()
        assert len(x) == len(y), (f1, len(x), len(y))
        return {i + 1 for i, (u, v) in enumerate(zip(x, y)) if u != v}
    d = lines_diff(NH_PRE / "NH_FX_summary.txt", P3 / "experiments/1_sequential_agent/health_survey/fx/results/NH_FX_summary.txt")
    assert d == {3, 4, 5, 8, 9, 13, 14, 33, 63, 64, 65, 67}, f"unexpected NH_FX_summary differences: lines {sorted(d)}"
    for key, exp_l in ((RK["gemini_nh"], {4, 6, 7, 8, 11, 17}), (RK["gpt_nh"], {4}), (RK["claude_nh"], set())):
        d = lines_diff(NH_PRE / f"NH_{key}_summary.txt", P3 / f"experiments/1_sequential_agent/health_survey/results/NH_{key}_summary.txt")
        assert d == exp_l, f"unexpected NH_{key}_summary differences: lines {sorted(d)}"
    _NH_CHECKED = True
    print("[NH view] prespecified rule: differences from the re-run analysis are exactly the expected ones")


def tint(c, f):
    """Mix colour c with white: f = 0 -> c, f = 1 -> white."""
    import matplotlib.colors as mc
    r = np.array(mc.to_rgb(c))
    return mc.to_hex(r + (1 - r) * f)


def shade(c, f):
    """Mix colour c with the ink: f = 0 -> c, f = 1 -> ink (v9: the deep tone of a hue)."""
    import matplotlib.colors as mc
    r, k = np.array(mc.to_rgb(c)), np.array(mc.to_rgb(INK))
    return mc.to_hex(r + (k - r) * f)


def neutral(c):
    """True for greys and the ink (colours without a hue)."""
    import matplotlib.colors as mc
    return mc.rgb_to_hsv(mc.to_rgb(c))[1] < 0.25


# v9 (2026-12-02): TONAL DEPTH. Every hue is used in three tones with fixed jobs:
#   pale  = bands behind a group and the bar of a reference condition (open marker)
#   body  = the bar itself, close to the full hue (colour area)
#   deep  = what is read on top of the bar: interval, marker, value label
# Greys and the ink have no body tone: their bars stay mid-grey so that they never compete with a method colour.
T_PALE, T_BODY, T_DEEP = 0.84, 0.20, 0.34


_TONES = None


def tones(c):
    """v11: the light members of a family keep the family's deep tone: salmon -> red, slate-lilac -> slate."""
    global _TONES
    if _TONES is None:
        _TONES = {SALMON.lower(): dict(pale=KIND_BAND["realistic"], body=SALMON, deep=POPPER, edge=POPPER),
                  SL_MID.lower(): dict(pale=KIND_BAND["planted"], body=SL_MID, deep=SL_DEEP),
                  SL_PALE.lower(): dict(pale=KIND_BAND["planted"], body=SL_PALE, deep=SL_MID),
                  "#8491b4": dict(pale=KIND_BAND["planted"], body="#8491B4", deep=SL_DEEP)}
    import matplotlib.colors as mc
    hx = mc.to_hex(c).lower()
    if hx in _TONES:
        return _TONES[hx]
    if neutral(c):
        return dict(pale=tint(c, 0.86), body=tint(c, 0.50), deep=c)
    return dict(pale=tint(c, T_PALE), body=tint(c, T_BODY), deep=shade(c, T_DEEP))


# v9.1 (2026-12-02, colour rules R1-R3): named tones for sub-categories within one meaning (no new hues, no grey data bars)
#   amber family = the trap / blocked / wrong; cobalt = typed claims, the gold record and what works; red = sequential agent
COB_DEEP, COB_BODY, COB_PALE = shade(TYPED, 0.30), TYPED, tint(TYPED, 0.62)
RED_DEEP, RED_BODY, RED_MID, RED_PALE, RED_FAINT = shade(POPPER, 0.30), tint(POPPER, 0.10), tint(POPPER, 0.42), tint(POPPER, 0.66), tint(POPPER, 0.86)


def kind_of(label):
    """v11 (R4): kind of test bed named by a category label (None if the label names none)."""
    t = str(label).lower().replace("\n", " ")
    if "shuffled" in t:
        return "shuffled"
    if any(w in t for w in ("planted", "localisation", "local.", "power", "true signal", "spike")):
        return "planted"
    if any(w in t for w in ("realistic", "conditional", "regional", "effect modif", "cond.", "false claims", "structured")):
        return "realistic"
    return None


def kind_column(ax, kind, tab=True, band=True):
    """v11 (R4): a whole axes belongs to one kind of test bed - tab over the axes and a pale band behind the data."""
    if not kind:
        return
    if tab:
        ax.plot([0, 1], [1.02, 1.02], transform=ax.transAxes, color=KIND[kind], lw=1.6, clip_on=False, solid_capstyle="butt")
    if band:
        ax.axvspan(*ax.get_xlim(), fc=KIND_BAND[kind], ec="none", zorder=-6)
    ax._v6_zebra = True


def kind_rows(ax, labels, positions=None):
    """v11 (R4): rows of a horizontal plot - pale band of each row's kind of test bed (replaces the zebra bands)."""
    for i, lab in enumerate(labels):
        kd = kind_of(lab)
        y = positions[i] if positions is not None else i
        if kd:
            ax.axhspan(y - 0.5, y + 0.5, fc=KIND_BAND[kd], ec="none", zorder=-6)
    ax._v6_zebra = True


def ramp(c, name=None):
    """v9: sequential ramp of one hue for heat-map cells: white -> pale -> hue -> deep."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list(name or f"ramp{c}", [WHITE, tint(c, 0.72), tint(c, 0.18) if not neutral(c) else tint(c, 0.35),
                                                                   shade(c, 0.30) if not neutral(c) else c])


def lum(c):
    """Relative luminance 0-1 of a colour (for the colour of text printed on it)."""
    import matplotlib.colors as mc
    r, g, b = mc.to_rgb(c)[:3]
    return 0.299 * r + 0.587 * g + 0.114 * b


def ribbon(ax, x, lo, hi, c, z=1.2):
    """v9: interval band of a line chart, in the pale tone of the line."""
    return ax.fill_between(np.asarray(x, float), np.asarray(lo, float), np.asarray(hi, float), color=tint(c, 0.80), lw=0, zorder=z)


def vlabel(ax, x, y, s, c=None, dx=0.0, dy=0.0, size=5.6, ha="left", va="center", bold=True):
    """v9: a key number printed next to its mark, in the deep tone of the series."""
    return ax.text(x + dx, y + dy, s, fontsize=size, ha=ha, va=va, color=tones(c)["deep"] if c else INK,
                   fontweight="bold" if bold else "normal", zorder=6)


def apply():
    import matplotlib as mpl
    mpl.use("Agg")
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Nimbus Sans", "Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "custom", "mathtext.rm": "Nimbus Sans", "mathtext.it": "Nimbus Sans:italic",
        "mathtext.bf": "Nimbus Sans:bold",
        "font.size": 6.5, "axes.titlesize": 6.5, "axes.labelsize": 6.5, "xtick.labelsize": 6.0, "ytick.labelsize": 6.0,
        "legend.fontsize": 6.0, "legend.frameon": False, "legend.handletextpad": 0.4, "legend.borderaxespad": 0.0,
        "legend.labelspacing": 0.3, "legend.handlelength": 1.2,
        "axes.linewidth": 0.5, "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK, "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.0, "ytick.major.size": 2.0,
        "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "axes.labelpad": 2.0,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
        "lines.linewidth": 1.0, "lines.markersize": 4.2, "patch.linewidth": 0.5, "hatch.linewidth": 0.4,
        "figure.facecolor": WHITE, "axes.facecolor": "none", "savefig.facecolor": WHITE,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "figure.dpi": 150,
    })


# ---------------------------------------------------------------------------------------------------- layout in mm
class Fig:
    """A figure laid out in millimetres from the TOP-LEFT corner."""

    def __init__(self, h_mm, w_mm=180.0):
        import matplotlib.pyplot as plt
        self.w, self.h = float(w_mm), float(h_mm)
        self.dy = 0.0   # vertical offset (mm) added to every later placement: room for a heading above an existing layout
        self.fig = plt.figure(figsize=(self.w * MM, self.h * MM))

    def ax(self, x, y, w, h, **kw):
        y = y + self.dy
        return self.fig.add_axes([x / self.w, 1 - (y + h) / self.h, w / self.w, h / self.h], **kw)

    def canvas(self, x, y, w, h):
        """Drawing surface in mm (origin bottom-left of the canvas, y up), for schematics and legends."""
        a = self.ax(x, y, w, h)
        a.set_xlim(0, w)
        a.set_ylim(0, h)
        a.set_aspect("equal")
        a.set_axis_off()
        return a

    def label(self, letter, x, y, title=None, dx=4.4, sub=None):
        """Panel letter (8 pt bold) at (x, y) mm from the top-left, a bold heading on the same line (7 pt: the claim of the
        panel) and an optional grey sub-heading below it (5.6 pt: the setting, or how to read the panel)."""
        y = y + self.dy
        self.fig.text(x / self.w, 1 - y / self.h, letter, fontsize=8, fontweight="bold", ha="left", va="top", color=INK)
        if title:
            self.fig.text((x + dx) / self.w, 1 - (y + 0.22) / self.h, title, fontsize=T_TITLE, fontweight="bold", ha="left", va="top",
                          color=INK)
        if sub:
            self.fig.text((x + dx) / self.w, 1 - (y + 3.55) / self.h, sub, fontsize=T_SUB, ha="left", va="top", color=INK2)

    def strip(self, x, y, text, w=None, size=6.3):
        """Group header across panels: bold text in a light-grey rounded chip (the header style of the schematics)."""
        from matplotlib.patches import FancyBboxPatch
        w = (self.w - x) if w is None else w
        a = self.canvas(x, y, w, 3.6)
        a.add_patch(FancyBboxPatch((0, 0.2), w, 3.2, boxstyle="round,pad=0,rounding_size=0.8", fc=G5, ec="none"))
        a.text(1.2, 1.75, text, fontsize=size, fontweight="bold", ha="left", va="center")
        return a

    def text(self, x, y, s, **kw):
        kw.setdefault("fontsize", 6.0)
        kw.setdefault("ha", "left")
        kw.setdefault("va", "top")
        return self.fig.text(x / self.w, 1 - (y + self.dy) / self.h, s, **kw)

    def key(self, x, y, items, gap=3.0, size=6.0):
        """One-line key. items = [(kind, colour, label)], kind in {'dot', 'open', 'line', 'dash', 'tick', 'box', marker char}."""
        from matplotlib.font_manager import FontProperties
        from matplotlib.textpath import TextPath
        a = self.canvas(x, y - 1.6, self.w - x, 3.2)
        fp = FontProperties(family="Nimbus Sans", size=size)
        cx = 0.0
        for kind, col, lab in items:
            lab = phrases(lab)           # 2026-12-16: measure the label as it will be saved (reference-test vocabulary)
            if kind in ("line", "dash", "tick"):
                a.plot([cx, cx + 3.2], [1.6, 1.6], color=col, lw=1.0 if kind != "dash" else 0.6,
                       ls="-" if kind != "dash" else (0, (3, 2)), solid_capstyle="butt")
                cx += 4.0
            elif kind == "box":
                a.add_patch(__import__("matplotlib.patches", fromlist=["Rectangle"]).Rectangle((cx, 0.7), 2.2, 1.8, fc=col, ec="none"))
                cx += 3.0
            else:
                mk = "o" if kind in ("dot", "open") else kind.strip("_")
                hollow = kind == "open" or kind.endswith("_")
                a.plot(cx + 0.9, 1.6, mk, ms=3.8, mfc=WHITE if hollow else col, mec=col, mew=0.8 if hollow else 0.0)
                cx += 2.4
            a.text(cx, 1.55, lab, fontsize=size, va="center", ha="left", color=col if col in (POPPER, ONESHOT, TYPED) else INK)
            cx += TextPath((0, 0), lab, prop=fp).get_extents().width * 0.3528 + gap
        return a


# ---------------------------------------------------------------------------------------------------- marks
def pt(ax, x, y, lo=None, hi=None, c=INK, m="o", filled=True, ms=3.6, lw=0.8, z=3, horiz=False, alpha=1.0, bar=None):
    """Point estimate with a CI line (no caps). horiz=True: value on the x axis. v8: marks 15% larger, lines 20% heavier.
    v12: bar = fill colour of the bar that stems() draws under the estimate (e.g. the kind of test bed), while the estimate,
    its interval and the bar outline keep the approach colour c."""
    ms, lw = ms * 1.15, lw * 1.2
    if lo is not None and hi is not None:
        if horiz:
            ax.plot([lo, hi], [y, y], color=c, lw=lw, solid_capstyle="round", zorder=z - 1, alpha=alpha)
        else:
            ax.plot([x, x], [lo, hi], color=c, lw=lw, solid_capstyle="round", zorder=z - 1, alpha=alpha)
    px, py = (x, y)
    if filled:
        ln = ax.plot(px, py, m, ms=ms, mfc=c, mec=WHITE, mew=0.4, zorder=z, alpha=alpha)[0]
    else:
        ln = ax.plot(px, py, m, ms=ms, mfc=WHITE, mec=c, mew=0.8, zorder=z, alpha=alpha)[0]
    if bar is not None:
        ln._v12_bar = bar
    return ln


def oracle(ax, x, y, half=0.3, horiz=False, lw=1.0, z=4):
    if horiz:
        ax.plot([x, x], [y - half, y + half], color=ORACLE, lw=lw, solid_capstyle="butt", zorder=z)
    else:
        ax.plot([x - half, x + half], [y, y], color=ORACLE, lw=lw, solid_capstyle="butt", zorder=z)


def nominal(ax, v=0.10, horiz=False, **kw):
    kw = {"color": G2, "lw": 0.5, "ls": (0, (3, 2)), "zorder": 0, **kw}
    return ax.axvline(v, **kw) if horiz else ax.axhline(v, **kw)


def grid(ax, axis="y"):
    """Light grid on a value axis (house style v7)."""
    ax.grid(axis=axis, color=GRID, lw=0.4, zorder=0)
    ax.set_axisbelow(True)


def zero(ax, axis="y"):
    """Mark the value axis of a plot whose values are counted from zero: its point estimates get a filled bar from zero
    (v8, see stems). A plot with two such axes (a scatter) gets none."""
    prev = getattr(ax, "_v8_zero", None)
    ax._v8_zero = axis if prev in (None, axis) else "both"


def unit(ax, axis="y", ticks=(0, 0.5, 1.0), lim=(-0.03, 1.03)):
    """Proportion axis 0-1 with sparse ticks and a light grid."""
    grid(ax, axis)
    zero(ax, axis)
    if axis == "y":
        ax.set_ylim(*lim)
        ax.set_yticks(list(ticks))
        ax.set_yticklabels([f"{t:g}" for t in ticks])
    else:
        ax.set_xlim(*lim)
        ax.set_xticks(list(ticks))
        ax.set_xticklabels([f"{t:g}" for t in ticks])


def cats(ax, labels, pad=0.6, axis="x", **kw):
    n = len(labels)
    if axis == "x":
        ax.set_xticks(range(n))
        ax.set_xticklabels(labels, **kw)
        ax.set_xlim(-pad, n - 1 + pad)
        ax.tick_params(axis="x", length=0, pad=2.5)
    else:
        ax.set_yticks(range(n))
        ax.set_yticklabels(labels, **kw)
        ax.set_ylim(n - 1 + pad, -pad)
        ax.tick_params(axis="y", length=0, pad=2.5)


def cp(k, n):
    from scipy import stats
    if not n:
        return (np.nan, np.nan)
    return (stats.beta.ppf(.025, k, n - k + 1) if k else 0.0, stats.beta.ppf(.975, k + 1, n - k) if k < n else 1.0)


# ---------------------------------------------------------------------------------------------------- v6 pass (ED)
# Plain terms of the main figures, applied to every text of an Extended Data figure whose string equals a key.
ED_VOCAB = {
    "Claims validated": "Claims supported", "Claims validated (p < 0.10)": "Claims supported (P < 0.10)",
    "False claims validated": "False claims supported", "False validations, by primary mechanism": "False supports, by primary mechanism",
    "False claims (Type-I)": "False claims", "PET spike-in": "Planted signals",
    "Permutation null": "Shuffled data", "Permutation nulls": "Shuffled data",
    "Structured null": "Realistic false claims", "Structured nulls": "Realistic false claims",
    "Structured null, pooled": "Realistic false claims, pooled", "Structured-null Type-I": "Realistic false claims",
    "Structured-null Type-I, pooled": "Realistic false claims, pooled", "Permutation-null Type-I": "Shuffled data",
    "Type-I": "False claims", "Type-I, conditional independence": "False claims, conditional independence",
    "Type-I, effect modification": "False claims, effect modification", "Type-I, regional specificity": "False claims, regional specificity",
    "Type-I, reversed specificity": "False claims, reversed specificity", "Type-I, explicit wording": "False claims, explicit wording",
    "Type-I, implicit wording": "False claims, implicit wording",
}


def zebra(ax, rows=None, alternate=True):
    """Alternate-row bands behind a horizontal dot plot. rows: row centres (default: integer rows that hold a point
    estimate, i.e. a marker). alternate=False bands every row that is passed."""
    if getattr(ax, "_v6_zebra", False):
        return
    y0, y1 = ax.get_ylim()
    lo, hi = min(y0, y1), max(y0, y1)
    if rows is None:
        rows = set()
        for ln in ax.lines:
            if ln.get_transform() != ax.transData or ln.get_marker() in (None, "None", "", " "):
                continue                                # reference lines, intervals and separators are not rows
            for v in np.atleast_1d(np.asarray(ln.get_ydata(), float)):
                if np.isfinite(v) and lo <= v <= hi:
                    rows.add(int(np.floor(v + 0.5)))
    rows = sorted(rows)
    if alternate and len(rows) < 3:
        return
    for i, r in enumerate(rows):
        if i % 2 == 0 or not alternate:
            ax.axhspan(max(r - 0.5, lo), min(r + 0.5, hi), fc=ZEBRA, ec="none", zorder=-5)
    ax._v6_zebra = True


def stems(F, ink_stems=False):
    """v8: colour mass; v9: tonal depth. On every axes marked by zero()/unit(), each point estimate (a marker) gets a filled
    bar from zero to its value in the BODY tone of its hue, and the interval and marker drawn on it move to the DEEP tone,
    so that the bar carries the colour and the estimate stays readable on top of it. Open markers (the reference condition)
    get a pale bar with a thin outline. Greys keep a mid-grey bar. The bar width follows the spacing of the rows. Line
    charts (markers joined by a line of more than two points) are left alone."""
    import matplotlib.colors as mc
    from matplotlib.patches import Rectangle
    fig = F.fig
    fig.canvas.draw()
    for ax in fig.axes:
        axis = getattr(ax, "_v8_zero", None)
        if axis not in ("x", "y") or getattr(ax, "_v8_done", False) or not ax.axison:
            continue
        pts, linechart, marks, segs = [], False, [], []
        for ln in ax.lines:
            if ln.get_transform() != ax.transData:
                continue
            x = np.atleast_1d(np.asarray(ln.get_xdata(), float))
            y = np.atleast_1d(np.asarray(ln.get_ydata(), float))
            if ln.get_marker() in (None, "None", "", " "):
                linechart = linechart or len(x) > 2
                if len(x) == 2:
                    segs.append(ln)
                continue
            try:
                mfc, mec = mc.to_hex(ln.get_markerfacecolor()), mc.to_hex(ln.get_markeredgecolor())
            except ValueError:
                continue
            hollow = mfc.lower() == "#ffffff"
            marks.append((ln, mec if hollow else mfc, hollow))
            for xv, yv in zip(x, y):
                if np.isfinite(xv) and np.isfinite(yv):
                    pts.append((xv, yv, mec if hollow else mfc, hollow, getattr(ln, "_v12_bar", None)))
        if linechart or not pts:
            continue
        xl, yl = ax.get_xlim(), ax.get_ylim()
        D = ax.transData.transform(np.array([[p[0], p[1]] for p in pts])) * 72.0 / fig.dpi   # noqa: E501
        u = np.unique(np.round(D[:, 1] if axis == "x" else D[:, 0], 1))
        lw = float(np.clip(0.62 * (np.min(np.diff(u)) if len(u) > 1 else 14.0), 1.4, 7.0))
        if lw < 2.3:        # rows too dense for bars (three or more estimates share a row): keep the plain dot plot
            ax._v8_done = True
            continue
        inv = ax.transData.inverted()
        o = ax.transData.transform((0.0, 0.0))
        px = lw * fig.dpi / 72.0
        half = abs((inv.transform((o[0], o[1] + px))[1] - inv.transform((o[0], o[1]))[1]) if axis == "x"
                   else (inv.transform((o[0] + px, o[1]))[0] - inv.transform((o[0], o[1]))[0])) / 2.0
        hues = {p[2].lower() for p in pts if not neutral(p[2])}
        for xv, yv, col, hollow, barc in pts:
            if ink_stems and neutral(col) and col.lower() not in (KIND["shuffled"].lower(), G2.lower(), KIND_SERIES["shuffled"].lower()):
                # v9.1 (2026-12-02, rules R1/R3; Extended Data, Supplementary Figs, Fig 4): the ink (correct test) and dark greys
                # are never filled bars - a thin lollipop stem from zero carries the estimate instead
                c = col if not hollow else tint(col, 0.35)
                xs_, ys_ = ([0.0, xv], [yv, yv]) if axis == "x" else ([xv, xv], [0.0, yv])
                ax.plot(xs_, ys_, color=c, lw=0.55, zorder=1.5, solid_capstyle="butt")
                continue
            t = tones(col)
            kw = (dict(fc=t["pale"], ec=tint(col, 0.45), lw=0.4) if hollow else
                  dict(fc=t["body"], ec=t.get("edge", "none"), lw=0.5 if "edge" in t else 0.0))
            if barc is not None:                            # v12: bar fill = the varying category, outline = the approach
                kw = dict(fc=tint(barc, 0.55) if hollow else barc, ec=col, lw=0.6)
            if axis == "x":
                ax.add_patch(Rectangle((0, yv - half), xv, 2 * half, zorder=1.5, **kw))
            else:
                ax.add_patch(Rectangle((xv - half, 0), 2 * half, yv, zorder=1.5, **kw))
        for ln, col, hollow in marks:                       # the estimate on top of its bar: deep tone
            if col.lower() in hues:
                d = tones(col)["deep"]
                if hollow:
                    ln.set_markeredgecolor(d)
                else:
                    ln.set_markerfacecolor(d)
        for ln in segs:                                     # intervals of these estimates
            try:
                c = mc.to_hex(ln.get_color()).lower()
            except ValueError:
                continue
            if c in hues:
                ln.set_color(tones(c)["deep"])
        ax.set_xlim(xl)
        ax.set_ylim(yl)
        ax._v8_done = True


def v6_ed(F):
    """Figure system v6 for Extended Data figures: the vocabulary of the main figures and alternate-row bands in every
    horizontal dot plot (axes with rows drawn top-down and no bars or heat-map cells)."""
    import matplotlib.text as mtext
    from matplotlib.patches import Rectangle
    for t in F.fig.findobj(mtext.Text):
        s = t.get_text()
        if s.strip() in ED_VOCAB:
            t.set_text(s.replace(s.strip(), ED_VOCAB[s.strip()]))
    for ax in F.fig.axes:
        if not ax.axison:                                               # drawing canvases (keys, schematics, header chips)
            continue
        for get, put in ((ax.get_yticklabels, ax.set_yticklabels), (ax.get_xticklabels, ax.set_xticklabels)):   # tick labels are
            labs = [l.get_text() for l in get()]                                                                 # rebuilt at draw
            if any(s.strip() in ED_VOCAB for s in labs):
                put([ED_VOCAB.get(s.strip(), s) for s in labs])
        y0, y1 = ax.get_ylim()
        if y0 <= y1 or not ax.lines:
            continue
        if ax.containers or any(isinstance(p, Rectangle) and p.get_width() and p.get_height() and p.get_data_transform() == ax.transData
                                for p in ax.patches):
            continue                                                    # bar charts and heat maps keep a plain background
        zebra(ax)


# ---------------------------------------------------------------------------------------------------- QA + export
def qa(F, stem, max_h=225.0):
    """Checks at final size: no glyph < 5 pt, no text outside the page, no overlapping text boxes. Returns issue list."""
    import matplotlib.text as mtext
    fig = F.fig
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    issues = []
    if abs(F.w - 180) > 0.5 or F.h > max_h:
        issues.append(f"size {F.w:.0f} x {F.h:.0f} mm (need 180 wide, <= {max_h:.0f} high)")
    T = []
    for t in fig.findobj(mtext.Text):
        s = t.get_text().strip()
        if not s or not t.get_visible():
            continue
        if t.get_fontsize() < 5.0:
            issues.append(f"font {t.get_fontsize():.1f} pt < 5: {s[:30]!r}")
        if "$" in s and ("_" in s or "^" in s):
            issues.append(f"mathtext sub/superscript (< 5 pt glyphs): {s[:30]!r}")
        try:
            bb = t.get_window_extent(r)
        except Exception:  # noqa: BLE001
            continue
        if bb.width < 1 or bb.height < 1:
            continue
        T.append((s, bb))
    W, H = fig.bbox.width, fig.bbox.height
    for s, bb in T:
        if bb.x0 < -1 or bb.y0 < -1 or bb.x1 > W + 1 or bb.y1 > H + 1:
            issues.append(f"text outside page: {s[:40]!r}")
    pad = 0.6 * fig.dpi / 72
    for i in range(len(T)):
        a = T[i][1]
        for j in range(i + 1, len(T)):
            b = T[j][1]
            if a.x0 + pad < b.x1 and b.x0 + pad < a.x1 and a.y0 + pad < b.y1 and b.y0 + pad < a.y1:
                issues.append(f"text overlap: {T[i][0][:28]!r} x {T[j][0][:28]!r}")
    print(f"[QA {stem}] {F.w:.0f} x {F.h:.0f} mm, {len(T)} text items: " + ("OK" if not issues else f"{len(issues)} issue(s)"))
    for x in issues[:25]:
        print("   -", x)
    return issues


# 2026-12-08 (author): American spelling everywhere except proper nouns. Applied to the displayed text at save time and to the
# published Source Data, so internal keys (endpoint names, kind keys, result-file columns) stay unchanged.
US_MAP = {"localisation": "localization", "localisations": "localizations", "neighbour": "neighbor", "neighbours": "neighbors",
          "neighbouring": "neighboring", "realised": "realized", "standardised": "standardized", "colour": "color",
          "colours": "colors", "coloured": "colored", "towards": "toward", "judgement": "judgment", "grey": "gray",
          "harmonisation": "harmonization", "harmonised": "harmonized", "labelled": "labeled", "equalled": "equaled",
          "normalised": "normalized", "normalisation": "normalization", "modelling": "modeling", "centre": "center",
          "analysed": "analyzed", "generalised": "generalized", "dichotomised": "dichotomized", "behaviour": "behavior"}
_US_RE = __import__("re").compile(r"(?<![A-Za-z])(" + "|".join(sorted(US_MAP, key=len, reverse=True)) + r")(?![A-Za-z])",
                                  __import__("re").I)


def us(s):
    """American spelling of a display string (case kept)."""
    if not isinstance(s, str):
        return s
    def rep(m):
        w = m.group(0); d = US_MAP[w.lower()]
        return d.upper() if w.isupper() else d[0].upper() + d[1:] if w[0].isupper() else d
    return _US_RE.sub(rep, s)


def us_spelling(F):
    import matplotlib.text as mtext
    import matplotlib.ticker as mtick
    for ax in F.fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            fmt = axis.get_major_formatter()
            if isinstance(fmt, mtick.FixedFormatter):
                fmt.seq = [us(x) for x in fmt.seq]
            elif type(fmt).__name__ in ("StrCategoryFormatter", "FuncFormatter") and not getattr(fmt, "_us_wrapped", False):
                w = mtick.FuncFormatter(lambda x, pos=None, f=fmt: us(f(x, pos)))
                w._us_wrapped = True
                axis.set_major_formatter(w)
    for t in F.fig.findobj(mtext.Text):
        s = t.get_text()
        if us(s) != s:
            t.set_text(us(s))


# 2026-12-13 (storyline pass): one name for the method and one for each thing, in every displayed string of every figure.
PHRASES = [("Typed claims with frontier models match the correct test", "Typed falsification with frontier models matches the correct test"),
           ("Typed claims", "Typed falsification"), ("typed claims", "typed falsification"),
           ("All prespecified endpoints", "All endpoints"), (" (prespecified)", ""), ("(prespecified rule)", "(transfer rule)"),
           ("against the gold record", "against the correct record"),
           ("Field ablation: each field of the record protects one family of claims", "Element ablation: each element protects one family of claims"),
           ("Field removed: true claims F1-F3", "Element removed: true claims"), ("Any field removed", "Any element removed"),
           ("Permutation null: outcomes shuffled within block", "Null audit: outcomes shuffled within block"),
           ("synthetic replicas of the benchmark runs", "synthetic replicas of the test-bed runs"),
           ("Units with a field typed wrongly", "Units with an element typed wrongly"),
           ("one typed test per block", "one compiled test per block"),
           # 2026-12-16 (author: figures and text use one set of terms): the text says reference test / reference record for
           # the test beds and the literature alike, and 'intended analysis' for the specification handed to the agents.
           ("the record of the correct test", "the reference record"),
           ("given the correct specification", "given the intended analysis"),
           ("Given the correct specification", "Given the intended analysis"),
           ("+ correct specification", "+ intended analysis"),
           ("Correct tests", "Reference tests"), ("correct tests", "reference tests"),
           ("Correct test", "Reference test"), ("correct test", "reference test"),
           ("Correct record", "Reference record"), ("correct record", "reference record"),
           ("Testable claims typed as the gold standard", "Testable claims matching the reference record"),
           ("Typed as the gold standard", "Matches the reference record"),
           ("Agreement on the gold standards", "Agreement with the reference records"),
           ("checked against the gold standard", "checked against the reference records"),
           ("matches; gold has more", "matches; reference has more"), ("matches the gold", "matches the reference"),
           ("vs gold", "vs reference"), ("Gold standard", "Reference record"), ("gold-standard record", "reference record"),
           ("gold standard", "reference record")]


EXACT_PHRASES = {"other field": "other element"}   # 12-16: whole labels only ('three other fields' in ED5b stays fields)


def phrases(s):
    if isinstance(s, str) and s in EXACT_PHRASES:
        return EXACT_PHRASES[s]
    if isinstance(s, str):
        for a_, b_ in PHRASES:
            s = s.replace(a_, b_)
    return s


def vocab_phrases(F):
    import matplotlib.text as mtext
    import matplotlib.ticker as mtick
    for ax in F.fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            fmt = axis.get_major_formatter()
            if isinstance(fmt, mtick.FixedFormatter):
                fmt.seq = [phrases(x) for x in fmt.seq]
        if ax.axison:                                                   # tick labels are rebuilt at draw (as in v6_ed)
            for get, put in ((ax.get_yticklabels, ax.set_yticklabels), (ax.get_xticklabels, ax.set_xticklabels)):
                labs = [l.get_text() for l in get()]
                if any(phrases(x) != x for x in labs):
                    put([phrases(x) for x in labs])
    for t in F.fig.findobj(mtext.Text):
        s_ = t.get_text()
        if phrases(s_) != s_:
            t.set_text(phrases(s_))


def save(F, stem, out=None, final=True):
    out = Path(out or OUT)
    if stem.startswith(("ED", "SuppFig")):      # 2026-12-02: Supplementary Figs use the ED vocabulary
        v6_ed(F)
    vocab_phrases(F)
    us_spelling(F)
    stems(F, ink_stems=stem.startswith(("ED", "SuppFig", "Fig4")))
    issues = qa(F, stem)
    F.fig.savefig(out / f"{stem}.pdf")
    F.fig.savefig(out / f"{stem}.png", dpi=300)
    if final:
        F.fig.savefig(out / f"{stem}.svg")
        F.fig.savefig(out / f"{stem}.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    return issues


# 2026-12-07 (number audit; author: clean the Source Data): the published Source Data carry no internal run keys, file paths
# or experiment codes, and use the terms of the manuscript (correct test, prespecified). Applied at save time only, after
# plotting, so no figure depends on it. Value maps are exact matches, keyed by (figure stem, column).
PUBLIC_DROP = ("run_key", "file")
PUBLIC_DROP_SHEET = {("SuppFig4", "b"): ("set", "op")}          # constants of the example sheet (one claim set, one operator)
PUBLIC_COLS = {"oracle": "correct_test", "prespecified_reading": "threshold", "cid": "claim_id"}
PUBLIC_VALUES = {
    ("ED1", "tracer"): {"AV45": "Florbetapir", "AV1451": "Flortaucipir"},
    ("SuppFig8", "tracer"): {"AV45": "Florbetapir", "AV1451": "Flortaucipir"},   # 12-17: old ED1f
    ("ED1", "claim"): {"Tf": "Neighbour stronger (false)", "Tt": "Target stronger (true)", "R": "Remote variable (false)"},
    ("SuppFig1", "endpoint"): {"perm": "Shuffled data", "F1": "Conditional independence (F1)", "F2": "Regional specificity (F2)",
                          "F3": "Effect modification (F3)", "pooled": "Realistic false claims, pooled",
                          "struct_power": "True structured claims", "S50": "Planted signals, f ≥ 0.50",
                          "true_loc": "True localisation", "false_loc": "False localisation", "remote": "Remote variable (false)"},
    ("SuppFig3", "setting"): {"AD q38": "Alzheimer's imaging, Qwen3.8-27B", "AD w30": "Alzheimer's imaging, Qwen3-30B",
                         "soc q38": "Social science, Qwen3.8-27B", "gen q38": "Genetics, Qwen3.8-27B",
                         "nh q38": "Health survey, Qwen3.8-27B"},
    ("Fig3", "field"): {"ad": "Alzheimer's imaging", "soc": "Social science", "gen": "Genetics", "nh": "Health survey"},
    ("Fig4", "cls"): {"U-dict": "variable or population absent", "U-form": "logical form outside the grammar"},
    ("Fig4", "measure"): {"acc": "accuracy on testable claims", "unsafe": "untestable claims given a test",
                          "refusal": "testable claims declined"},
    ("SuppFig4", "op"): {"DIR-flip": "Direction word flipped", "EXP": "Exposure removed", "OUT-ALL": "Outcome removed",
                         "ADJ": "Adjustment phrase deleted", "CMP": "Comparator deleted", "MOD": "Modifier deleted",
                         "DIR-del": "Direction word deleted", "OUT-HEAD": "Outcome concept removed",
                         "OUT-OP": "Outcome definition deleted"},
    ("SuppFig4", "set"): {"test-bed claims, free wording (E1)": "test-bed claims, free wording"},
}


def public_sheet(stem, sheet, df):
    """Source Data as published: drop internal columns, rename internal column names and map internal values."""
    df = df.drop(columns=[c for c in df.columns if c in PUBLIC_DROP or c in PUBLIC_DROP_SHEET.get((stem, str(sheet)), ())])
    df = df.rename(columns={c: PUBLIC_COLS[c] for c in df.columns if c in PUBLIC_COLS})
    assert df.columns.is_unique, (stem, sheet, list(df.columns))
    for c in df.columns:
        m = PUBLIC_VALUES.get((stem, c))
        if m:                                   # pandas 3: string columns have dtype 'str', not object
            df[c] = df[c].map(lambda v: m.get(v, v) if isinstance(v, str) else v)
    df = df.rename(columns={c: us(c) for c in df.columns if isinstance(c, str)})
    df = df.rename(columns={c: public_term(c) for c in df.columns if isinstance(c, str)})   # 2026-12-16: reference test
    for c in df.columns:
        if df[c].map(lambda v: isinstance(v, str)).any():
            df[c] = df[c].map(lambda v: phrases(us(v)) if isinstance(v, str) else v)
    return df


def public_term(c):
    """Column names in the terms of the manuscript: correct_test -> reference_test, power_correct -> power_reference."""
    c = c.replace("correct_test", "reference_test")
    return c[: -len("_correct")] + "_reference" if c.endswith("_correct") else c


class Source:
    """Source data: one sheet per panel -> source_data/<stem>.xlsx (csv per panel if openpyxl is unavailable)."""

    def __init__(self, stem):
        self.stem, self.sheets = stem, {}

    def add(self, panel, df):
        self.sheets[panel] = df.copy() if panel not in self.sheets else __import__("pandas").concat([self.sheets[panel], df])

    def save(self):
        import pandas as pd
        d = OUT / "source_data"
        d.mkdir(exist_ok=True)
        sys.path.insert(0, str(P3 / "paper/_pylib"))
        self.sheets = {k: public_sheet(self.stem, k, v) for k, v in self.sheets.items()}
        try:
            with pd.ExcelWriter(d / f"{self.stem}.xlsx") as xw:
                for k, v in self.sheets.items():
                    v.to_excel(xw, sheet_name=str(k)[:31], index=False)
        except Exception as e:  # noqa: BLE001
            for k, v in self.sheets.items():
                v.to_csv(d / f"{self.stem}_{k}.csv", index=False)
            print("source data as csv:", type(e).__name__)
