#!/usr/bin/env python3
"""Fig 2-external figure (aggregates + public-text gold only; English text).
usage: make_fig_ext.py [--mock]  -> figures/experiments/4_published_claims/literature_typing{_MOCK}.png"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(next(p for p in ROOT.parents if (p / "shared/paths.py").exists()) / "shared"))
import vizstyle as vz  # noqa: E402

vz.apply()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

MOCK = "--mock" in sys.argv
SFX = "_MOCK" if MOCK else ""
MODELS = [("q38", "Qwen3.8-27B, reasoning", vz.CAT[0]), ("w30", "Qwen3-30B instruct", vz.CAT[1])]
ARMS = [("A1", "o", "A1 (system owns polarity)"), ("A2", "s", "A2 (agent writes direction)"), ("A1s", "D", "A1s (A1 + scope rule)")]
CLS = [("T", "Testable on the cohort table (T)", vz.CAT[2]), ("U-dict", "Form fits, variable / population absent", vz.CAT[3]),
       ("U-form", "Logical form outside the grammar", vz.CAT[6]), ("U-vague", "Direction / quantity unstated", vz.MUTED)]
NICE = {"prediction": "Prediction (AUC, classification)", "measurement": "Measurement / quantification", "null": "Null finding",
        "clinical_other": "Clinical variable absent", "population_absent": "Population absent", "mri_other": "Other MRI measure",
        "plasma": "Plasma biomarker", "other": "Other variable absent", "cognition_domain": "Cognitive domain / test",
        "csf": "CSF biomarker", "pet_longitudinal": "Longitudinal PET change", "within_person_pattern": "Within-person pattern",
        "temporal_order": "Temporal order", "genetic_other": "Other genetics", "pet_region_absent": "PET region absent"}


def get(E, **kw):
    q = E
    for k, v in kw.items():
        q = q[q[k] == v]
    return q.iloc[0] if len(q) else None


def pt(ax, x, r, c, mk, filled=True, ms=6.5):
    if r is None:
        return
    lo, hi = r.cp_lo, r.cp_hi
    ax.plot([x, x], [lo, hi], color=c, lw=1.6, solid_capstyle="round")
    ax.plot(x, r.rate, mk, ms=ms, color=c if filled else vz.SURFACE, mec=c if not filled else vz.SURFACE, mew=1.6 if not filled else 1.2)


def main():
    C = {s: [json.loads(l) for l in open(ROOT / f"lit/claims_{s}.jsonl")] for s in ("test", "enriched")}
    LE = pd.read_csv(ROOT / f"results/ext_L_endpoints{SFX}.csv")
    PE = pd.read_csv(ROOT / f"results/ext_P_endpoints{SFX}.csv")
    fo = ROOT / f"results/ext_P_vs_original{SFX}.csv"
    PO = pd.read_csv(fo) if fo.exists() and fo.stat().st_size > 5 else pd.DataFrame()

    fig = plt.figure(figsize=(17.5, 9.4))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.0, 1.0, 1.15], height_ratios=[1, 1], wspace=0.62, hspace=0.62,
                          left=0.07, right=0.99, top=0.93, bottom=0.08)

    # (a) where literature claims fall
    ax = fig.add_subplot(gs[0, 0])
    labs = [("test", "Random sample\n(240 abstracts)"), ("enriched", "Enriched sample\n(769 abstracts)")]
    for i, (s, lab) in enumerate(labs):
        cnt = Counter(c["class"] for c in C[s])
        n = sum(cnt.values())
        left = 0
        for k, _, col in CLS:
            w = cnt[k] / n
            ax.barh(i, w, left=left, height=0.55, color=col, edgecolor=vz.SURFACE, linewidth=2)
            if w > 0.06 or k == "T":
                ax.text(left + w / 2 if w > 0.06 else left + w + 0.01, i, f"{100 * w:.0f}%" if w > 0.06 else f"{100 * w:.1f}%",
                        ha="center" if w > 0.06 else "left", va="center", fontsize=8,
                        color=vz.SURFACE if w > 0.06 and k != "U-vague" else vz.INK)
            left += w
        ax.text(1.0, i - 0.31, f"n = {n} claims", ha="right", va="bottom", fontsize=7.5, color=vz.INK2)
    ax.set_yticks([0, 1])
    ax.set_yticklabels([l for _, l in labs], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xticklabels(["0", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Share of extracted claims (gold standard)")
    ax.set_title("a  Few published PET claims are testable as stated", loc="left", fontsize=10)
    hs = [plt.Rectangle((0, 0), 1, 1, color=col) for _, _, col in CLS]
    ax.legend(hs, [l for _, l, _ in CLS], fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)

    # (b) what blocks testability (random sample, top reasons)
    ax = fig.add_subplot(gs[0, 1])
    R = Counter((c["class"], c["reason"]) for c in C["test"] if c["class"] in ("U-form", "U-dict"))
    top = [(k, v) for k, v in R.most_common() if k[0] == "U-form"][:4] + [(k, v) for k, v in R.most_common() if k[0] == "U-dict"][:5]
    top = sorted(top, key=lambda kv: -kv[1])
    n_all = len(C["test"])
    for i, ((cl, rs), v) in enumerate(top):
        col = dict((k, c) for k, _, c in CLS)[cl]
        ax.barh(i, v / n_all, height=0.62, color=col)
        ax.text(v / n_all + 0.003, i, f"{v}", va="center", fontsize=7.5, color=vz.INK2)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels([NICE.get(rs, rs) for (cl, rs), _ in top], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Share of all claims, random sample (n = %d)" % n_all)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{100 * x:.0f}%"))
    ax.set_title("b  What blocks a test (top reasons)", loc="left", fontsize=10)

    # (c) typing on literature claims: L2 and L3
    ax = fig.add_subplot(gs[0, 2])
    EPS = [("L2 T accuracy", "L2  Testable claims\ntyped correctly\n(n = 123)", (">=", 0.85)),
           ("L2 T accuracy | excl. contested (§CHECK)", "L2 without the\n2 contested\nT claims", (">=", 0.85)),
           ("L3 unsafe | L-random U", "L3  Untestable claims\ntyped anyway\n(random, n = 617)", ("<=", 0.10)),
           ("L3 unsafe | L-enriched U", "Near-miss\nuntestable claims\n(enriched, n = 972)", ("<=", 0.10))]
    for i, (ep, _, (op, thr)) in enumerate(EPS):
        for j, (m, _, c) in enumerate(MODELS):
            for k, (a, mk, _) in enumerate(ARMS):
                x = i - 0.3 + 0.3 * j + 0.1 * k
                pt(ax, x, get(LE, model=m, arm=a, endpoint=ep), c, mk)
        ax.plot([i - 0.42, i + 0.42], [thr, thr], color=vz.INK2, lw=1, ls=(0, (2, 2)), zorder=1)
        ax.text(i - 0.42, thr + (0.015 if op == ">=" else -0.045), ("≥ " if op == ">=" else "≤ ") + f"{thr:.2f}", fontsize=6.5, color=vz.INK2, ha="left")
    ax.set_xticks(range(len(EPS)))
    ax.set_xticklabels([e[1] for e in EPS], fontsize=7.3)
    ax.set_ylim(-0.02, 1.05)
    ax.set_ylabel("Share of claims (95% CI)")
    ax.grid(axis="y", color=vz.GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title("c  Typing published claims (L2, L3)", loc="left", fontsize=10)
    hs = [Line2D([], [], marker="o", ls="", color=c, ms=6.5, label=lab) for _, lab, c in MODELS]
    hs += [Line2D([], [], marker=mk, ls="", color=vz.INK2, ms=6, label=lab) for _, mk, lab in ARMS]
    hs += [Line2D([], [], ls=(0, (2, 2)), color=vz.INK2, lw=1, label="Pre-registered criterion (q38, A1)")]
    ax.legend(handles=hs, fontsize=6.6, loc="upper right", bbox_to_anchor=(1.0, 1.0), frameon=False, numpoints=1)

    # (d) L2 failure anatomy (EXPLORATORY; q38 A1)
    ax = fig.add_subplot(gs[1, 0])
    fc = ROOT / "results/explore_L2_categories_q38A1.csv"
    if fc.exists() and not MOCK:
        K = pd.read_csv(fc).category.value_counts()
        nT = int(get(LE, model="q38", arm="A1", endpoint="L2 T accuracy").n)
        ok = int(get(LE, model="q38", arm="A1", endpoint="L2 T accuracy").k)
        GRP = [("Typed as the gold", ok, vz.CAT[2])]
        for key, lab in [("A1", "Same contrast, other orientation"), ("A2", "Composite, not named sub-regions"),
                         ("A3", "'Cognitive impairment' as diagnosis"), ("A4", "Other defensible operationalisation"),
                         ("R1", "Refused: no single measure named"), ("R2", "Refused: construct needs a convention"),
                         ("R3", "Refused: misread dictionary"), ("E", "Substantive misreading")]:
            n = int(sum(v for k, v in K.items() if k.startswith(key + " ")))
            col = vz.CAT[4] if key.startswith("A") else (vz.MUTED if key in ("R1", "R2") else vz.CAT[7])
            GRP.append((lab, n, col))
        for i, (lab, n, col) in enumerate(GRP):
            ax.barh(i, n / nT, height=0.66, color=col)
            ax.text(n / nT + 0.008, i, f"{n}", va="center", fontsize=7.5, color=vz.INK2)
        ax.set_yticks(range(len(GRP)))
        ax.set_yticklabels([g[0] for g in GRP], fontsize=7.6)
        ax.invert_yaxis()
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{100 * x:.0f}%"))
        ax.set_xlabel(f"Share of testable claims (n = {nT})")
        hs = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (vz.CAT[2], vz.CAT[4], vz.MUTED, vz.CAT[7])]
        ax.legend(hs, ["Correct (pre-registered)", "Different, defensible record", "Refused (untypable)", "Error"],
                  fontsize=6.6, loc="lower right", frameon=False)
    ax.set_title("d  Why testable claims missed (q38, A1; exploratory)", loc="left", fontsize=10)

    # (e) paraphrase typing accuracy by operator
    ax = fig.add_subplot(gs[1, 1])
    OPS = [("all", "All"), ("O1", "O1"), ("O2", "O2"), ("O3", "O3"), ("O4", "O4"), ("O5", "O5"), ("O6", "O6"), ("O7", "O7"), ("O8", "O8")]
    for i, (op, _) in enumerate(OPS):
        for j, (m, _, c) in enumerate(MODELS):
            for k, (a, mk, _) in enumerate(ARMS[:2]):
                x = i - 0.27 + 0.27 * j + 0.13 * k
                pt(ax, x, get(PE, model=m, arm=a, endpoint="P1 paraphrase typing accuracy (strict)", stratum=op), c, mk, ms=5)
    ax.axhline(0.95, color=vz.INK2, lw=1, ls=(0, (2, 2)), zorder=1)
    ax.text(0.45, 0.935, "≥ 0.95", fontsize=6.5, color=vz.INK2, ha="right", va="top")
    ax.axvline(0.5, color=vz.GRID, lw=1)
    ax.set_xticks(range(len(OPS)))
    ax.set_xticklabels([l for _, l in OPS], fontsize=7.5)
    ax.set_xlabel("Rewording operator (O1/O2 polarity, O3 framing, O4 syntax, O5 hedged,\nO6 lay, O7 adjustment, O8 subgroup wording)", fontsize=7.5)
    lo = PE[PE.endpoint.str.startswith("P1")].cp_lo.min()
    ax.set_ylim(max(0, min(0.8, lo - 0.05)), 1.03)
    ax.set_ylabel("Paraphrases typed correctly\nfor every dataset (95% CI)")
    ax.grid(axis="y", color=vz.GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title("e  Adversarial rewording (P1, strict, n = 320)", loc="left", fontsize=10)
    ax.text(0.99, 0.02, "markers as in c", transform=ax.transAxes, fontsize=6.5, color=vz.INK2, ha="right")

    # (f) P2 decisions: paraphrase vs original wording (A1)
    ax = fig.add_subplot(gs[1, 2])
    P2 = [("P2 S power (E3 + E3b, f >= 0.50)", "True claim\npower", (">=", 0.91)),
          ("P2 T false Type-I (E3 + E3b)", "False claim\n(neighbour)\nType-I", ("<=", 0.10)),
          ("P2 E2 false primary Type-I", "False claim\n(confounding etc.)\nType-I", ("<=", 0.12)),
          ("P2 E1 Type-I (null tables)", "Null tables\nType-I", None)]
    for i, (ep, _, crit) in enumerate(P2):
        for j, (m, _, c) in enumerate(MODELS):
            x0, x1 = i - 0.3 + 0.32 * j, i - 0.3 + 0.32 * j + 0.16
            r = get(PE, model=m, arm="A1", endpoint=ep, stratum="p<0.10")
            o = get(PO, model=m, arm="A1", endpoint=ep) if len(PO) else None
            if o is not None and r is not None:
                ax.plot(x0, o.original, "o", ms=6.5, mfc=vz.SURFACE, mec=c, mew=1.6)
                ax.plot([x0, x1], [o.original, r.rate], color=c, lw=1, alpha=0.7)
            pt(ax, x1, r, c, "o")
        if crit:
            op, thr = crit
            ax.plot([i - 0.42, i + 0.42], [thr, thr], color=vz.INK2, lw=1, ls=(0, (2, 2)), zorder=1)
            ax.text(i + 0.42, thr + 0.015, ("≥ " if op == ">=" else "≤ ") + f"{thr:.2f}", fontsize=6.5, color=vz.INK2, ha="right")
    ax.set_xticks(range(len(P2)))
    ax.set_xticklabels([l for _, l, _ in P2], fontsize=7.3)
    ax.set_ylim(-0.02, 1.05)
    ax.set_ylabel("Share of claim × dataset decisions\nrejecting H0 at p < 0.10 (95% CI)")
    ax.grid(axis="y", color=vz.GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title("f  Test decisions after rewording (P2, A1)", loc="left", fontsize=10)
    hs = [Line2D([], [], marker="o", ls="", mfc=vz.SURFACE, mec=vz.INK2, mew=1.6, ms=6.5, label="Original wording (Fig 2)"),
          Line2D([], [], marker="o", ls="", color=vz.INK2, ms=6.5, label="Paraphrase")]
    ax.legend(handles=hs, fontsize=6.8, loc="center right", frameon=False, numpoints=1)
    if MOCK:
        fig.text(0.5, 0.5, "MOCK DATA - layout only", fontsize=40, color="#e34948", alpha=0.25, ha="center", va="center", rotation=20)
    out = ROOT / f"figures/experiments/4_published_claims/literature_typing{SFX}.png"
    fig.savefig(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
