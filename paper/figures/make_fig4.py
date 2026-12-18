#!/usr/bin/env python3
"""Fig 3 | On published claims the bottleneck is how claims are written.  Aggregates + public-text gold only:
  experiments/4_published_claims/literature_typing/lit/claims_{test,enriched}.jsonl (public PubMed claims: class / reason counts only)
  experiments/4_published_claims/literature_typing/results: ext_L_endpoints.csv, explore_L2_categories_q38A1.csv, a1c_F_endpoints.csv
  experiments/4_published_claims/literature_typing/scripts/analyze_a1c.py (frozen load / score) for the convention-needed split
  experiments/1_sequential_agent/frontier_models/results/FX_T_ext_F_endpoints.csv (frontier models, fresh set F)
  experiments/4_published_claims/literature_typing/human_round2/results/H2_endpoints.csv (human round 2, P1: three annotators and their mean; panel d band)
  paper/supplementary/ST5_claims.csv (Supplementary Table 5, column reading_fidelity: the 20 testable claims of the random
      sample whose readings all keep the meaning; panel a annotation, 2026-12-17)
-> Fig4.pdf / .svg / .tiff / .png and source_data/Fig4.xlsx"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import paperstyle as ps  # noqa: E402

FE = ps.P3 / "experiments/4_published_claims/literature_typing"
sys.path.insert(0, str(FE / "scripts"))
ps.apply()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

import analyze_a1c as an  # noqa: E402

FX = ps.P3 / "experiments/1_sequential_agent/frontier_models/results"
H2R = FE / "human_round2/results"
SD = ps.Source("Fig4")
HUMAN = (137, 144)   # blind re-annotation by independent MODEL instances (not humans): records identical to the gold standard
                     # (experiments/4_published_claims/literature_typing/results/blindF_agreement.txt; provenance/sec_CHECK_F.txt)
# 2026-12-02 (author): no red/pink with green -> "variable absent" sky blue (as in the reference style palette), not mint;
# panel c "defensible" becomes a light tint of the correct-colour cobalt so that sky blue keeps one meaning in this figure.
SKY = "#00A087"            # 12-02 (author): reference the reference style palette, teal (name kept)
NAVY_U = "#3C5488"         # reference navy: logical form outside the grammar
DEFENS = ps.tint(ps.OK_C, 0.55)
# 12-03 (author): colours as in the reference style; in d-f the varying variable is the model, so each model has a hue.
MC = {"q38": "#3C5488", "w30": "#4DBBD5", ps.RK["gemini"]: "#00A087", "claude": "#E64B35", "gpt": "#7B55B0"}
CLS = [("T", "testable once mapped", ps.OK_C), ("U-dict", "variable or population absent", SKY),   # v12: distinct
       ("U-form", "logical form outside the grammar", NAVY_U), ("U-vague", "direction or quantity unstated", ps.UNTEST["vague"])]
# one illustrative claim per class (written for the figure; not quoted from any abstract)
EXAMPLE = {"T": "“Higher entorhinal tau is associated\nwith faster decline in MMSE.”",
           "U-dict": "“Plasma p-tau217 is associated\nwith amyloid PET burden.”",
           "U-form": "“Tau PET predicted conversion\nto dementia (AUC 0.85).”",
           "U-vague": "“Tau PET was related\nto cognition.”"}


def key_with_examples(F, x, y, w, h=10.0):
    """Class key of panel a: colour, class name and one example claim per class."""
    from matplotlib.patches import Rectangle
    a = F.canvas(x, y, w, h)
    cw = w / len(CLS)
    for j, (k, name, col) in enumerate(CLS):
        x0 = j * cw
        a.add_patch(Rectangle((x0, h - 2.5), 2.2, 1.9, fc=col, ec="none"))
        a.text(x0 + 3.1, h - 1.6, name, fontsize=6.0, va="center", ha="left")
        a.text(x0 + 3.1, h - 3.6, EXAMPLE[k], fontsize=5.4, va="top", ha="left", style="italic", color=ps.G1, linespacing=1.15)
NICE = {"prediction": "Prediction (AUC, classification)", "measurement": "Measurement, quantification", "null": "Null finding",
        "clinical_other": "Clinical variable absent", "population_absent": "Population absent", "mri_other": "Other MRI measure",
        "plasma": "Plasma biomarker", "other": "Other variable absent", "within_person_pattern": "Within-person pattern",
        "cognition_domain": "Cognitive domain or test", "csf": "CSF biomarker"}
ACC, UNS, REF = "L2 T accuracy (strict, all alternatives)", "unsafe | all U", "L2 T over-refusal (untypable)"


def get(E, **kw):
    q = E
    for k, v in kw.items():
        q = q[q[k] == v]
    return q.iloc[0] if len(q) else None


def meaning_kept(C):
    """2026-12-17 (NMI round): of the random-sample claims testable once mapped, those whose readings all keep the
    claim's meaning (fidelity judged by two authors with adjudication; Supplementary Table 5, column reading_fidelity)."""
    S = pd.read_csv(ps.P3 / "paper/supplementary/ST5_claims.csv")
    r = S[S["sample"] == "random"]
    assert set(r.claim_id) == {c["claim_id"] for c in C["test"] if c["class"] == "T"}, "ST5 random sample != testable claims of a"
    return int((r.reading_fidelity == "every reading keeps the meaning").sum()), len(r)


def panel_a(ax, C):
    labs = [("test", "Random sample"), ("enriched", "Enriched sample")]
    rows = []
    for i, (s, lab) in enumerate(labs):
        cnt = Counter(c["class"] for c in C[s])
        n = sum(cnt.values())
        left = 0.0
        for k, name, col in CLS:
            w = cnt[k] / n
            ax.barh(i, w, left=left, height=0.62, color=col, edgecolor=ps.WHITE, lw=0.6)
            if k == "T" and w > 0.06:
                # 12-17 (NMI round): the value sits inside its own blue segment (it used to sit at the start of the green one)
                ax.text(left + w / 2, i, f"{100 * w:.1f}%", va="center", ha="center", fontsize=6.0, fontweight="bold", color=ps.WHITE)
            elif w > 0.08:
                ax.text(left + w / 2 + (0.03 if k == "U-dict" else 0), i, f"{100 * w:.0f}%", ha="center", va="center", fontsize=5.8,
                        color=ps.WHITE, fontweight="bold")
            rows.append(dict(sample=lab, n_claims=n, cls=name, count=cnt[k], share=w))
            left += w
        if s == "test":
            # 12-17: the testable claims of the random sample, and those testable without changing their meaning (main text)
            k5, nT = meaning_kept(C)
            assert (nT, n, k5) == (20, 637, 5), (nT, n, k5)
            wT, yb, dc = cnt["T"] / n, i - 0.62, ps.shade(ps.OK_C, 0.25)
            ax.plot([0.003, 0.003, wT - 0.003, wT - 0.003], [i - 0.36, yb, yb, i - 0.36], color=dc, lw=0.6, clip_on=False,
                    solid_joinstyle="miter")
            # 12-17: the segment is too narrow for its value, so the bracket carries it (bracket = leader to the blue segment)
            ax.text(wT + 0.008, yb, f"{100 * wT:.1f}% ({nT} of {n} claims); every reading kept or approximated the meaning for only {k5} ({100 * k5 / n:.1f}%)",
                    ha="left", va="center", fontsize=5.8, color=dc, fontweight="bold")   # 12-17 night: the quantifier
            rows.append(dict(sample=lab, n_claims=n, cls="testable without changing their meaning (subset of testable once mapped)",
                             count=k5, share=k5 / n))
    ax.set_yticks([0, 1])
    ax.set_yticklabels([f"{lab}\n{len(C[s]):,} claims" for s, lab in labs], linespacing=1.1)   # 12-17: 1,075 as in the text
    ax.set_ylim(1.5, -1.0)           # 12-17: room above the random sample for its annotation (axes 2.5 mm taller)
    ax.spines["left"].set_bounds(-0.5, 1.5)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xticklabels(["0", "25", "50", "75", "100"])
    ax.set_xlabel("Extracted claims (%)")
    SD.add("a", pd.DataFrame(rows))


def panel_b(ax, C):
    R = Counter((c["class"], c["reason"]) for c in C["test"] if c["class"] in ("U-form", "U-dict"))
    top = [(k, v) for k, v in R.most_common() if k[0] == "U-form"][:3] + [(k, v) for k, v in R.most_common() if k[0] == "U-dict"][:4]
    top = sorted(top, key=lambda kv: -kv[1])
    n = len(C["test"])
    col = {k: c for k, _, c in CLS}
    for i, ((cl, rs), v) in enumerate(top):
        ax.barh(i, v / n, height=0.62, color=col[cl], lw=0)
        ax.text(v / n + 0.003, i, f"{v}", va="center", fontsize=5.6)
    ps.cats(ax, [NICE.get(rs, rs) for (cl, rs), _ in top], axis="y", pad=0.6)
    ax.set_xlim(0, 0.16)
    ax.set_xticks([0, 0.05, 0.10, 0.15])
    ax.set_xticklabels(["0", "5", "10", "15"])
    ax.set_xlabel(f"Claims in the random sample (%, n = {n})")
    SD.add("b", pd.DataFrame([dict(reason=NICE.get(rs, rs), cls=cl, count=v, share=v / n) for (cl, rs), v in top]))


def panel_c(ax):
    LE = pd.read_csv(FE / "results/ext_L_endpoints.csv")
    K = pd.read_csv(FE / "results/explore_L2_categories_q38A1.csv").category.value_counts()
    r = get(LE, model="q38", arm="A1", endpoint="L2 T accuracy")
    nT, ok = int(r.n), int(r.k)
    grp = [("Typed as the gold standard", ok, ps.TYPED, "correct")]
    for key, lab in [("A1", "Same contrast, group as exposure"), ("A2", "Composite, not named sub-regions"),
                     ("A3", "'Impairment' read as a diagnosis"), ("A4", "Other defensible measure"),
                     ("R1", "Declined: no single measure named"), ("R2", "Declined: needs a convention"),
                     ("R3", "Declined: dictionary misread"), ("E", "Substantive misreading")]:
        n = int(sum(v for k, v in K.items() if k.startswith(key + " ")))
        c, kind = (DEFENS, "defensible alternative") if key.startswith("A") else ((ps.RESID, "declined") if key.startswith("R") else (ps.BAD_C, "error"))
        grp.append((lab, n, c, kind))
    for i, (lab, n, c, kind) in enumerate(grp):
        ax.barh(i, n / nT, height=0.64, color=c, lw=0)
        ax.text(n / nT + 0.01, i, f"{n}", va="center", fontsize=5.6)
    ps.cats(ax, [g[0] for g in grp], axis="y", pad=0.6)
    ax.set_xlim(0, 0.70)
    ax.set_xticks([0, 0.2, 0.4, 0.6])
    ax.set_xticklabels(["0", "20", "40", "60"])
    ax.set_xlabel(f"Testable claims (%, n = {nT})")
    for j, (col, lab) in enumerate(((DEFENS, "different but defensible measure"), (ps.RESID, "declined"), (ps.BAD_C, "error"))):
        yy = 0.50 - j * 0.11
        ax.add_patch(Rectangle((0.42, yy - 0.03), 0.04, 0.06, transform=ax.transAxes, fc=col, ec="none"))
        ax.text(0.48, yy, lab, transform=ax.transAxes, fontsize=5.6, va="center")
    SD.add("c", pd.DataFrame([dict(category=g[0], kind=g[3], count=g[1], share=g[1] / nT) for g in grp]))


def f_table():
    """Accuracy / unsafe / refusal on the fresh set F for five models, without (A1) and with (A1c) conventions."""
    A = pd.read_csv(FE / "results/a1c_F_endpoints.csv")
    X = pd.read_csv(FX / "FX_T_ext_F_endpoints.csv")
    out = []
    for key, src, mk in (("q38", A, "q38"), ("w30", A, "w30"), (ps.RK["gemini"], X, ps.RK["gemini"]), ("claude", X, ps.RK["claude"]), ("gpt", X, ps.RK["gpt"])):
        for arm in ("A1", "A1c"):
            for ep, nm in ((ACC, "acc"), (UNS, "unsafe"), (REF, "refusal")):
                r = get(src, model=mk, arm=arm, endpoint=ep)
                out.append(dict(model=key, arm=arm, measure=nm, k=int(r.k), n=int(r.n), rate=r.rate, lo=r.cp_lo, hi=r.cp_hi))
    return pd.DataFrame(out)


def human_round2():
    """Human round 2 (experiments/4_published_claims/literature_typing/human_round2, prespecified, run once 2026-12-08): P1 strict accuracy of three independent
    annotators on the 143 fresh testable claims and their mean (cluster-bootstrap interval) = the prespecified reference band
    of this panel (reading HR-partial)."""
    E = pd.read_csv(H2R / "H2_endpoints.csv")
    P1 = E[E.endpoint.str.startswith("P1")]
    ind = P1[P1.who.isin(["A", "B", "C"])]
    mean = P1[P1.who == "mean"].iloc[0]
    return mean, ind


def panel_d(ax, T):
    lo, hi = ps.cp(*HUMAN)
    ax.axhspan(lo, hi, color=ps.G5, lw=0, zorder=0)
    ax.axhline(HUMAN[0] / HUMAN[1], color=ps.G2, lw=0.5, zorder=0)
    ax.text(0.415, HUMAN[0] / HUMAN[1] + 0.012, "blind model re-annotation", fontsize=5.6, ha="right", va="bottom")
    # 2026-12-08: human reference (grey = humans): mean of three independent annotators with written conventions
    hm, hind = human_round2()
    ax.axhspan(hm.boot_lo, hm.boot_hi, color=ps.G4, alpha=0.55, lw=0, zorder=0)
    ax.axhline(hm.rate, color=ps.G1, lw=0.6, ls=(0, (3, 1.5)), zorder=0)
    ax.text(0.415, hm.rate - 0.014, "three human annotators with conventions", fontsize=5.6, ha="right", va="top", color=ps.G1)
    off = {"q38": (5, -6, "left"), "w30": (6, 0, "left"), ps.RK["gemini"]: (2, -8.5, "center"), "claude": (6, 1, "left"), "gpt": (6, 0, "left")}
    for m in ("q38", "w30", ps.RK["gemini"], "claude", "gpt"):
        g = T[T.model == m].set_index(["arm", "measure"])
        a, u = g.loc[("A1", "acc")], g.loc[("A1", "unsafe")]
        a2, u2 = g.loc[("A1c", "acc")], g.loc[("A1c", "unsafe")]
        mk = ps.MODEL[m][1]
        ax.annotate("", xy=(u2.rate, a2.rate), xytext=(u.rate, a.rate),
                    arrowprops=dict(arrowstyle="-|>", color=MC[m], lw=0.8, shrinkA=3.5, shrinkB=3.5, mutation_scale=5))
        ax.plot([u2.lo, u2.hi], [a2.rate] * 2, color=MC[m], lw=0.6, zorder=2)
        ax.plot([u2.rate] * 2, [a2.lo, a2.hi], color=MC[m], lw=0.6, zorder=2)
        ax.plot(u.rate, a.rate, mk, ms=4.2, mfc=ps.WHITE, mec=MC[m], mew=0.9, zorder=4)
        ax.plot(u2.rate, a2.rate, mk, ms=4.2, mfc=MC[m], mec=ps.WHITE, mew=0.35, zorder=5)
        dx, dy, ha = off[m]
        lab = ("Qwen3.8-27B" if m == "q38" else ps.SHORT[m]) + (":  declines 69% of testable claims" if m == "gpt" else "")
        ax.annotate(lab, (u.rate, a.rate), xytext=(dx, dy), textcoords="offset points", fontsize=5.6, ha=ha, va="center")
    ax.set_xlim(0, 0.42)
    ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4])
    ax.set_ylim(0.15, 1.0)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.5", "0.75", "1"])
    ax.set_xlabel("Untestable claims forced into a test (unsafe)")
    ax.set_ylabel("Testable claims typed as the gold standard")
    w = T[T.measure.isin(["acc", "unsafe"])].copy()
    w["model"] = w.model.map(lambda k: ps.MODEL[k][0])
    w["conventions"] = w.arm.map({"A1": "without", "A1c": "with"})
    h = pd.DataFrame([dict(model=f"human annotator {r.who}", measure="acc", k=int(r.k), n=int(r.n), rate=r.rate, lo=r.cp_lo, hi=r.cp_hi,
                           conventions="with") for r in hind.itertuples()] +
                     [dict(model="human annotators, mean of 3 (band: cluster bootstrap)", measure="acc", k=np.nan, n=int(hm.n), rate=hm.rate,
                           lo=hm.boot_lo, hi=hm.boot_hi, conventions="with")])
    SD.add("d", pd.concat([w.drop(columns="arm"), h], ignore_index=True))


def panel_e(ax, T):
    models = ["q38", "w30", ps.RK["gemini"], "claude", "gpt"]
    for i, m in enumerate(models):
        g = T[(T.model == m) & (T.measure == "refusal")].set_index("arm")
        a, b = g.loc["A1"], g.loc["A1c"]
        mk = ps.MODEL[m][1]
        ax.plot([a.rate, b.rate], [i, i], color=ps.G3, lw=0.6, zorder=1)
        ps.pt(ax, a.rate, i, a.lo, a.hi, c=MC[m], m=mk, filled=False, horiz=True)
        ps.pt(ax, b.rate, i, b.lo, b.hi, c=MC[m], m=mk, horiz=True)
    ps.cats(ax, [("Qwen3.8-27B" if m == "q38" else ps.SHORT[m]) for m in models], axis="y", pad=0.6)
    ax.set_xlim(-0.02, 0.8)
    ps.zero(ax, "x")
    ps.grid(ax, "x")
    ax.set_xticks([0, 0.25, 0.5, 0.75])
    ax.set_xticklabels(["0", "0.25", "0.5", "0.75"])
    ax.set_xlabel("Testable claims declined")
    w = T[T.measure == "refusal"].copy()
    w["model"] = w.model.map(lambda k: ps.MODEL[k][0])
    w["conventions"] = w.arm.map({"A1": "without", "A1c": "with"})
    SD.add("e", w.drop(columns="arm"))


def panel_f(ax):
    F_ = an.load("F")
    rng = np.random.default_rng(1)
    S = {(m, a): an.score(F_, f"F_{a}_{m}", a, m, False, rng) for m in ("q38", "w30") for a in ("A1", "A1c")}
    groups, rows = [], []
    for gi, (glab, flag) in enumerate((("No convention\nneeded", False), ("Convention\nneeded", True))):
        for m, x0 in (("q38", -0.27), ("w30", 0.09)):
            v = []
            for a in ("A1", "A1c"):
                D = S[(m, a)]
                Tt = D[(D.cls == "T") & (D.approx == flag)]
                k, n = int(Tt.correct.sum()), len(Tt)
                v.append((k / n, *ps.cp(k, n), k, n))
                rows.append(dict(group=glab.replace("\n", " "), model=ps.MODEL[m][0], conventions="without" if a == "A1" else "with", k=k, n=n,
                                 rate=k / n))
            ax.plot([gi + x0, gi + x0 + 0.18], [v[0][0], v[1][0]], color=ps.G3, lw=0.5, zorder=1)
            ps.pt(ax, gi + x0, v[0][0], v[0][1], v[0][2], c=MC[m], m=ps.MODEL[m][1], filled=False)
            ps.pt(ax, gi + x0 + 0.18, v[1][0], v[1][1], v[1][2], c=MC[m], m=ps.MODEL[m][1])
        groups.append(f"{glab}\n(n = {n})")
    ps.cats(ax, groups, pad=0.6, linespacing=1.05)
    ps.unit(ax)
    ax.set_ylabel("Typed as the gold standard")
    SD.add("f", pd.DataFrame(rows))


def main():
    C = {s: [json.loads(l) for l in open(FE / f"lit/claims_{s}.jsonl")] for s in ("test", "enriched")}
    T = f_table()
    F = ps.Fig(149.0)
    # row 1
    F.label("a", 0, 0.5, "Published claims: few are testable")
    panel_a(F.ax(19.5, 6.5, 158.0, 15.5), C)     # 12-17: 2.5 mm taller (annotation line above the random sample)
    key_with_examples(F, 3.5, 31.1, 176.0)
    # row 2
    y0, h = 51.0, 27.0
    F.label("b", 0, y0 - 8.5, "What blocks a test", sub="random sample; colours as in a")
    panel_b(F.ax(33.5, y0, 50.0, h), C)   # 12-03: labels start at the left edge, like a and d
    F.label("c", 90.0, y0 - 8.5, "Misses are defensible measures or declines", sub="Qwen3.8-27B without written conventions")   # 12-17 night
    panel_c(F.ax(128.0, y0, 48.0, h))
    # row 3
    y0, h = 98.5, 40.0
    F.label("d", 0, y0 - 9.5, "Written conventions cut forced tests")
    F.key(9.0, y0 - 3.0, [("o_", ps.INK, "without conventions"), ("dot", ps.INK, "with written conventions"),
                          ("o", MC["q38"], "Qwen3.8-27B"), ("v", MC["w30"], "Qwen3-30B"), ("s", MC[ps.RK["gemini"]], "Gemini 4"),
                          ("D", MC["claude"], "Claude 5.5"), ("^", MC["gpt"], "GPT 6")], gap=3.0, size=6.0)
    panel_d(F.ax(11.0, y0, 62.0, h), T)
    F.label("e", 84.0, y0 - 9.5, "Testable claims declined")
    panel_e(F.ax(100.0, y0, 28.0, h), T)
    F.label("f", 136.0, y0 - 9.5, "Where conventions help")
    panel_f(F.ax(147.0, y0, 32.0, h))
    SD.save()
    ps.save(F, "Fig4")


if __name__ == "__main__":
    main()
