#!/usr/bin/env python3
"""[2026-12-16: output ED4; script was make_ed8.py, output ED8] Extended Data Fig. 7 | Reliability of the gold standards and outcome of curating the agent's drafts.  Aggregates only; every number is
parsed from an existing agreement file (no re-annotation, no new computation beyond Clopper-Pearson intervals of counts):
  experiments/4_published_claims/literature_typing/results/blind2_agreement.txt            blind second annotator, literature set L (40 check claims; all 254)
  experiments/4_published_claims/literature_typing/results/blindF_agreement.txt            blind second annotator, fresh set F (288), before adjudication
  experiments/4_published_claims/literature_typing/results/L2cat_agreement.txt             two coders, failure categories of the 49 missed testable claims
  experiments/4_published_claims/imaging_audit/gold/rater2_agreement.txt                  two human raters, 40 check claims + 20 paraphrases (no CI on file)
  experiments/4_published_claims/imaging_audit/results/records_confirmation.txt           outcome of checking the 266 agent drafts against the gold record
-> ED8.pdf / .svg / .tiff / .png, source_data/ED8.xlsx"""
import ast
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import paperstyle as ps  # noqa: E402

ps.apply()
P3 = ps.P3
SD = ps.Source("ED4")


def blind(path, header):
    """4-class and T-vs-U kappa (+CI), record agreement among both-T for the block starting with `header`."""
    t = Path(path).read_text()
    b = t[t.index(header):]
    k4 = re.search(r"4-class agreement (\d+)/(\d+) = [\d.]+ CP [\d.]+-[\d.]+; kappa ([\d.]+) \[([\d.]+), ([\d.]+)\]", b)
    k2 = re.search(r"T-vs-U agreement (\d+)/(\d+) = [\d.]+; kappa ([\d.]+) \[([\d.]+), ([\d.]+)\]", b)
    rc = re.search(r"record agreement among both-T: (\d+)/(\d+)", b)
    return (dict(k=int(k4[1]), n=int(k4[2]), kappa=float(k4[3]), lo=float(k4[4]), hi=float(k4[5])),
            dict(k=int(k2[1]), n=int(k2[2]), kappa=float(k2[3]), lo=float(k2[4]), hi=float(k2[5])), (int(rc[1]), int(rc[2])))


def load():
    fe, f3 = P3 / "experiments/4_published_claims/literature_typing/results", P3 / "experiments/4_published_claims/imaging_audit"
    L4, L2, Lrec = blind(fe / "blind2_agreement.txt", "== all items")
    C4, C2, Crec = blind(fe / "blind2_agreement.txt", "== 40 check-form claims")
    F4, F2, Frec = blind(fe / "blindF_agreement.txt", "== all items")
    t = (fe / "blind2_agreement.txt").read_text()
    par = re.search(r"paraphrases: same meaning (\d+)/(\d+)", t)
    c = (fe / "L2cat_agreement.txt").read_text()
    c8 = re.search(r"8 codes: agreement [\d.]+ \((\d+)/(\d+)\), kappa ([\d.]+) \[([\d.]+), ([\d.]+)\]", c)
    c3 = re.search(r"3 macro groups: agreement [\d.]+ \((\d+)/(\d+)\), kappa ([\d.]+) \[([\d.]+), ([\d.]+)\]", c)
    r = (f3 / "gold/rater2_agreement.txt").read_text()
    rr = {}
    for key, pat in (("r2g", r"rater 2 vs gold:"), ("r12", r"rater 2 vs rater 1:"), ("r1g", r"rater 1 vs gold:")):
        line = next(x for x in r.splitlines() if x.startswith(pat))
        m4 = re.search(r"4-class (\d+)/(\d+), kappa ([\d.]+); T-vs-U kappa ([\d.]+)", line)
        mr = re.search(r"records among both-T \{'match': (\d+)\}", line)
        rr[key] = dict(k=int(m4[1]), n=int(m4[2]), k4=float(m4[3]), k2=float(m4[4]), rec=int(mr[1]) if mr else None)
    u = (f3 / "gold/user_check_agreement.txt").read_text()
    rr["r1g"]["rec"] = int(re.search(r"records among both-T: \{'match': (\d+)\}", u)[1])
    pp = re.search(r"paraphrases: rater 2 same meaning (\d+)/(\d+); rater 1 (\d+)/(\d+)", r)
    s = (f3 / "results/records_confirmation.txt").read_text()
    conf = ast.literal_eval(re.search(r"confirmation (\{.*?\})", s)[1])
    byset = ast.literal_eval(re.search(r"by set (\{.*\})", s)[1])
    return dict(L4=L4, L2=L2, Lrec=Lrec, C4=C4, C2=C2, Crec=Crec, F4=F4, F2=F2, Frec=Frec, par=(int(par[1]), int(par[2])),
                c8=c8, c3=c3, rr=rr, pp=pp, conf=conf, byset=byset)


GROUP_C = {"model": ps.NAVY, "human": "#4DBBD5", "coder": ps.PINK_L}   # 12-02: no pink with green   # v12: annotator groups in distinct hues


def panel_a(ax, D):
    rows, groups, y = [], [], 0.0
    gcol = [ps.NAVY]

    def add(label, four, two, src, ci4=True):
        nonlocal y
        if four is not None:
            ps.pt(ax, four["kappa"], y - 0.13, four.get("lo"), four.get("hi"), c=gcol[0], horiz=True)
            rows.append(dict(comparison=label, statistic="kappa, primary coding", kappa=four["kappa"], lo=four.get("lo"), hi=four.get("hi"),
                             agree=four.get("k"), n=four.get("n"), file=src))
        if two is not None:
            ps.pt(ax, two["kappa"], y + 0.13, two.get("lo"), two.get("hi"), c=gcol[0], filled=False, horiz=True)
            rows.append(dict(comparison=label, statistic="kappa, testable vs untestable", kappa=two["kappa"], lo=two.get("lo"),
                             hi=two.get("hi"), agree=two.get("k"), n=two.get("n"), file=src))
        ticks.append((y, label))
        y += 1.0

    ticks = []
    groups.append((y, "Blind second annotation by independent model instances"))
    y += 0.75
    add("Random + enriched (254 claims)", D["L4"], D["L2"], "experiments/4_published_claims/literature_typing/results/blind2_agreement.txt")
    add("Fresh sample (288 claims)", D["F4"], D["F2"], "experiments/4_published_claims/literature_typing/results/blindF_agreement.txt")
    add("40 check claims", D["C4"], D["C2"], "experiments/4_published_claims/literature_typing/results/blind2_agreement.txt")
    y += 0.35
    groups.append((y, "Two human raters, the same 40 check claims"))
    gcol[0] = GROUP_C["human"]
    y += 0.75
    rr = D["rr"]
    for key, lab in (("r1g", "Rater 1 vs gold"), ("r2g", "Rater 2 vs gold"), ("r12", "Rater 1 vs rater 2")):
        add(lab, dict(kappa=rr[key]["k4"], k=rr[key]["k"], n=rr[key]["n"]), dict(kappa=rr[key]["k2"]), "experiments/4_published_claims/imaging_audit/gold/rater2_agreement.txt")
    y += 0.35
    groups.append((y, "Why testable claims were missed: two coders, 49 claims"))
    gcol[0] = GROUP_C["coder"]
    y += 0.75
    c8, c3 = D["c8"], D["c3"]
    add("8 failure codes", dict(kappa=float(c8[3]), lo=float(c8[4]), hi=float(c8[5]), k=int(c8[1]), n=int(c8[2])), None,
        "experiments/4_published_claims/literature_typing/results/L2cat_agreement.txt")
    add("3 macro groups", dict(kappa=float(c3[3]), lo=float(c3[4]), hi=float(c3[5]), k=int(c3[1]), n=int(c3[2])), None,
        "experiments/4_published_claims/literature_typing/results/L2cat_agreement.txt")
    ax.set_yticks([t[0] for t in ticks])
    ax.set_yticklabels([t[1] for t in ticks])
    ax.tick_params(axis="y", length=0, pad=2.5)
    for (gy, gl), gc in zip(groups, (GROUP_C["model"], GROUP_C["human"], GROUP_C["coder"])):
        ax.text(-0.02, gy, gl, transform=ax.get_yaxis_transform(), fontsize=6.0, fontweight="bold", ha="right", va="center",
                color=ps.tones(gc)["deep"])
    ax.set_ylim(y - 0.4, -0.5)
    ax.set_xlim(0.6, 1.005)
    ax.set_xticks([0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_xticklabels(["0.6", "0.7", "0.8", "0.9", "1"])
    ax.set_xlabel("Cohen's kappa")
    SD.add("a", pd.DataFrame(rows))


def panel_b(ax, D):
    rr = D["rr"]
    items = [("Random + enriched, annotator vs gold", *D["Lrec"], "typed record", "experiments/4_published_claims/literature_typing/results/blind2_agreement.txt"),
             ("Fresh sample, annotator vs gold", *D["Frec"], "typed record", "experiments/4_published_claims/literature_typing/results/blindF_agreement.txt"),
             ("Check claims, annotator vs gold", *D["Crec"], "typed record", "experiments/4_published_claims/literature_typing/results/blind2_agreement.txt"),
             ("Check claims, rater 1 vs gold", rr["r1g"]["rec"], rr["r1g"]["rec"], "typed record", "experiments/4_published_claims/imaging_audit/gold/user_check_agreement.txt"),
             ("Check claims, rater 2 vs gold", rr["r2g"]["rec"], rr["r2g"]["rec"], "typed record", "experiments/4_published_claims/imaging_audit/gold/rater2_agreement.txt"),
             ("Check claims, rater 1 vs rater 2", rr["r12"]["rec"], rr["r12"]["rec"], "typed record", "experiments/4_published_claims/imaging_audit/gold/rater2_agreement.txt"),
             ("Paraphrases, annotator", *D["par"], "same meaning", "experiments/4_published_claims/literature_typing/results/blind2_agreement.txt"),
             ("Paraphrases, rater 1", int(D["pp"][3]), int(D["pp"][4]), "same meaning", "experiments/4_published_claims/imaging_audit/gold/rater2_agreement.txt"),
             ("Paraphrases, rater 2", int(D["pp"][1]), int(D["pp"][2]), "same meaning", "experiments/4_published_claims/imaging_audit/gold/rater2_agreement.txt")]
    rows = []
    for i, (lab, k, n, what, src) in enumerate(items):
        lo, hi = ps.cp(k, n)
        ps.pt(ax, k / n, i, lo, hi, c=GROUP_C["model"] if "annotator" in lab else GROUP_C["human"], horiz=True,
              m="o" if what == "typed record" else "s")
        ax.text(1.03, i, f"{k}/{n}", va="center", ha="left", fontsize=5.6)
        rows.append(dict(item=lab, judgement=what, agree=k, n=n, share=k / n, lo=lo, hi=hi, file=src))
    ax.axhline(5.5, color=ps.G4, lw=0.5)
    ps.cats(ax, [i[0] for i in items], axis="y", pad=0.6)
    for t_, it in zip(ax.get_yticklabels(), items):                  # v12: row labels in the annotator group's hue (as in a)
        t_.set_color(ps.tones(GROUP_C["model"] if "annotator" in it[0] else GROUP_C["human"])["deep"])
    ax.set_xlim(0.7, 1.005)
    ax.set_xticks([0.7, 0.8, 0.9, 1.0])
    ax.set_xticklabels(["0.7", "0.8", "0.9", "1"])
    ax.set_xlabel("Agreement")
    SD.add("b", pd.DataFrame(rows))


def panel_c(ax, D):
    # categories as defined in experiments/4_published_claims/imaging_audit/scripts/claims/records.py
    # v9.1: the colours of the typed-record stacks (correct = cobalt, correct but narrower = pale cobalt, differs = deep amber,
    # no record = sand)
    cats = [("confirmed", "matches the reference", ps.OK_C), ("narrower", "matches; reference has more", ps.PART_C),          # v12 outcomes
            ("differs", "differs", ps.POPPER), ("refused", "no record", ps.RESID)]          # v11 (R2)
    sets = [("All 266 drafts", None), ("Fresh sample", "F"), ("Enriched sample", "L_enriched"), ("Random sample", "L_random")]
    rows = []
    for i, (lab, s) in enumerate(sets):
        cnt = {c: (D["conf"][c] if s is None else D["byset"].get((s, c), 0)) for c, _, _ in cats}
        n = sum(cnt.values())
        left = 0.0
        for c, name, col in cats:
            w = cnt[c] / n
            ax.barh(i, w, left=left, height=0.6, color=col, edgecolor=ps.WHITE, lw=0.6)
            if w > 0.07:
                ax.text(left + w / 2, i, str(cnt[c]), ha="center", va="center", fontsize=5.6, color=ps.WHITE if ps.lum(col) < 0.55 else ps.INK)
            rows.append(dict(sample=lab, outcome=name, count=cnt[c], n=n, share=w))
            left += w
    ps.cats(ax, [s[0] for s in sets], axis="y", pad=0.6)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0", "25", "50", "75", "100"])
    ax.set_xlabel("Model-drafted records (%)")
    SD.add("c", pd.DataFrame(rows))
    return [("box", col, name) for _, name, col in cats]


def main():
    D = load()
    F = ps.Fig(118.0)
    F.label("a", 0, 0.5, "Agreement with the reference records")
    XA = 60.5          # 12-16 (author): panel a pushed to the left edge so that the labels of b no longer touch it
    F.key(XA, 6.2, [("dot", ps.INK, "primary coding (4 classes, or failure codes)"), ("o_", ps.INK, "testable vs untestable")],
          size=5.8)
    panel_a(F.ax(XA, 9.5, 46.0, 64.0), D)
    F.label("b", 124.0, 0.5, "Agreement on records and paraphrases")
    F.key(124.0 + 30.5, 6.2, [("o", ps.INK, "record"), ("s", ps.INK, "paraphrase")], size=5.8)
    panel_b(F.ax(154.5, 9.5, 17.0, 64.0), D)
    F.label("c", 0, 86.0, "Model drafts checked against the reference records")
    ax = F.ax(24.0, 92.5, 116.0, 17.5)   # 12-16 (author): wider bars, the four keys stacked top to bottom
    key = panel_c(ax, D)
    for i, k in enumerate(key):
        F.key(145.0, 94.2 + 4.3 * i, [k], size=5.8)
    SD.save()
    ps.save(F, "ED4")


if __name__ == "__main__":
    main()
