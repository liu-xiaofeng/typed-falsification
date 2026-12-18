#!/usr/bin/env python3
"""NH-H1 / NH-G1 analysis (amendment of prespecified_NH_audit.txt), written 2026-12-11 before any rater form or any
gold-standard output exists. Aggregates only.

Inputs: returned/FORM_R1.xlsx, returned/FORM_R2.xlsx (the raters' forms), returned/ADJ_decisions.csv (the adjudicator's
paper-level decisions on rater disagreements; columns item_id, testable [yes/no]), private/KEY_nhcheck.json, the
prespecified typer's runs (runs/typing_extended_q38) and, when present, the gold-standard instances
(runs/typing_extended_claude{A,B,C}).

Paper level: "testable as written" = at least one atomic claim and every atomic claim of class T (the rule of
scripts/nh_analyze.py; for the model also compiled). A rater's paper-level class is T, or the class of the first non-T
atomic claim. Consensus: the raters' common T / not-T call, otherwise the adjudicator's decision.

Endpoints: E1 kappa (typer vs consensus, T / not T) with a bootstrap CI over papers, PPV (consensus T among papers the
typer called T) and MISS (consensus T among papers it called not T); E2 human-based share testable as written in the
frame of 335 = (50 PPV + 270 MISS + 15 x 0) / 335, bootstrap within strata; E3 inter-rater kappa (T / not T, 4 classes);
E4 Part A: share of papers whose sentence number equals the typer's extraction; E5 records among papers T for the typer and
for the consensus: same exposure and outcome columns and directions in the first atomic claim, per rater.
G: the same E1, E2 and E5 for the gold standard (majority of instances A, B and, where they differ, C), its frame share
computed on all 335 papers, and kappa A vs B.
Readings (prewritten): R-H1 met if kappa(typer, consensus) >= 0.60 and the E2 95% CI contains the prespecified share
0.149 -> "the human check supports the count of testable claims"; otherwise "the human check does not support it, and the
human-based estimate is reported beside it". R-G1 descriptive: gold standard vs typer against the human consensus.
usage: python analyze_nhcheck.py [--adjudication-sheet]
"""
import argparse
import json
import random
import sys
from pathlib import Path

HC = Path(__file__).resolve().parents[1]
AUD = HC.parent
P3 = AUD.parents[3]
sys.path.insert(0, str(P3 / "paper/_pylib"))
import openpyxl  # noqa: E402

SEED, B = 20261211, 2000
N_T, N_NOT, N_INVALID, FRAME = 50, 270, 15, 335
PRESPEC_SHARE = 50 / 335


def paper_status(run_dir, pid):
    f = run_dir / f"{pid}.json"
    if not f.exists():
        return None
    ch = json.load(open(f))["final"]["checks"]
    return bool(ch) and all(c["class"] == "T" and c["ok"] for c in ch)


def first_record(run_dir, pid):
    f = run_dir / f"{pid}.json"
    if not f.exists():
        return None
    p = json.load(open(f))["final"].get("parsed") or {}
    ac = (p.get("atomic_claims") or [{}])[0]
    r = ac.get("record") or {}
    col = lambda x: (x or {}).get("column") if isinstance(x, dict) else None   # noqa: E731
    dr = lambda x: (x or {}).get("direction") if isinstance(x, dict) else None  # noqa: E731
    return {"exposure": col(r.get("exposure")), "exposure_direction": dr(r.get("exposure")),
            "outcome": col(r.get("outcome")), "outcome_direction": dr(r.get("outcome"))}


def read_form(path):
    wb = openpyxl.load_workbook(path, data_only=True)
    a = {}
    for row in list(wb["Part_A"].iter_rows(values_only=True))[1:]:
        if row[0]:
            a[row[0]] = row[3]
    b = {}
    hdr = [c.value for c in wb["Part_B"][1]]
    for row in list(wb["Part_B"].iter_rows(values_only=True))[1:]:
        d = dict(zip(hdr, row))
        if d.get("item_id") and d.get("class"):
            b.setdefault(d["item_id"], []).append(d)
    return a, b


def paper_class(rows):
    if not rows:
        return "missing"
    rows = sorted(rows, key=lambda d: int(d["atomic_no"]))
    for d in rows:
        if str(d["class"]).strip() != "T":
            return str(d["class"]).strip()
    return "T"


def kappa(x, y):
    n = len(x)
    if n == 0:
        return float("nan")
    po = sum(a == b for a, b in zip(x, y)) / n
    cats = set(x) | set(y)
    pe = sum((x.count(c) / n) * (y.count(c) / n) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def boot(fn, items, strata=None):
    rng, vals = random.Random(SEED), []
    for _ in range(B):
        if strata:
            s = []
            for st in set(strata.values()):
                pool = [i for i in items if strata[i] == st]
                s += [rng.choice(pool) for _ in pool]
        else:
            s = [rng.choice(items) for _ in items]
        v = fn(s)
        if v == v:
            vals.append(v)
    vals.sort()
    return (vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]) if vals else (float("nan"),) * 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adjudication-sheet", action="store_true")
    a = ap.parse_args()
    key = json.load(open(HC / "private/KEY_nhcheck.json"))["items"]
    ret = HC / "returned"
    A1, B1 = read_form(ret / "FORM_R1.xlsx")
    A2, B2 = read_form(ret / "FORM_R2.xlsx")
    ids = sorted(key)
    c1 = {i: paper_class(B1.get(i)) for i in ids}
    c2 = {i: paper_class(B2.get(i)) for i in ids}
    t1 = {i: c1[i] == "T" for i in ids}
    t2 = {i: c2[i] == "T" for i in ids}
    dis = [i for i in ids if t1[i] != t2[i]]
    if a.adjudication_sheet:
        out = ret / "ADJ_sheet.csv"
        with open(out, "w") as f:
            f.write("item_id,rater1_paper_class,rater2_paper_class,testable\n")
            for i in dis:
                f.write(f"{i},{c1[i]},{c2[i]},\n")
        print(f"{len(dis)} disagreements -> {out} (no model output shown)")
        return
    adj = {}
    if dis:
        for line in open(ret / "ADJ_decisions.csv").read().splitlines()[1:]:
            i, v = line.split(",")[0], line.split(",")[-1].strip().lower()
            adj[i] = v == "yes"
    cons = {i: (t1[i] if t1[i] == t2[i] else adj[i]) for i in ids}
    strata = {i: key[i]["stratum"] for i in ids}
    L = ["NH-H1 human check of the NHANES audit: 60 papers (30 typer-T, 30 typer-not-T); two raters, adjudicated", ""]

    def model_block(name, mt, rec_dir):
        x = [mt[i] for i in ids]
        y = [cons[i] for i in ids]
        k = kappa(x, y)
        klo, khi = boot(lambda s: kappa([mt[i] for i in s], [cons[i] for i in s]), ids)
        tT = [i for i in ids if mt[i]]
        tN = [i for i in ids if not mt[i]]
        ppv = sum(cons[i] for i in tT) / len(tT) if tT else float("nan")
        miss = sum(cons[i] for i in tN) / len(tN) if tN else float("nan")
        L.append(f"[{name}] T/U vs consensus: kappa {k:.3f} [{klo:.3f}, {khi:.3f}]; PPV {ppv:.3f} ({sum(cons[i] for i in tT)}/"
                 f"{len(tT)}); MISS {miss:.3f} ({sum(cons[i] for i in tN)}/{len(tN)})")
        if rec_dir is not None:
            for r, B_ in (("R1", B1), ("R2", B2)):
                both = [i for i in ids if mt[i] and cons[i] and B_.get(i)]
                same = 0
                for i in both:
                    m = first_record(rec_dir, key[i]["paper_id"]) or {}
                    h = sorted(B_[i], key=lambda d: int(d["atomic_no"]))[0]
                    eq = lambda u, v: str(u or "").strip().lower() == str(v or "").strip().lower()  # noqa: E731
                    same += all(eq(m.get(f), h.get(f)) for f in ("exposure", "outcome", "exposure_direction",
                                                                 "outcome_direction"))
                L.append(f"    records ({r}): same exposure, outcome and directions in {same}/{len(both)}")
        return k, khi

    qt = {i: bool(paper_status(AUD / "runs/typing_extended_q38", key[i]["paper_id"])) for i in ids}
    kq, kq_hi = model_block("prespecified typer", qt, AUD / "runs/typing_extended_q38")
    tT = [i for i in ids if strata[i] == "model_T"]
    tN = [i for i in ids if strata[i] == "model_not_T"]

    def share(s):
        sT = [i for i in s if strata[i] == "model_T"]
        sN = [i for i in s if strata[i] == "model_not_T"]
        if not sT or not sN:
            return float("nan")
        return (N_T * sum(cons[i] for i in sT) / len(sT) + N_NOT * sum(cons[i] for i in sN) / len(sN)) / FRAME
    sh = share(ids)
    slo, shi = boot(share, ids, strata)
    L.append(f"E2 human-based share testable as written (frame {FRAME}): {sh:.3f} [{slo:.3f}, {shi:.3f}]; "
             f"prespecified {PRESPEC_SHARE:.3f}")
    L.append(f"E3 inter-rater: kappa T/U {kappa([t1[i] for i in ids], [t2[i] for i in ids]):.3f}; 4-class "
             f"{kappa([c1[i] for i in ids], [c2[i] for i in ids]):.3f}; disagreements adjudicated {len(dis)}")
    for r, A_ in (("R1", A1), ("R2", A2)):
        same = sum(1 for i in ids if str(A_.get(i) or "").strip() == str(key[i]["model_sentence_no"]))
        L.append(f"E4 Part A ({r}): sentence = typer's extraction in {same}/{len(ids)}")
    met = kq >= 0.60 and slo <= PRESPEC_SHARE <= shi
    L.append("R-H1 " + ("MET: the human check supports the count of testable claims." if met else
                        "NOT MET: the human check does not support the count of testable claims; the human-based "
                        "estimate is reported beside it."))
    # gold standard (instances A, B, C)
    gd = {s: AUD / f"runs/typing_extended_claude{s}" for s in "ABC"}
    if gd["A"].exists() and gd["B"].exists():
        def gold(pid):
            a_, b_ = paper_status(gd["A"], pid), paper_status(gd["B"], pid)
            if a_ is None or b_ is None:
                return None
            if a_ == b_:
                return a_
            c_ = paper_status(gd["C"], pid)
            return None if c_ is None else c_
        gt = {i: gold(key[i]["paper_id"]) for i in ids}
        if all(v is not None for v in gt.values()):
            model_block("gold standard (majority of A, B, C)", {i: bool(gt[i]) for i in ids}, gd["A"])
        pre = {json.loads(x)["paper_id"]: json.loads(x) for x in open(AUD / "corpus/nh_prescreen.jsonl")}
        frame = sorted(p for p, v in pre.items() if v["prescreen_class"] not in ("not_continuous_nhanes", "retracted"))
        g_all = {p: gold(p) for p in frame}
        n_ok = sum(v is not None for v in g_all.values())
        L.append(f"G gold-standard share testable as written: {sum(bool(v) for v in g_all.values())}/{FRAME} "
                 f"(papers with a gold call {n_ok}); kappa A vs B "
                 f"{kappa([bool(paper_status(gd['A'], p)) for p in frame], [bool(paper_status(gd['B'], p)) for p in frame]):.3f}; "
                 f"kappa typer vs gold {kappa([bool(paper_status(AUD / 'runs/typing_extended_q38', p)) for p in frame], [bool(g_all[p]) for p in frame]):.3f}")
    out = HC / "results"
    out.mkdir(exist_ok=True)
    (out / "NH_H1_summary.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
