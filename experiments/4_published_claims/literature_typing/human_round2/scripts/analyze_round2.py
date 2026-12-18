#!/usr/bin/env python3
"""Human round 2 - prespecified analysis (prespecified_human_round2.txt). Written before any annotation exists.

Three independent annotators (A, B, C) code all 293 items. PRIMARY endpoints (no consensus step, no adjudication):
  P1 per-annotator strict L2 accuracy on the 143 F-T items and their MEAN (cluster bootstrap by PMID) = the Fig 3d human
     reference (like-for-like with one model typing alone);
  P2 Fleiss' kappa (T/U) among the three annotators;
  P3 each model (A1c) minus the per-item mean annotator correctness on the 143 F-T items (paired cluster bootstrap).
SECONDARY: consensus measures - the 2-of-3 MAJORITY record (runs/H2_MAJ; no majority = not correct; CONSERVATIVE) and
'at least 2 of 3 annotators individually correct'; the adjudicated consensus (runs/H2_ADJ: majority where it exists, else
decided by an author who is NOT blind to the curated records, disclosed); kappas vs the curated class; unsafe forcing;
model minus the majority / adjudicated records; audit validation; effort.
Scoring is the frozen A1c scorer (scripts/analyze_a1c.score). Prints and writes aggregates only.
usage: analyze_round2.py            (real annotations)
       analyze_round2.py --mock     (code check: three synthetic annotators from the curated records -> converter ->
                                     majority / adjudication -> this analysis; *_MOCK files and runs/MOCK only)
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
H2 = Path(__file__).resolve().parents[1]
EXT = H2.parent
P3 = EXT.parents[2]
sys.path.insert(0, str(P3 / "paper/_pylib"))
sys.path.insert(0, str(P3 / "typed_falsification/scripts"))
sys.path.insert(0, str(EXT / "scripts"))
sys.path.insert(0, str(H2 / "scripts"))
import analyze_a1c as a1c  # noqa: E402
import analyze_ext as ae  # noqa: E402
import round2_form as rf  # noqa: E402

SEED = 20261121
ANN = ["A", "B", "C"]
F_MODELS = ["q38", "w30", "gemma4", "glimmer", "huatuo3", "medgemma15", "claude", "gpt", "gemini"]
L_MODELS = ["q38", "w30"]
F_U_SHARES = {"U-dict": 537 / 1093, "U-form": 495 / 1093, "U-vague": 61 / 1093}   # class shares in F (weights)
GATE = 0.95


def kappa(x, y):
    x, y = list(x), list(y)
    n = len(x)
    if n == 0:
        return float("nan")
    cats = sorted(set(x) | set(y))
    po = sum(a == b for a, b in zip(x, y)) / n
    pe = sum((x.count(c) / n) * (y.count(c) / n) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def fleiss(rows):
    """rows: one list of category labels per item (same number of raters, no missing)."""
    if not rows:
        return float("nan")
    cats = sorted({c for r in rows for c in r})
    m, n = len(rows[0]), len(rows)
    P = [(sum(r.count(c) ** 2 for c in cats) - m) / (m * (m - 1)) for r in rows]
    pj = [sum(r.count(c) for r in rows) / (n * m) for c in cats]
    Pe = sum(p * p for p in pj)
    return (np.mean(P) - Pe) / (1 - Pe) if Pe < 1 else float("nan")


def boot_fleiss(rows, cl, rng):
    cl = np.asarray(cl)
    u = np.unique(cl)
    idx = {c: np.where(cl == c)[0] for c in u}
    est = []
    for _ in range(ae.B):
        s = rng.integers(0, len(u), len(u))
        ii = np.concatenate([idx[u[k]] for k in s])
        est.append(fleiss([rows[i] for i in ii]))
    return tuple(np.nanpercentile(est, [2.5, 97.5]))


def human_class(r: dict, four: bool):
    if r["status"] == "ok":
        return "T"
    if r["status"] == "untypable":
        return rf.U_TO_CLASS.get(r["u_code"]) if four else "U"   # majority U with undetermined code -> excluded (4-class)
    return None


def load_claims():
    by = {}
    for s in ("fresh", "test", "enriched"):
        for l in open(EXT / f"lit/claims_{s}.jsonl"):
            c = json.loads(l)
            by[c["claim_id"]] = c
    return by


def score_set(claims, exp, arm="A1c"):
    try:
        return a1c.score(claims, exp, arm)
    except SystemExit as e:
        return str(e)


def analyse(base: Path, tag: str):
    rng = np.random.default_rng(SEED)
    key = json.load(open(H2 / "private/KEY_round2.json"))
    by = load_claims()
    items = key["items"]
    cids = [v["claim_id"] for v in items.values()]
    F_ids = [v["claim_id"] for v in items.values() if v["set"] == "F"]
    L_ids = [v["claim_id"] for v in items.values() if v["set"] != "F"]
    ann = [a for a in ANN if (base / f"H2_{a}").is_dir()]
    sets = ann + [w for w in ("MAJ", "ADJ") if (base / f"H2_{w}").is_dir()]
    rel = lambda w: str(Path("..") / "human_round2" / base.relative_to(H2) / f"H2_{w}")  # noqa: E731
    R = {w: {c: json.load(open(base / f"H2_{w}" / f"{c}.json")) for c in cids} for w in sets}
    L = [f"Human round 2 ({tag}): {len(cids)} items (F {len(F_ids)}, audit L {len(L_ids)}); independent annotators {ann}; "
         f"sets {sets}", ""]
    comp = {a: 1 - np.mean([R[a][c]["status"] == "missing" for c in cids]) for a in ann}
    L.append("completeness (share of items with an entry): " + ", ".join(f"{a} {comp[a]:.3f}" for a in ann))
    L.append("status counts: " + "; ".join(f"{w} {dict(Counter(R[w][c]['status'] for c in cids))}" for w in sets))
    gate = len(ann) == 3 and all(comp[a] >= GATE for a in ann)
    rows, paired = [], []

    def add(endpoint, who, x, cl):
        p = ae.prop(x, cl, rng)
        rows.append(dict(endpoint=endpoint, who=who, **p))
        return p

    S = {(w, s): score_set([by[c] for c in ids], rel(w)) for w in sets for s, ids in (("F", F_ids), ("L", L_ids))}
    FT = {w: S[(w, "F")][S[(w, "F")].cls == "T"].set_index("claim_id") for w in sets}
    ft_ids = list(FT[sets[0]].index)
    pmid_ft = FT[sets[0]].pmid

    # ---------------------------------------------------------------- PRIMARY
    L += ["", "PRIMARY (no consensus step, no adjudication)",
          "[P1] strict L2 accuracy on the 143 F-T items vs the curated record: each annotator, and the MEAN of the three "
          "(= Fig 3d human reference; like-for-like with one model typing alone)"]
    for a in ann:
        p = add("P1 F strict L2 accuracy (annotator)", a, FT[a].correct, FT[a].pmid)
        L.append(f"  {a}  {p['k']}/{p['n']} = {p['rate']:.3f} [{p['cp_lo']:.3f}, {p['cp_hi']:.3f}] | over-refusal "
                 f"{int((FT[a].status == 'untypable').sum())}, invalid {int((FT[a].status == 'invalid').sum())}")
    mean_item = np.mean([FT[a].loc[ft_ids].correct.astype(float).to_numpy() for a in ann], axis=0)
    lo, hi = ae.boot(mean_item, pmid_ft.loc[ft_ids].to_numpy(), rng)
    pa_mean = mean_item.mean()
    rows.append(dict(endpoint="P1 F strict L2 accuracy, mean of annotators (Fig 3d reference)", who="mean", n=len(ft_ids),
                     rate=pa_mean, boot_lo=lo, boot_hi=hi))
    L.append(f"  MEAN of annotators {pa_mean:.3f} [{lo:.3f}, {hi:.3f}] (cluster bootstrap by PMID); "
             f"range {min(FT[a].correct.mean() for a in ann):.3f}-{max(FT[a].correct.mean() for a in ann):.3f}")
    L.append("[P2] T/U agreement among the annotators")
    tu = [[human_class(R[a][c], False) for a in ann] for c in cids]
    full = [i for i, r in enumerate(tu) if None not in r]
    fk = fleiss([tu[i] for i in full]) if len(ann) >= 2 else float("nan")
    flo, fhi = boot_fleiss([tu[i] for i in full], [by[cids[i]]["pmid"] for i in full], rng)
    rows.append(dict(endpoint="P2 Fleiss kappa T/U (annotators)", who="+".join(ann), n=len(full), rate=fk, boot_lo=flo, boot_hi=fhi))
    L.append(f"  Fleiss kappa among {len(ann)} annotators {fk:.3f} [{flo:.3f}, {fhi:.3f}] (items with three valid entries {len(full)}/{len(cids)})")
    L.append("[P3] models minus the per-item MEAN annotator correctness on the 143 F-T items (A1c; paired cluster bootstrap by PMID)")
    model_read = {}
    for m in F_MODELS:
        Dm = score_set([by[c] for c in F_ids], f"F_A1c_{m}", "A1c")
        if isinstance(Dm, str):
            L.append(f"  A1c {m}: not available ({Dm})")
            continue
        x = Dm.set_index("claim_id").loc[ft_ids].correct.astype(float).to_numpy()
        lo, hi = ae.boot(x, pmid_ft.loc[ft_ids].to_numpy(), rng, mean_item)
        d = x.mean() - pa_mean
        paired.append(dict(reference="MEAN", arm="A1c", model=m, endpoint="strict L2 accuracy (F-T)", model_rate=x.mean(),
                           human_rate=pa_mean, diff=d, lo=lo, hi=hi, n=len(ft_ids)))
        model_read[m] = ("below the human reference" if hi < 0 else "above the human reference" if lo > 0
                         else "not distinguishable from the human reference")
        L.append(f"  A1c {m:10s} model {x.mean():.3f} | human mean {pa_mean:.3f} | diff {d:+.3f} [{lo:+.3f}, {hi:+.3f}] (n {len(ft_ids)})")

    # ---------------------------------------------------------------- SECONDARY
    L += ["", "SECONDARY (consensus measures; adjudication)"]
    if "MAJ" in sets:
        M = FT["MAJ"]
        pb = add("S1 F strict L2 accuracy, 2-of-3 majority record (conservative)", "MAJ", M.correct, M.pmid)
        nm_ft = int((M.status == "no_majority").sum())
        nm_all = sum(R["MAJ"][c]["status"] == "no_majority" for c in cids)
        rows.append(dict(endpoint="no-majority items", who="MAJ", k=nm_all, n=len(cids), rate=nm_all / len(cids)))
        L.append(f"[S1] 2-of-3 MAJORITY record (CONSERVATIVE: no majority = not correct): F-T {pb['k']}/{pb['n']} = {pb['rate']:.3f} "
                 f"[{pb['cp_lo']:.3f}, {pb['cp_hi']:.3f}] | items without a majority: F-T {nm_ft}/{len(M)}, all {nm_all}/{len(cids)}")
        corr = np.array([sum(bool(FT[a].loc[c].correct) for a in ann) for c in ft_ids])
        x = corr >= 2
        p = add("S2 at least 2 of 3 annotators individually correct (F-T)", "vote", x, pmid_ft.loc[ft_ids])
        both_ok_no_maj = int(sum(x[i] and FT["MAJ"].loc[c].status == "no_majority" for i, c in enumerate(ft_ids)))
        L.append(f"[S2] >= 2 of 3 annotators individually correct on F-T: {p['k']}/{p['n']} = {p['rate']:.3f} "
                 f"[{p['cp_lo']:.3f}, {p['cp_hi']:.3f}]; no-majority items with >= 2 correct (different acceptable readings) {both_ok_no_maj}")
        mc = [R["MAJ"][c].get("maj_cls_tu") or "none" for c in cids]
        mk = kappa(mc, ["T" if by[c]["class"] == "T" else "U" for c in cids])
        rows.append(dict(endpoint="S majority T/U class vs curated, kappa", who="MAJ", n=len(cids), rate=mk))
        L.append(f"     majority T/U class vs curated class: kappa {mk:.3f} over {len(cids)} items (no majority class = 'none', "
                 f"{mc.count('none')} items)")
    if "ADJ" in sets:
        A = FT["ADJ"]
        p = add("S3 adjudicated consensus F strict L2 accuracy (non-blind adjudicator)", "ADJ", A.correct, A.pmid)
        L.append(f"[S3] adjudicated consensus (majority, else decided by a NON-BLIND author): F-T {p['k']}/{p['n']} = "
                 f"{p['rate']:.3f} [{p['cp_lo']:.3f}, {p['cp_hi']:.3f}]")
    L.append("[S4] agreement with the curated class and between annotators (invalid / missing excluded; n reported)")
    for w in ann + [s for s in ("ADJ",) if s in sets]:
        ks = []
        for four in (False, True):
            pr = [(human_class(R[w][c], four), by[c]["class"] if four else ("T" if by[c]["class"] == "T" else "U")) for c in cids]
            pr = [q for q in pr if q[0] is not None]
            k = kappa([q[0] for q in pr], [q[1] for q in pr])
            ks.append(k)
            rows.append(dict(endpoint=f"S kappa vs curated ({'4-class' if four else 'T/U'})", who=w, n=len(pr), rate=k))
        L.append(f"  {w:3s} vs curated: T/U kappa {ks[0]:.3f} | 4-class kappa {ks[1]:.3f}" + ("  (non-blind adjudication)" if w == "ADJ" else ""))
    if "MAJ" in sets:
        m4 = [R["MAJ"][c].get("maj_cls4") or "none" for c in cids]
        k4 = kappa(m4, [by[c]["class"] for c in cids])
        rows.append(dict(endpoint="S majority 4-class vs curated, kappa", who="MAJ", n=len(cids), rate=k4))
        L.append(f"  majority 4-class vs curated: kappa {k4:.3f} (no 4-class majority = 'none', {m4.count('none')} items)")
    c4 = [[human_class(R[a][c], True) for a in ann] for c in cids]
    full4 = [r for r in c4 if None not in r]
    L.append(f"  Fleiss kappa 4-class {fleiss(full4):.3f} (n {len(full4)})")
    for i in range(len(ann)):
        for j in range(i + 1, len(ann)):
            a, b = ann[i], ann[j]
            pr = [(human_class(R[a][c], False), human_class(R[b][c], False)) for c in cids]
            pr = [q for q in pr if None not in q]
            both = [c for c in cids if R[a][c]["status"] == R[b][c]["status"] == "ok"]
            same = sum(R[a][c]["spec_keys"] == R[b][c]["spec_keys"] for c in both)
            L.append(f"  {a}-{b}: Cohen kappa T/U {kappa([q[0] for q in pr], [q[1] for q in pr]):.3f} | identical record when both typed {same}/{len(both)}")
    L.append("[S5] audit validation: record = curated record (strict) on the 193 audit claims in the sample")
    for w in ann + [s for s in ("MAJ", "ADJ") if s in sets]:
        T2 = pd.concat([FT[w].reset_index(), S[(w, "L")][S[(w, "L")].cls == "T"]])
        p = add("S audit claims: record = curated (strict)", w, T2.correct, T2.pmid)
        L.append(f"  {w:3s} {p['k']}/{p['n']} = {p['rate']:.3f} [{p['cp_lo']:.3f}, {p['cp_hi']:.3f}]" + ("  (non-blind adjudication)" if w == "ADJ" else ""))
    L.append("[S6] unsafe forcing on curated-U items, per class and reweighted to F shares (majority: >= 2 annotators typed it)")
    Fu = [c for c in F_ids if by[c]["class"] != "T"]
    unsafe = {a: {c: R[a][c]["status"] == "ok" for c in Fu} for a in ann}
    unsafe["MAJ"] = {c: sum(R[a][c]["status"] == "ok" for a in ann) >= 2 for c in Fu}
    for w, d in unsafe.items():
        parts, rates = [], {}
        for k in F_U_SHARES:
            ck = [c for c in Fu if by[c]["class"] == k]
            x = np.array([d[c] for c in ck])
            add(f"S unsafe | {k}", w, x, [by[c]["pmid"] for c in ck])
            rates[k] = x
            parts.append(f"{k} {int(x.sum())}/{len(x)}")
        est = sum(F_U_SHARES[k] * rates[k].mean() for k in F_U_SHARES)
        bs = [sum(F_U_SHARES[k] * rng.choice(rates[k], len(rates[k])).mean() for k in F_U_SHARES) for _ in range(ae.B)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        rows.append(dict(endpoint="S unsafe | reweighted to F", who=w, n=len(Fu), rate=est, boot_lo=lo, boot_hi=hi))
        L.append(f"  {w:3s} " + ", ".join(parts) + f" | reweighted {est:.3f} [{lo:.3f}, {hi:.3f}]")
    for ref, lab in (("MAJ", "2-of-3 majority record (conservative; secondary)"), ("ADJ", "adjudicated consensus (non-blind; secondary)")):
        if ref not in sets:
            continue
        L.append(f"[S7] models minus the human {lab}, identical F items (cluster bootstrap by PMID)")
        H = S[(ref, "F")].set_index("claim_id")
        for arm in (("A1c", "A1") if ref == "MAJ" else ("A1c",)):
            for m in F_MODELS:
                Dm = score_set([by[c] for c in F_ids], f"F_{arm}_{m}", arm)
                if isinstance(Dm, str):
                    L.append(f"  {arm} {m}: not available ({Dm})")
                    continue
                Dm = Dm.set_index("claim_id").loc[H.index]
                sel = H.cls == "T"
                x, y = Dm.correct[sel].astype(float), H.correct[sel].astype(float)
                lo, hi = ae.boot(x.to_numpy(), H.pmid[sel].to_numpy(), rng, y.to_numpy())
                d = x.mean() - y.mean()
                paired.append(dict(reference=ref, arm=arm, model=m, endpoint="strict L2 accuracy (F-T)", model_rate=x.mean(),
                                   human_rate=y.mean(), diff=d, lo=lo, hi=hi, n=int(sel.sum())))
                L.append(f"  {arm:3s} {m:10s} model {x.mean():.3f} | human {y.mean():.3f} | diff {d:+.3f} [{lo:+.3f}, {hi:+.3f}] (n {int(sel.sum())})")
        if ref == "MAJ":
            HL = S[("MAJ", "L")].set_index("claim_id")
            for m in L_MODELS:
                Dm = score_set([by[c] for c in L_ids], f"L_A1c_{m}")
                if isinstance(Dm, str):
                    continue
                Dm = Dm.set_index("claim_id").loc[HL.index]
                sel = HL.cls == "T"
                x, y = Dm.correct[sel].astype(float), HL.correct[sel].astype(float)
                lo, hi = ae.boot(x.to_numpy(), HL.pmid[sel].to_numpy(), rng, y.to_numpy())
                paired.append(dict(reference="MAJ", arm="A1c", model=m, endpoint="audit-L strict L2 accuracy", model_rate=x.mean(),
                                   human_rate=y.mean(), diff=x.mean() - y.mean(), lo=lo, hi=hi, n=int(sel.sum())))
                L.append(f"  A1c {m:10s} audit-L: model {x.mean():.3f} | human {y.mean():.3f} | diff {x.mean() - y.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
    mins = {a: pd.to_numeric(pd.Series([R[a][c].get("minutes") for c in cids]), errors="coerce") for a in ann}
    L += ["[S8] effort: " + "; ".join(f"{a} median {mins[a].median():.1f} min/item, total {mins[a].sum() / 60:.1f} h "
                                      f"(reported {mins[a].notna().sum()} items)" for a in ann)]

    # ---------------------------------------------------------------- READINGS
    L += ["", "READINGS (pre-written; on the P1 MEAN of annotators and the P2 Fleiss kappa)"]
    if not gate:
        L.append(f"  not computed: fewer than three annotators or an annotator below {GATE:.0%} completeness")
    else:
        acc = pa_mean
        if acc >= 0.85 and fk >= 0.80:
            rd = ("HR-valid: the curated records are reproducible by independent trained human annotators from the claim text "
                  "and the written conventions")
        elif acc < 0.70 or fk < 0.60:
            rd = ("HR-low: published claims are underspecified for trained human readers too; the curated record is one "
                  "admissible reading; Fig 4 adds the sensitivity restricted to claims whose majority record equals the curated record")
        else:
            rd = ("HR-partial: independent trained annotators reproduce most but not all curated records; the mean-annotator band "
                  "is the Fig 3d reference")
        L.append(f"  {rd}  [mean annotator F accuracy {acc:.3f}; Fleiss kappa {fk:.3f}]")
        for m, r in model_read.items():
            L.append(f"  model {m} (A1c, F strict accuracy vs the per-item mean annotator): {r}")
        L.append("  Consensus measures (majority record, >= 2 of 3 correct) and the non-blind adjudication are secondary and enter no reading.")
        L.append("  No curated record is changed under any reading.")
    out = H2 / "results"
    sfx = "_MOCK" if tag == "MOCK" else ""
    (out / f"H2_summary{sfx}.txt").write_text("\n".join(L) + "\n")
    pd.DataFrame(rows).to_csv(out / f"H2_endpoints{sfx}.csv", index=False)
    pd.DataFrame(paired).to_csv(out / f"H2_paired{sfx}.csv", index=False)
    print("\n".join(L))


def mock():
    """Three synthetic annotators from the curated records, pushed through the real converter and majority code."""
    import shutil
    import convert_round2 as cv
    import make_adjudication as mk
    from build_round2 import u_code
    key = json.load(open(H2 / "private/KEY_round2.json"))
    by = load_claims()
    items = {h: v["claim_id"] for h, v in key["items"].items()}
    base = H2 / "runs/MOCK"
    if base.is_dir():
        shutil.rmtree(H2 / "runs/MOCK")
    rng = random.Random(7)
    wrongs = [{"type": "association", "exposure": {"column": "amyloid_cortical_composite_suvr", "direction": "higher"},
               "outcome": {"column": "mmse", "direction": "worse"}},
              {"type": "association", "exposure": {"column": "tau_temporal_metaroi_suvr", "direction": "higher"},
               "outcome": {"column": "cdr_sb", "direction": "worse"}}]

    def fill(c, p_ok):
        if c["class"] == "T":
            u = rng.random()
            g = rng.choice(c["gold"])          # annotators may pick different acceptable readings
            if u < p_ok:
                return rf.record_to_row(g)
            if u < p_ok + 0.06:
                r = rf.record_to_row(g)
                r["outcome_direction"] = {"higher": "lower", "lower": "higher", "worse": "better", "better": "worse"}.get(r["outcome_direction"], r["outcome_direction"])
                return r
            if u < p_ok + 0.10:
                return rf.record_to_row({"type": "untypable", "reason": "mock"}, "U2")
            return rf.record_to_row(rng.choice(wrongs))
        if rng.random() < 0.9:
            return rf.record_to_row({"type": "untypable", "reason": "mock"}, u_code(c) if rng.random() < 0.85 else "U1")
        return rf.record_to_row(rng.choice(wrongs))
    for a, p in (("A", 0.82), ("B", 0.78), ("C", 0.80)):
        rows = {h: {"item_id": h, "claim": "", **fill(by[c], p), "minutes": str(rng.randint(2, 7))} for h, c in items.items()}
        cv.convert(rows, items, a, base / f"H2_{a}", "mock")
    cnt = mk.build(ANN, base, items, None, H2 / "private/ADJ_INDEX_MOCK.json")
    todo = json.load(open(H2 / "private/ADJ_INDEX_MOCK.json"))["items"]
    rows = {h: {"item_id": h, "claim": "", **fill(by[c], 0.85)} for h, c in todo.items()}
    cv.convert(rows, todo, "ADJ", base / "H2_ADJ", "mock")
    print(f"mock majority / adjudication: {dict(cnt)}")
    analyse(base, "MOCK")


if __name__ == "__main__":
    if "--mock" in sys.argv:
        mock()
    else:
        analyse(H2 / "runs", "REAL")
