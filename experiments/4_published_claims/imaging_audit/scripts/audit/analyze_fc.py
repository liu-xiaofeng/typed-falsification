#!/usr/bin/env python3
"""Plan FC analysis (prespecified in experiments/4_published_claims/imaging_audit/provenance/prespecified_FC.txt). Aggregates of literature-level data
only (no participant data are read; the audit enters through test-level aggregates, results/audit/*_tests.csv).

Inputs: the two returned forms (FORM_FC1*.xlsx, S.L.; FORM_FC2*.xlsx, F.Z.), the distributed forms (integrity check of
every non-answer cell), the private key (fidelity/private/KEY_FC.json) and, when needed, X.L.'s adjudication
(fidelity/adjudication/ADJ_FC_decisions.csv: columns item, decision in {A, C, U}).
Groups per reading: A = category 1 or 2 (keeps the meaning or a stated convention), C = category 3 (changes the claim),
U = category 4 (cannot judge). Consensus: same group -> that group; A vs U -> A; C vs A or C vs U -> X.L. decides.
If any such reading lacks a decision, the script writes the adjudication sheet (no audit result in it) and stops
before any endpoint is computed.
Endpoints
  FC-1  per-rater category shares; consensus group shares per reading and per claim; Cohen's kappa (4 categories,
        3 groups; per claim: the yes / partly / no question) with a cluster bootstrap over claims; full cross-tables.
  FC-2  PRIMARY: corrected audit (CONF_confirmed with the 10 VAL-S pairs treated as source; 154 / 241). Strict subset =
        claims whose testable readings are all consensus A. Met if |share(strict) - share(all)| <= 0.10.
        Sensitivity: claims with any consensus-C testable reading removed, e-BH rerun (frozen aggregation).
        SECONDARY: the same on the frozen audit (155 / 242).
  FC-3  the 20 testable-as-written claims of the random sample (20 / 637): claims with any consensus-C reading (all
        readings, testable or not) move out; lenient variant: only claims whose readings are all consensus C.
usage: PYTHONPATH=paper/_pylib python -B analyze_fc.py [--forms DIR] [--adj FILE] [--out DIR] [--key FILE]"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[5]
F3 = ROOT / "experiments/4_published_claims/imaging_audit"
FID = F3 / "fidelity"
sys.path.insert(0, str(F3 / "scripts/stats"))
sys.path.insert(0, str(F3 / "scripts/audit"))
sys.path.insert(0, str(ROOT / "experiments/3_record_checks/consistency_checks/scripts"))
import evalues as ev  # noqa: E402
from analyze_audit import Q, cp, readings  # noqa: E402
from val_source_sensitivity import e1  # noqa: E402

SEED, B, MARGIN, N_RANDOM = 20261212, 2000, 0.10, 637
FORMS = {"FC1": "S.L.", "FC2": "F.Z."}
GROUP = {1: "A", 2: "A", 3: "C", 4: "U"}
CLAIM_Q = "Do the readings, taken together, represent the claim?"


def kappa(a, b, cats):
    a, b = np.asarray(a), np.asarray(b)
    po = float(np.mean(a == b))
    pe = float(sum(np.mean(a == c) * np.mean(b == c) for c in cats))
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def kappa_boot(df, ca, cb, cats, cluster, rng):
    g = df.groupby(cluster).indices
    keys = list(g)
    out = []
    for _ in range(B):
        idx = np.concatenate([g[keys[i]] for i in rng.integers(0, len(keys), len(keys))])
        s = df.iloc[idx]
        out.append(kappa(s[ca], s[cb], cats))
    out = np.array(out)
    out = out[np.isfinite(out)]
    return float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))


def blank(v):
    return v is None or (isinstance(v, float) and np.isnan(v)) or str(v).strip() == ""


def read_form(path, dist_path):
    import openpyxl
    wb, wd = openpyxl.load_workbook(path, data_only=True), openpyxl.load_workbook(dist_path, data_only=True)
    issues = []
    for sheet, ncol in (("Readings", 6), ("Claims", 6)):
        a, d = wb[sheet], wd[sheet]
        if a.max_row != d.max_row:
            issues.append(f"{sheet}: {a.max_row} rows, distributed {d.max_row}")
        for r in range(1, d.max_row + 1):
            for c in range(1, ncol + 1):
                if a.cell(r, c).value != d.cell(r, c).value:
                    issues.append(f"{sheet}!{a.cell(r, c).coordinate} edited")
    rd = pd.DataFrame(list(wb["Readings"].iter_rows(min_row=2, values_only=True)),
                      columns=[c.value for c in wb["Readings"][1]])
    cl = pd.DataFrame(list(wb["Claims"].iter_rows(min_row=2, values_only=True)),
                      columns=[c.value for c in wb["Claims"][1]])
    rd["cat"] = rd["Category"].map(lambda v: int(str(v).strip()[0]) if not blank(v) and str(v).strip()[:1] in "1234"
                                    else np.nan)
    miss = rd[rd.cat.isna()].Item.tolist()
    if miss:
        issues.append(f"{len(miss)} readings without a valid category (first: {miss[:5]})")
    no_conv = rd[(rd.cat == 2) & rd["Convention (if category 2)"].isna()].Item.tolist()
    no_chg = rd[(rd.cat == 3) & rd["Change (if category 3)"].isna()].Item.tolist()
    if no_conv:
        issues.append(f"{len(no_conv)} category-2 readings without a convention (first: {no_conv[:5]})")
    if no_chg:
        issues.append(f"{len(no_chg)} category-3 readings without a change (first: {no_chg[:5]})")
    cl["ans"] = cl[CLAIM_Q].map(lambda v: np.nan if blank(v) else str(v).strip().lower())
    bad = cl[~cl.ans.isin(["yes", "partly", "no"])].Item.tolist()
    if bad:
        issues.append(f"{len(bad)} claims without a yes / partly / no answer (first: {bad[:5]})")
    return rd, cl, issues


def share_line(name, k, n):
    lo, hi = cp(k, n)
    return f"{name}: {k}/{n} = {k / n:.3f} [CP {lo:.3f}, {hi:.3f}]" if n else f"{name}: 0/0"


def boot_diff(claims, rng):
    """Paper-cluster bootstrap of share(strict) - share(all) among audit-testable claims."""
    g = claims.groupby("pmid").indices
    keys = list(g)
    out = []
    for _ in range(B):
        s = claims.iloc[np.concatenate([g[keys[i]] for i in rng.integers(0, len(keys), len(keys))])]
        st = s[s.strict]
        if len(st):
            out.append(st.disc.mean() - s.disc.mean())
    return float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))


def fc2(T, cons, label, L, rng):
    C, k, n, ci, bci = e1(T, np.random.default_rng(SEED))
    R, _ = readings(T)
    r = R[["claim_id", "reading"]].merge(cons[["claim_id", "reading", "group"]], on=["claim_id", "reading"],
                                         how="left", validate="1:1")
    assert r.group.notna().all(), "testable reading without a consensus group"
    per = r.groupby("claim_id").group.agg(strict=lambda g: bool((g == "A").all()), anyC=lambda g: bool((g == "C").any()))
    C = C.merge(per, left_on="claim_id", right_index=True, how="left", validate="1:1")
    C["disc"] = C.disc.astype(bool)
    st, cc = C[C.strict], C[C.anyC]
    L.append(f"FC-2 {label}")
    L.append("  " + share_line("all audit-testable claims supported", int(C.disc.sum()), len(C)))
    L.append("  " + share_line("strict subset (all testable readings consensus A) supported", int(st.disc.sum()), len(st)))
    L.append("  " + share_line("claims with any consensus-C testable reading supported", int(cc.disc.sum()), len(cc)))
    L.append("  " + share_line("other claims (no C, some U) supported", int(C[~C.strict & ~C.anyC].disc.sum()),
                               int((~C.strict & ~C.anyC).sum())))
    if len(st):
        d = st.disc.mean() - C.disc.mean()
        lo, hi = boot_diff(C, rng)
        met = abs(d) <= MARGIN
        L.append(f"  difference strict - all = {d:+.3f} [paper-cluster bootstrap {lo:+.3f}, {hi:+.3f}]; "
                 f"|difference| <= {MARGIN:.2f}: {'MET' if met else 'NOT MET'}")
    drop = set(C.claim_id[C.anyC])
    T2 = T[~T.claim_id.isin(drop)]
    C2, k2, n2, ci2, b2 = e1(T2, np.random.default_rng(SEED))
    L.append(f"  sensitivity, {len(drop)} claims with a consensus-C testable reading removed and e-BH rerun: "
             f"{k2}/{n2} = {k2 / n2:.3f} [CP {ci2[0]:.3f}, {ci2[1]:.3f}; paper-cluster bootstrap {b2[0]:.3f}, {b2[1]:.3f}]")
    return C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--forms", default=str(FID / "returned"))
    ap.add_argument("--dist", default=str(FID / "distribution"))
    ap.add_argument("--adj", default=str(FID / "adjudication/ADJ_FC_decisions.csv"))
    ap.add_argument("--out", default=str(FID / "results"))
    ap.add_argument("--key", default=str(FID / "private/KEY_FC.json"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    key = json.load(open(a.key))
    forms, issues = {}, []
    for f, who in FORMS.items():
        got = sorted(glob.glob(str(Path(a.forms) / f"FORM_{f}*.xlsx")))
        assert len(got) == 1, f"expected one returned FORM_{f}*.xlsx in {a.forms}, found {got}"
        dist = sorted(glob.glob(str(Path(a.dist) / "*" / f"FORM_{f}.xlsx")))
        assert len(dist) == 1, dist
        rd, cl, iss = read_form(got[0], dist[0])
        forms[f] = (rd, cl)
        issues += [f"{f} ({who}): {i}" for i in iss]
    if issues:
        print("FORMS NOT READY:\n  " + "\n  ".join(issues))
        sys.exit(2)
    r1, r2 = forms["FC1"][0], forms["FC2"][0]
    m = r1[["Item", "cat", "Convention (if category 2)", "Change (if category 3)", "Note (optional)"]].merge(
        r2[["Item", "cat", "Convention (if category 2)", "Change (if category 3)", "Note (optional)"]],
        on="Item", suffixes=("_1", "_2"), validate="1:1")
    assert len(m) == len(key["readings"])
    m["claim_id"] = m.Item.map(lambda i: key["readings"][i][0])
    m["reading"] = m.Item.map(lambda i: key["readings"][i][1])
    m["g1"], m["g2"] = m.cat_1.map(GROUP), m.cat_2.map(GROUP)
    need = m[(m.g1 != m.g2) & ((m.g1 == "C") | (m.g2 == "C"))]
    adj = pd.read_csv(a.adj) if Path(a.adj).exists() else pd.DataFrame(columns=["item", "decision"])
    adj = dict(zip(adj["item"], adj["decision"].astype(str).str.strip().str.upper()))
    missing = [i for i in need.Item if adj.get(i) not in ("A", "C", "U")]
    if missing:
        claims = {json.loads(l)["claim_id"]: json.loads(l) for l in open(F3 / "lit/t_claims.jsonl")}
        render = pd.read_csv(FID / "private/RENDERS_all.tsv", sep="\t")
        render = dict(zip(render["item"], zip(render["render"], render["how"])))
        rows = []
        for _, x in need[need.Item.isin(missing)].iterrows():
            c = claims[x.claim_id]
            rows.append({"item": x.Item, "claim": c["claim"], "sentence_in_abstract": c["source_sentence"],
                         "reading": render[x.Item][0], "how_tested": render[x.Item][1],
                         "rater1_category": x.cat_1, "rater1_convention": x["Convention (if category 2)_1"],
                         "rater1_change": x["Change (if category 3)_1"], "rater1_note": x["Note (optional)_1"],
                         "rater2_category": x.cat_2, "rater2_convention": x["Convention (if category 2)_2"],
                         "rater2_change": x["Change (if category 3)_2"], "rater2_note": x["Note (optional)_2"],
                         "decision": ""})
        p = Path(a.adj).parent / "ADJ_FC_sheet.csv"
        p.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(p, index=False)
        print(f"ADJUDICATION NEEDED: {len(missing)} readings (category 3 against 1, 2 or 4). Sheet written to {p}; "
              f"decisions (A = keeps or convention, C = changes the claim, U = cannot judge) go to {a.adj}. "
              f"No endpoint computed.")
        sys.exit(3)
    m["group"] = np.where(m.g1 == m.g2, m.g1, np.where((m.g1 != "C") & (m.g2 != "C"), "A", m.Item.map(adj)))
    rng = np.random.default_rng(SEED)
    L = [f"Plan FC: fidelity of the audit readings (raters S.L. = FC1, F.Z. = FC2; adjudication X.L.). "
         f"{len(m)} readings of {m.claim_id.nunique()} claims; adjudicated {len(need)}."]
    # FC-1
    L.append("FC-1 per reading")
    for f, col in (("FC1", "cat_1"), ("FC2", "cat_2")):
        vc = m[col].value_counts().reindex([1, 2, 3, 4], fill_value=0)
        L.append(f"  {f} categories 1/2/3/4: " + " / ".join(f"{v} ({v / len(m):.3f})" for v in vc))
    ct = pd.crosstab(m.cat_1, m.cat_2).reindex(index=[1, 2, 3, 4], columns=[1, 2, 3, 4], fill_value=0)
    L.append("  cross-table (rows FC1, columns FC2):\n" + "\n".join("    " + l for l in ct.to_string().splitlines()))
    k4, k3 = kappa(m.cat_1, m.cat_2, [1, 2, 3, 4]), kappa(m.g1, m.g2, ["A", "C", "U"])
    b4 = kappa_boot(m, "cat_1", "cat_2", [1, 2, 3, 4], "claim_id", rng)
    b3 = kappa_boot(m, "g1", "g2", ["A", "C", "U"], "claim_id", rng)
    L.append(f"  Cohen's kappa, 4 categories {k4:.3f} [{b4[0]:.3f}, {b4[1]:.3f}]; groups A/C/U {k3:.3f} "
             f"[{b3[0]:.3f}, {b3[1]:.3f}] (cluster bootstrap over claims, {B})")
    gc = m.group.value_counts().reindex(["A", "C", "U"], fill_value=0)
    L.append("  consensus A / C / U: " + " / ".join(f"{v} ({v / len(m):.3f})" for v in gc))
    for f, col in (("FC1", "Change (if category 3)_1"), ("FC2", "Change (if category 3)_2")):
        vc = m.loc[m[f"cat_{f[-1]}"] == 3, col].value_counts()
        L.append(f"  {f} changes named: " + "; ".join(f"{k} {v}" for k, v in vc.items()))
    for f, col in (("FC1", "Convention (if category 2)_1"), ("FC2", "Convention (if category 2)_2")):
        vc = m.loc[m[f"cat_{f[-1]}"] == 2, col].value_counts()
        L.append(f"  {f} conventions named: " + "; ".join(f"{k} {v}" for k, v in vc.items()))
    per = m.groupby("claim_id").group.agg(allA=lambda g: bool((g == "A").all()), anyC=lambda g: bool((g == "C").any()),
                                          allC=lambda g: bool((g == "C").all()))
    L.append("FC-1 per claim (all readings, testable or not)")
    L.append(f"  every reading consensus A {int(per.allA.sum())}/{len(per)}; any reading consensus C "
             f"{int(per.anyC.sum())}/{len(per)}; every reading consensus C {int(per.allC.sum())}/{len(per)}")
    c1, c2 = forms["FC1"][1], forms["FC2"][1]
    cq = c1[["Item", "ans"]].merge(c2[["Item", "ans"]], on="Item", suffixes=("_1", "_2"), validate="1:1")
    for f in ("1", "2"):
        vc = cq[f"ans_{f}"].value_counts().reindex(["yes", "partly", "no"], fill_value=0)
        L.append(f"  FC{f} '{CLAIM_Q}' yes / partly / no: " + " / ".join(str(v) for v in vc))
    cq["one"] = 1
    kc = kappa(cq.ans_1, cq.ans_2, ["yes", "partly", "no"])
    bc = kappa_boot(cq.assign(cl=cq.Item), "ans_1", "ans_2", ["yes", "partly", "no"], "cl", rng)
    ctc = pd.crosstab(cq.ans_1, cq.ans_2).reindex(index=["yes", "partly", "no"], columns=["yes", "partly", "no"],
                                                   fill_value=0)
    L.append(f"  claim-level kappa {kc:.3f} [{bc[0]:.3f}, {bc[1]:.3f}]; cross-table (rows FC1):\n"
             + "\n".join("    " + l for l in ctc.to_string().splitlines()))
    # FC-2
    T0 = pd.read_csv(F3 / "results/audit/CONF_confirmed_tests.csv", dtype={"pmid": str})
    conf = {(str(p), c) for p, c in json.load(open(ROOT / "experiments/3_record_checks/consistency_checks/results/VAL_S_confirmed_missed.json"))}
    T1 = T0.copy()
    T1.loc[T1.apply(lambda r: (r.pmid, r.cohort) in conf, axis=1), "source"] = True
    cons = m[["claim_id", "reading", "group"]]
    Cp = fc2(T1, cons, "PRIMARY (corrected audit, VAL-S pairs as source)", L, rng)
    Cs = fc2(T0, cons, "SECONDARY (frozen audit)", L, rng)
    # FC-3
    rnd = [json.loads(l) for l in open(F3 / "lit/t_claims.jsonl")]
    rnd = [c["claim_id"] for c in rnd if c["set"] == "L_random"]
    assert len(rnd) == 20
    out_any = [c for c in rnd if per.loc[c, "anyC"]]
    out_all = [c for c in rnd if per.loc[c, "allC"]]
    L.append("FC-3 testable as written in the random sample (prespecified 20/637)")
    L.append("  " + share_line(f"primary, {len(out_any)} claims with any consensus-C reading moved out", 20 - len(out_any), N_RANDOM))
    L.append("  " + share_line(f"lenient, {len(out_all)} claims with every reading consensus C moved out", 20 - len(out_all), N_RANDOM))
    (out / "FC_summary.txt").write_text("\n".join(L) + "\n")
    m.to_csv(out / "FC_readings.csv", index=False)
    per.join(Cp.set_index("claim_id")[["disc", "strict"]].rename(columns={"disc": "disc_corrected",
                                                                           "strict": "strict_corrected"}), how="left") \
       .join(Cs.set_index("claim_id")[["disc"]].rename(columns={"disc": "disc_frozen"}), how="left") \
       .to_csv(out / "FC_claims.csv")
    print("\n".join(L))


if __name__ == "__main__":
    main()
