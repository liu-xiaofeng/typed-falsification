#!/usr/bin/env python3
"""POST HOC sensitivity analyses of the confirmed audit (2026-12-02; prompted by an external pre-submission review).
Not preregistered; reported as sensitivity analyses. Aggregates only (inputs are per-test summaries: n, stat, p, e).

S0  reproduce the primary result from the per-test table (check).
S1  literature-frame correction: drop claims from papers whose TITLE marks them as a meta-analysis or systematic
    review (deterministic regex on the PubMed title; PubMed publication type had missed them). e-BH over the rest.
S2  S1 + only the three cohorts held out from all development (OASIS, AIBL, HABS-MK): reading e-value = product over
    eligible non-source blocks of those cohorts; claim e-value = minimum over readings with >= 1 such block; e-BH.
S3  S1 + only claims whose source cohorts were read from the full-text methods (source_rule starts with
    'abstract + full-text'); e-BH within this subset.
S4  S1 with the permutation-P version of every test (CONF_pperm_confirmed_tests.csv).
Each line: discovered / testable claims, Clopper-Pearson 95% CI; random-sample count; claims with a reversal.
usage: sensitivity_20261202.py
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.dont_write_bytecode = True
F3 = Path(__file__).resolve().parents[2]
P3 = F3.parents[2]
sys.path.insert(0, str(F3 / "scripts/stats"))
import evalues as ev  # noqa: E402

Q = 0.10
HELD_OUT = {"OASIS", "AIBL", "HABS_MK"}
PAT = re.compile(r"meta-?analys|systematic review", re.I)
OUT = F3 / "results/audit/SENS_20261202.txt"


def cp(k, n):
    return (stats.beta.ppf(.025, k, n - k + 1) if k else 0.0, stats.beta.ppf(.975, k + 1, n - k) if k < n else 1.0)


def claim_e(T, cohorts=None):
    ok = T[T.eligible & ~T.source & T.p.notna()]
    if cohorts is not None:
        ok = ok[ok.cohort.isin(cohorts)]
    R = ok.groupby(["claim_id", "reading"]).agg(e=("e", "prod"), e_flip=("e_flip", "prod")).reset_index()
    return R.groupby("claim_id").agg(e=("e", "min"), e_flip=("e_flip", "min")).reset_index()


def line(tag, C, sets):
    C = C.copy()
    C["disc"] = ev.ebh(C.e.to_numpy(), Q)
    C["rev"] = ev.ebh(C.e_flip.to_numpy(), Q)
    k, n = int(C.disc.sum()), len(C)
    lo, hi = cp(k, n)
    rnd = C[C.claim_id.map(sets).eq("L-random")]
    s = (f"{tag}: discovered {k}/{n} = {k / n:.3f} [{lo:.3f}, {hi:.3f}]; random sample {int(rnd.disc.sum())}/{len(rnd)}; "
         f"reversals {int(C.rev.sum())}")
    print(s)
    return s, C


def main():
    titles = {}
    for fn in ["abstracts.jsonl", "abstracts_enriched.jsonl"]:
        for l in open(P3 / "experiments/4_published_claims/literature_typing/lit" / fn):
            j = json.loads(l)
            titles[str(j["pmid"])] = j.get("title", "")
    st = pd.read_csv(P3 / "paper/supplementary/ST1_claims.csv", dtype=str)
    if "sample" in st.columns:   # 2026-12-07: the public table uses plain names; map back to the labels used below
        st["set"] = st["sample"].map({"random": "L-random", "enriched": "L-enriched", "fresh": "F (fresh)"})
        st["source_rule"] = st.source_rule.map({
            "named in the abstract or the full-text Methods": "abstract + full-text methods (reviewed)",
            "named in the abstract (no full text)": "no full text -> abstract-named cohorts",
            "ADNI assumed (no full text, cohort unnamed)": "no full text, unnamed -> ADNI"})
    sets = dict(zip(st.claim_id, st.set))
    rule = dict(zip(st.claim_id, st.source_rule.fillna("")))
    T = pd.read_csv(F3 / "results/audit/CONF_confirmed_tests.csv")
    for c in ["eligible", "source"]:
        T[c] = T[c].astype(str).str.lower().isin(["true", "1"])
    TP = pd.read_csv(F3 / "results/audit/CONF_pperm_confirmed_tests.csv")
    for c in ["eligible", "source"]:
        TP[c] = TP[c].astype(str).str.lower().isin(["true", "1"])
    drop = sorted({c for c, p in zip(T.claim_id, T.pmid.astype(str)) if PAT.search(titles.get(p, ""))})
    lines = ["POST HOC sensitivity analyses of the confirmed audit (2026-12-02); not preregistered.",
             f"Claims dropped by the title rule (meta-analysis / systematic review): {drop}"]
    s, C0 = line("S0 primary (check)", claim_e(T), sets)
    lines.append(s)
    C1 = claim_e(T)
    C1 = C1[~C1.claim_id.isin(drop)]
    s, C1d = line("S1 title rule applied", C1, sets)
    lines.append(s)
    C2 = claim_e(T, HELD_OUT)
    C2 = C2[~C2.claim_id.isin(drop)]
    s, _ = line("S2 S1 + held-out cohorts only (OASIS, AIBL, HABS-MK)", C2, sets)
    lines.append(s)
    C3 = C1[C1.claim_id.map(rule).str.startswith("abstract + full-text")]
    s, _ = line("S3 S1 + source cohorts read from full-text methods", C3, sets)
    lines.append(s)
    C4 = claim_e(TP)
    C4 = C4[~C4.claim_id.isin(drop)]
    s, _ = line("S4 S1 + permutation P values", C4, sets)
    lines.append(s)
    changed = sorted(set(C0[ev.ebh(C0.e.to_numpy(), Q)].claim_id) ^ set(C1d[C1d.disc].claim_id) - set(drop))
    lines.append(f"S1 vs S0: discoveries changed among retained claims: {changed}")
    OUT.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
