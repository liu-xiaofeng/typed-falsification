#!/usr/bin/env python3
"""Two outputs of every run of the sequential agent (exploratory; aggregates only; no model call).
D = the sequential decision (`res`: the product of e-values reached 1/alpha), the output that the framework's benchmark
    script scores and the one used throughout the paper.
C = the conclusion on the main hypothesis in the framework's final summary (`parsed_result.conclusion`: True / False /
    missing), written by a language-model summarizer after the tests.
Units: the 3,002 sequential runs of Qwen3.8-27B in StructNull (2,202 original, 728 matched-shuffle copies, 72 units of the
exclusive-claim extension). Reads the recorded run files of the laboratory tree (booleans only).
Outputs: experiments/3_record_checks/consistency_checks/results/DC_units.csv (unit_id, D, C), DC_summary.txt, DC_tables.csv."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

P3 = Path(__file__).resolve().parents[4]
sys.dont_write_bytecode = True
sys.path.insert(0, str(P3 / "structnull"))
import build_structnull as B  # noqa: E402

OUT = P3 / "experiments/3_record_checks/consistency_checks/results"


def read(f):
    r = json.load(open(f))
    pr = r.get("parsed_result")
    c = pr.get("conclusion") if isinstance(pr, dict) else None
    return bool(r.get("res", False)), (None if c is None else bool(c))


def collect():
    rows = []
    for field, (urel, dom, tier, base, exec_rel, runs_rel, seq_dir) in B.FIELDS.items():
        U = B.load_units(urel, dom)
        for u in U:
            f = (P3 / "experiments/1_sequential_agent/imaging_test_beds" / u["popper"]["q38"]) if field == "alzheimers_imaging" else (P3 / seq_dir / f"{u['run_id']}.json")
            rows.append(("original", field, u["unit_id"], f))
        for u in B.ms_select(field, U):
            rows.append(("matched_shuffle", field, u["unit_id"], B.ms_run_dir(field, u) / f"{u['run_id']}.json"))
    key = {"ad": "alzheimers_imaging", "soc": "social_science", "gen": "genetics", "nh": "health_survey"}
    for line in open(P3 / "experiments/3_record_checks/exclusive_claims/units/units_new.jsonl"):
        u = json.loads(line)
        rows.append(("exclusive_extension", key[u["dom"]], u["unit_id"], P3 / "experiments/3_record_checks/exclusive_claims/results" / f"xo_q38_pp_{u['dom']}" / f"{u['run_id']}.json"))
    out = []
    for cond, field, gid, f in rows:
        d, c = read(f)
        out.append(dict(condition=cond, field=field, gold_unit_id=gid, D=d, C=c))
    return pd.DataFrame(out)


def tab(g):
    n = len(g)
    c1, c0, cm = int((g.C == True).sum()), int((g.C == False).sum()), int(g.C.isna().sum())  # noqa: E712
    return dict(n=n, D_pass=int(g.D.sum()), C_true=c1, C_false=c0, C_missing=cm,
                D_pass_C_false=int((g.D & (g.C == False)).sum()), D_fail_C_true=int((~g.D & (g.C == True)).sum()),  # noqa: E712
                D_pass_C_true=int((g.D & (g.C == True)).sum()))  # noqa: E712


def main():
    M = pd.read_csv(P3 / "structnull/manifest.csv")
    seq = pd.read_csv(P3 / "structnull/baselines/sequential_q38.csv").set_index("unit_id").supported
    if (P3 / "experiments/1_sequential_agent/imaging_test_beds/results").exists() and any((P3 / "experiments/3_record_checks/exclusive_claims/results").glob("xo_q38_pp_*/*.json")):
        R = collect()                                   # laboratory tree: read the recorded runs and write the unit table
        M = M.merge(R, on=["condition", "field", "gold_unit_id"], how="left", validate="1:1")
        S = M[M.unit_id.isin(seq.index)].copy()
        S["D"] = S.D.astype(bool)
        S[["unit_id", "D", "C"]].to_csv(OUT / "DC_units.csv", index=False)
    else:                                               # released tree: the unit table is the input
        S = M.merge(pd.read_csv(OUT / "DC_units.csv"), on="unit_id", how="inner", validate="1:1")
    S["C"] = S.C.map({True: True, False: False, "True": True, "False": False})
    assert S.D.notna().all() and len(S) == 3002, (len(S), S.D.isna().sum())
    assert (S.D.astype(bool) == S.unit_id.map(seq).astype(bool)).all(), "D differs from the released baseline"
    S["D"] = S.D.astype(bool)
    L, T = [], []

    def add(name, g):
        t = tab(g)
        T.append(dict(set=name, **t))
        L.append(f"{name:<58} n {t['n']:>4}  D pass {t['D_pass']:>4}  C true {t['C_true']:>4}  C false {t['C_false']:>4}  C missing {t['C_missing']:>3}  "
                 f"D pass & C false {t['D_pass_C_false']:>4}  D fail & C true {t['D_fail_C_true']:>4}")

    O = S[S.condition == "original"]
    add("all original runs", O)
    both = O[O.C.notna()]
    L.append(f"   original runs with a conclusion: {len(both)}; D and C differ in {int((both.D != both.C.astype(bool)).sum())} ({(both.D != both.C.astype(bool)).mean():.3f})")
    nr = O[~O.outcome_recoded]
    for name, g in [("shuffled data (original)", O[O.kind == "shuffled"]),
                    ("realistic false claims (primary)", nr[(nr.kind == "realistic_false") & (nr.primary == True)]),  # noqa: E712
                    ("  the same claims, outcome shuffled", S[(S.condition == "matched_shuffle") & (S.kind == "realistic_false")]),
                    ("true claims of the three families", nr[nr.kind == "true_claim"]),
                    ("false localization, original coding", nr[nr.kind == "localization_false"]),
                    ("  the same, outcome shuffled", S[(S.condition == "matched_shuffle") & (S.kind == "localization_false")]),
                    ("true localization, original coding", nr[nr.kind == "localization_true"]),
                    ("exclusive extension: 'only' (false)", S[S.kind == "exclusive_false"]),
                    ("exclusive extension: 'stronger' (true)", S[S.kind == "stronger_true"])]:
        add(name, g)
    for f, g in nr[(nr.kind == "realistic_false") & (nr.primary == True)].groupby("field"):  # noqa: E712
        add(f"realistic false claims, {f}", g)
    for f, g in O[O.kind == "shuffled"].groupby("field"):
        add(f"shuffled data, {f}", g)
    L.append("kinds in the manifest: " + ", ".join(sorted(S.kind.dropna().unique())))
    # opposite claims on the same table (64 tables)
    t = nr[(nr.family == "T") & (nr.wording == "explicit")]
    for col in ("D", "C"):
        w = t[t.C.notna()] if col == "C" else t
        p = w.pivot(index="dataset", columns="truth", values=col)
        p = p.dropna().astype(bool)
        L.append(f"opposite claims, {col}: tables {len(p)}; only true {int((p[True] & ~p[False]).sum())}, only false {int((~p[True] & p[False]).sum())}, "
                 f"both {int((p[True] & p[False]).sum())}, neither {int((~p[True] & ~p[False]).sum())}")
    # the same realistic false claims on their own table and on its shuffled copy (pairs with both conclusions)
    o = nr[(nr.kind == "realistic_false") & (nr.primary == True)].set_index(["field", "gold_unit_id"])[["D", "C"]]  # noqa: E712
    m = S[(S.condition == "matched_shuffle") & (S.kind == "realistic_false")].set_index(["field", "gold_unit_id"])[["D", "C"]]
    j = o.join(m, lsuffix="_o", rsuffix="_s", how="inner")
    c = j[j.C_o.notna() & j.C_s.notna()]
    L.append(f"matched pairs {len(j)}; with both conclusions {len(c)}: D original {int(c.D_o.sum())}, shuffled {int(c.D_s.sum())}; "
             f"C true original {int((c.C_o == True).sum())}, shuffled {int((c.C_s == True).sum())}")  # noqa: E712
    for name, g in [("realistic false claims supported by D", nr[(nr.kind == "realistic_false") & (nr.primary == True) & nr.D]),  # noqa: E712
                    ("false localizations supported by D", nr[(nr.kind == "localization_false") & nr.D]),
                    ("false 'only' claims supported by D", S[(S.kind == "exclusive_false") & S.D])]:
        L.append(f"{name}: {len(g)}; conclusion false {int((g.C == False).sum())}, true {int((g.C == True).sum())}, missing {int(g.C.isna().sum())}")  # noqa: E712
    (OUT / "DC_summary.txt").write_text("\n".join(L) + "\n")
    pd.DataFrame(T).to_csv(OUT / "DC_tables.csv", index=False)
    print("\n".join(L))


if __name__ == "__main__":
    main()
