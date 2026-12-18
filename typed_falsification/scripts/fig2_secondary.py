#!/usr/bin/env python3
"""Fig 2 secondary / descriptive aggregates (run AFTER analyze_fig2.py; aggregates only, no data rows).
 1 primary endpoints: sensitivity-cluster CIs, McNemar, e-scale
 2 typing errors by bench x family (per unit and per distinct input)
 3 E2 F1 (confounding family): adjustment-set size by wording, power / Type-I by typing verdict  [pre-registered secondary]
 4 run-to-run nondeterminism: share of distinct inputs whose units got >1 distinct compiled spec
writes results/fig2_secondary.txt
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
out = []
P = lambda *a: out.append(" ".join(str(x) for x in a))  # noqa: E731

E = pd.read_csv(ROOT / "results/fig2_endpoints.csv")
prim = E[E.endpoint.str.match(r"P[12]")]
P("== 1 primary endpoints, both scales, sensitivity clusters")
with pd.option_context("display.width", 250, "display.max_columns", 30):
    P(prim[["model", "arm", "scale", "endpoint", "n", "rate", "ci_lo", "ci_hi", "popper", "oracle", "diff_vs_popper", "diff_lo",
            "diff_hi", "diff_lo_sens", "diff_hi_sens", "mcnemar_p"]].round(3).to_string(index=False))
    P(E[E.endpoint.str.startswith("E1")][["model", "arm", "scale", "n", "rate", "ci_lo", "ci_hi", "popper", "oracle",
                                          "diff_vs_popper", "diff_lo", "diff_hi"]].round(3).to_string(index=False))

U = pd.DataFrame([json.loads(l) for l in open(ROOT / "units/units.jsonl")])
U["input"] = U.claim + "||" + U.dict_id
P("\n== 2 typing errors (units / distinct inputs) by bench x family x error")
for exp in ("A1_q38", "A2_q38", "A1_w30", "A2_w30"):
    T = pd.read_csv(ROOT / f"results/typing_{exp}.csv").merge(U[["unit_id", "family", "input", "truth"]], on="unit_id")
    bad = T[~T.verdict.isin(["exact", "adjust_superset", "untypable_correct"])]
    g = bad.groupby(["bench", "family", "verdict", "error"], dropna=False).agg(units=("unit_id", "size"), inputs=("input", "nunique"))
    P(f"-- {exp}: wrong units {len(bad)} / {len(T)}; adjust_superset units {int((T.verdict == 'adjust_superset').sum())}")
    P(g.to_string())

P("\n== 3 E2 F1 (confounding family, independent_association): adjustment-set size and decisions by verdict")
for exp in ("A1_q38", "A2_q38", "A1_w30", "A2_w30"):
    X = pd.read_csv(ROOT / f"results/exec_{exp}.csv").merge(pd.read_csv(ROOT / f"results/typing_{exp}.csv")[["unit_id", "verdict"]], on="unit_id")
    X = X[(X.bench == "E2") & (X.family == "F1") & X.primary.fillna(True).astype(bool)]
    size = []
    for uid in X.unit_id:
        r = json.load(open(ROOT / "runs" / exp / f"{uid}.json"))
        rec = r.get("record") or {}
        size.append(len(rec.get("adjust") or []))
    X = X.assign(adj_size=size)
    P(f"-- {exp}")
    P(X.groupby(["wording", "truth"]).adj_size.describe()[["count", "min", "50%", "max"]].to_string())
    P(X.groupby(["truth", "verdict"]).agg(n=("reject", "size"), reject=("reject", "mean")).round(3).to_string())

P("\n== 4 nondeterminism: distinct inputs whose units got >1 distinct compiled spec (status ok)")
for exp in ("A1_q38", "A2_q38", "A1_w30", "A2_w30"):
    keys = []
    for u in U.itertuples():
        r = json.load(open(ROOT / "runs" / exp / f"{u.unit_id}.json"))
        keys.append(r.get("spec_key") or r["status"])
    K = U.assign(k=keys).groupby("input").k.nunique()
    P(f"{exp}: {int((K > 1).sum())} / {len(K)} inputs with >1 distinct record")

txt = "\n".join(out)
(ROOT / "results/fig2_secondary.txt").write_text(txt + "\n")
print(txt)
