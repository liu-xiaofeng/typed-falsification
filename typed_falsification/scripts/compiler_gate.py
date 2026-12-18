#!/usr/bin/env python3
"""Fig 2 compiler gate (no LLM). Pre-specified in PLAN_Fig2_typed_20261114.md section 6.
  G1  gold records -> compiler -> executor reproduce the existing oracle p-values on every E2 / E3 / E3b dataset
      (results/e2_gate.csv, e3_gate.csv, e3b_gate.csv of experiments/1_sequential_agent/imaging_test_beds): max |log10 p diff| < 1e-8, decisions
      at alpha 0.10 identical.
  G2  E3 and E3b gold give the same decision on all 144 paired units (src_tpl x seed).
  G3  E1 gold (and every listed alternative) compiles and runs on every permutation table; Type-I at 0.10 reported
      (permutation nulls: any valid test is near nominal).
  G4  equivalent records compile to the same test: complement modifiers / group exposures (male + 'outside' ==
      female + 'inside'; male + 'better' == female + 'worse'), A2 records built from the gold signs == A1 gold.
Aggregates only. writes results/compiler_gate.csv (unit_id, p-values) and results/compiler_gate.json (verdict).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
G = ROOT.parent / "experiments/1_sequential_agent/imaging_test_beds"
sys.path.insert(0, str(ROOT / "scripts"))
from typed_core import compile_record, dictionary_columns, execute, load_dataset, spec_key  # noqa: E402

ALPHA = 0.10
COMP = {"amyloid_positive": "amyloid_negative", "apoe4_carrier": "apoe4_noncarrier", "female": "male",
        "age_at_least": "age_below"}


def to_A2(rec, spec):
    """A2 record with the coefficient signs the gold spec implies (tests the A2 path of the compiler)."""
    r = json.loads(json.dumps(rec))
    word = lambda s: "positive" if s > 0 else "negative"  # noqa: E731
    r["outcome"].pop("direction", None)
    if r["type"] == "comparison":
        order = [0, 1] if r["stronger"] == 0 else [1, 0]
        for i, k in enumerate(order):
            r["exposures"][k].pop("direction", None)
            r["exposures"][k]["coefficient_sign"] = word(spec["s"][i])
    else:
        e = r["exposure"]
        e.pop("direction", None)
        s = spec["s"][0]
        if "group" in e and e["group"].get("subgroup") in COMP.values():
            s = -s     # spec sign is on the canonical (positive) group
        if "group" in e and e["group"].get("level") in ("Male", "AV45"):
            s = -s
        e["coefficient_sign"] = word(s)
    return r


def main():
    U = [json.loads(l) for l in open(ROOT / "units/units.jsonl")]
    ref = {}
    for b, f in (("E2", "e2_gate.csv"), ("E3", "e3_gate.csv"), ("E3b", "e3b_gate.csv")):
        g = pd.read_csv(G / "results" / f)
        for r in g.itertuples():
            ref[(b, r.tpl_id, int(r.seed))] = float(r.p_oracle)
    cache, rows, g4 = {}, [], []
    for u in U:
        if u["dataset"] not in cache:
            cache = {u["dataset"]: load_dataset(G / u["dataset"])}
        df = cache[u["dataset"]]
        cols = dictionary_columns(G / u["dataset"])
        spec = compile_record(u["gold"][0], "A1", cols)
        res = execute(spec, df)
        row = dict(unit_id=u["unit_id"], bench=u["bench"], tpl_id=u["tpl_id"], seed=u.get("seed"), src_tpl=u.get("src_tpl"),
                   family=u["family"], truth=u["truth"], type=u["gold"][0]["type"], p_gold=res["p"], n=res["n"])
        if u["bench"] != "E1":
            row["p_oracle"] = ref[(u["bench"], u["tpl_id"], int(u["seed"]))]
        for k, alt in enumerate(u["gold"][1:], 1):
            row[f"p_alt{k}"] = execute(compile_record(alt, "A1", cols), df)["p"]
        # G4: A2 path and complement equivalences
        a2 = compile_record(to_A2(u["gold"][0], spec), "A2", cols)
        g4.append(dict(unit_id=u["unit_id"], check="A2 record == A1 gold", ok=spec_key(a2) == spec_key(spec)))
        r0 = u["gold"][0]
        if r0["type"] == "modification":
            alt = json.loads(json.dumps(r0))
            n = alt["modifier"]["subgroup"]
            alt["modifier"]["subgroup"] = COMP[n]
            alt["stronger_in"] = "outside" if r0["stronger_in"] == "inside" else "inside"
            p2 = execute(compile_record(alt, "A1", cols), df)["p"]
            g4.append(dict(unit_id=u["unit_id"], check="complement modifier", ok=abs(np.log10(p2) - np.log10(res["p"])) < 1e-8))
        if r0["type"] == "association" and "group" in r0["exposure"] and r0["exposure"]["group"].get("subgroup") in COMP:
            alt = json.loads(json.dumps(r0))
            alt["exposure"]["group"]["subgroup"] = COMP[alt["exposure"]["group"]["subgroup"]]
            alt["outcome"]["direction"] = "better" if r0["outcome"]["direction"] == "worse" else "worse"
            p2 = execute(compile_record(alt, "A1", cols), df)["p"]
            g4.append(dict(unit_id=u["unit_id"], check="complement group exposure", ok=abs(np.log10(p2) - np.log10(res["p"])) < 1e-8))
        y = r0["outcome"]
        if "level" in y and len(y.get("versus", [])) == 1:
            alt = json.loads(json.dumps(r0))
            alt["outcome"]["level"], alt["outcome"]["versus"] = y["versus"][0], [y["level"]]
            alt["exposure"]["direction"] = "lower" if r0["exposure"]["direction"] == "higher" else "higher"
            p2 = execute(compile_record(alt, "A1", cols), df)["p"]
            g4.append(dict(unit_id=u["unit_id"], check="two-level outcome swapped", ok=abs(np.log10(p2) - np.log10(res["p"])) < 1e-6
                           and spec_key(compile_record(alt, "A1", cols)) == spec_key(spec)))
        rows.append(row)
    R = pd.DataFrame(rows)
    R.to_csv(ROOT / "results/compiler_gate.csv", index=False)
    out = {}
    # G1
    o = R[R.bench != "E1"].copy()
    o["dlog"] = (np.log10(o.p_gold) - np.log10(o.p_oracle)).abs()
    o["dec_mismatch"] = (o.p_gold < ALPHA) != (o.p_oracle < ALPHA)
    g1 = {b: dict(n=int(len(g)), max_abs_dlog10p=float(g.dlog.max()), decision_mismatches=int(g.dec_mismatch.sum()))
          for b, g in o.groupby("bench")}
    out["G1"] = dict(by_bench=g1, PASS=bool((o.dlog.max() < 1e-8) and (o.dec_mismatch.sum() == 0)))
    # G2
    e3 = R[R.bench == "E3"].set_index(["tpl_id", "seed"]).p_gold
    e3b = R[R.bench == "E3b"]
    same = [(p < ALPHA) == (e3.loc[(s, sd)] < ALPHA) for p, s, sd in zip(e3b.p_gold, e3b.src_tpl, e3b.seed)]
    out["G2"] = dict(n_pairs=len(same), identical=int(sum(same)), PASS=bool(all(same) and len(same) == 144))
    # G3
    e1 = R[R.bench == "E1"]
    alts = [c for c in R.columns if c.startswith("p_alt")]
    out["G3"] = dict(n=int(len(e1)), errors=0, typeI_at_0_10=round(float((e1.p_gold < ALPHA).mean()), 3),
                     n_alternatives_run=int(e1[alts].notna().sum().sum()) if alts else 0,
                     by_type={t: round(float((g.p_gold < ALPHA).mean()), 3) for t, g in e1.groupby("type")}, PASS=True)
    # G4
    D = pd.DataFrame(g4)
    out["G4"] = dict(checks={c: f"{int(g.ok.sum())}/{len(g)}" for c, g in D.groupby("check")}, PASS=bool(D.ok.all()))
    out["GATE"] = "PASS" if all(out[k]["PASS"] for k in ("G1", "G2", "G3", "G4")) else "FAIL"
    # decision rates on the benchmarks with the gold test (= the oracle on the same data)
    rates = R[R.bench != "E1"].assign(rej=lambda d: d.p_gold < ALPHA).groupby(["bench", "family", "truth"]).rej.agg(["mean", "size"])
    out["gold_rejection_rates"] = {f"{b}|{f}|{t}": dict(rate=round(float(r["mean"]), 3), n=int(r["size"])) for (b, f, t), r in rates.iterrows()}
    json.dump(out, open(ROOT / "results/compiler_gate.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
