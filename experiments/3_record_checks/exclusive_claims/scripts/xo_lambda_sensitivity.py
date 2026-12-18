#!/usr/bin/env python3
"""XO: sensitivity of the exclusive test to its bound (exploratory; no model call; aggregates only).
The exclusive claim type requires the slope outside the group to lie within LAMBDA times the slope inside it; the system
constant is LAMBDA = 1/3. Here LAMBDA takes the values 1/5, 1/4, 1/3 and 2/5 (all below 1/2, the ratio in the new worlds,
so no truth label changes). The frozen cores and results are not modified: the constant is set on the loaded copy of each
field's core at run time.
  1  reference exclusive test on the 'only' claims: new data (F3u, false, 36), group-alone data (F3t, true, 36),
     equal-association data (F3a-e, false, 64)
  2  typed falsification with the five-type prompt: its saved records (typed/runs/A1x_q38_new, A1x_q38_all) re-executed on
     the same units with the rules of xo_execute.py (no record or not estimable -> not supported; support = P < 0.10)
  3  the 36 pairs of the new data (same dataset): 'stronger' supported and 'only' not ('stronger' does not depend on LAMBDA)
  4  validity gate (--gate): rejection rate of the exclusive test on N fresh datasets per world, generated in memory with the
     seeds of xo_gate.py (1001 ...), never written
At LAMBDA = 1/3 every count must equal the recorded result (asserted).
Outputs experiments/3_record_checks/exclusive_claims/results/XO_lambda_sensitivity.csv and .txt.
usage: xo_lambda_sensitivity.py [--gate] [--n 200]
"""
import argparse
import json
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import xo_core as X  # noqa: E402

ALPHA = 0.10
LAMS = [Fraction(1, 5), Fraction(1, 4), Fraction(1, 3), Fraction(2, 5)]
MAIN = Fraction(1, 3)
FNAME = {"ad": "Alzheimer's imaging", "soc": "social science", "gen": "genetics", "nh": "health survey"}
CLS = {"F3u": "new data: both groups, twice as strong in the group ('only' false)",
       "F3t": "group-alone data ('only' true)", "F3a-e": "equal-association data ('only' false)"}


def cls_of(w):
    return "F3u" if w.startswith("F3u") else "F3t" if w.startswith("F3t") else "F3a-e"


def set_lambda(lam):
    for dom in X.FIELDS:
        X.core(dom).LAMBDA = float(lam)


def jl(p):
    return [json.loads(l) for l in open(p)]


def run_units(lam, only, runs):
    """reference and typed (five types) decisions on the 'only' units at one LAMBDA -> DataFrame (unit, dom, cls, ref, typed)"""
    set_lambda(lam)
    rows, cache = [], {}
    for u in sorted(only, key=lambda z: z["ds_dir"]):
        c = X.core(u["dom"])
        d = Path(u["ds_dir"])
        if u["ds_dir"] not in cache:
            cache = {u["ds_dir"]: (c.load_dataset(d), c.dictionary_columns(d))}
        df, cols = cache[u["ds_dir"]]
        ref = bool(c.execute(c.compile_record(u["gold"][0], "A1", cols), df)["p"] < ALPHA)
        r = runs[u["unit_id"]]
        typ, st, rt = False, r["status"], (r["record"] or {}).get("type") if isinstance(r["record"], dict) else None
        if st == "ok":
            try:
                typ = bool(c.execute(c.compile_record(r["record"], "A1", cols), df)["p"] < ALPHA)
            except c.NotEstimable:
                st = "not_estimable"
        rows.append(dict(unit_id=u["unit_id"], dom=u["dom"], cls=cls_of(u["world"]), ds_dir=u["ds_dir"], ref=ref, typed=typ, status=st, rtype=rt))
    return pd.DataFrame(rows)


def gate(n):
    import xo_worlds as XW
    F3 = jl(X.XO / "units/units_f3_existing.jsonl")
    out = []
    for dom in X.FIELDS:
        c = X.core(dom)
        W, G, cols = XW.worlds(dom), XW.Gen(dom), None
        for name, w in sorted(W.items()):
            src = w.get("src_world", name)
            us = [u for u in F3 if u["dom"] == dom and u["world"] == src and u["claim_kind"] in ("only", "stronger")]
            u = sorted(us, key=lambda z: (z["claim_kind"] != "only", z["unit_id"]))[0]
            if cols is None:
                cols = c.dictionary_columns(Path(u["ds_dir"]))
            mod = u["gold_A1"][0]
            s_exc = c.compile_record(dict(type="exclusive", exposure=mod["exposure"], outcome=mod["outcome"], group=mod["modifier"]), "A1", cols)
            rej = {lam: 0 for lam in LAMS}
            for k in range(n):
                df = G.make(w, 1001 + k)
                for lam in LAMS:
                    c.LAMBDA = float(lam)
                    rej[lam] += bool(c.execute(s_exc, df)["p"] < ALPHA)
            for lam in LAMS:
                out.append(dict(field=dom, world=name, cls=cls_of(name), lam=str(lam), n=n, rate=rej[lam] / n))
            print(dom, name, "gate done", flush=True)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    new, f3 = jl(X.XO / "units/units_new.jsonl"), jl(X.XO / "units/units_f3_existing.jsonl")
    only = [u for u in new + f3 if u["claim_kind"] == "only"]
    runs = {}
    for u in only:
        exp = "A1x_q38_new" if cls_of(u["world"]) == "F3u" else "A1x_q38_all"
        runs[u["unit_id"]] = json.load(open(X.XO / "typed/runs" / exp / f"{u['unit_id']}.json"))
    REF = pd.read_csv(X.XO / "results/XO_reference.csv").set_index("unit_id")
    EXN = pd.read_csv(X.XO / "typed/results/exec_A1x_q38_new.csv").set_index("unit_id")
    EXA = pd.read_csv(X.XO / "typed/results/exec_A1x_q38_all.csv").set_index("unit_id")
    strong = {u["ds_dir"]: u["unit_id"] for u in new if u["claim_kind"] == "stronger"}
    rows, L = [], ["XO: sensitivity of the exclusive test to its bound LAMBDA (exploratory; aggregates only; main value 1/3)",
                   f"'only' units: {len(only)} (new data 36, group-alone data 36, equal-association data 64); support = P < {ALPHA}", ""]
    for lam in LAMS:
        D = run_units(lam, only, runs)
        if lam == MAIN:      # the recorded results must be reproduced exactly
            assert (D.set_index("unit_id").ref == REF.loc[D.unit_id, "ref"].astype(bool).values).all(), "reference differs from XO_reference.csv"
            rec = pd.concat([EXN.reject, EXA.reject]).astype(bool)
            assert (D.set_index("unit_id").typed == rec.loc[D.unit_id].values).all(), "typed differs from the recorded execution"
        L.append(f"LAMBDA = {lam}")
        for arm, lab in (("ref", "exclusive reference test"), ("typed", "typed falsification, five types")):
            for cl in ("F3u", "F3t", "F3a-e"):
                g = D[D.cls == cl]
                byf = {f: f"{int(g[g.dom == f][arm].sum())}/{int((g.dom == f).sum())}" for f in X.FIELDS}
                rows.append(dict(section="units", lam=str(lam), arm=arm, cls=cl, field="all", k=int(g[arm].sum()), n=len(g)))
                rows += [dict(section="units", lam=str(lam), arm=arm, cls=cl, field=f, k=int(g[g.dom == f][arm].sum()), n=int((g.dom == f).sum())) for f in X.FIELDS]
                L.append(f"  {lab:<34} {CLS[cl]:<70} {int(g[arm].sum()):>2}/{len(g)}   by field " + ", ".join(f"{FNAME[f]} {v}" for f, v in byf.items()))
        # pairs on the new data: 'stronger' supported and 'only' not
        g = D[D.cls == "F3u"]
        sid = g.ds_dir.map(strong)
        for arm, sdec, lab in (("ref", REF.loc[sid.values, "ref"].astype(bool).values, "reference tests"),
                               ("typed", EXN.loc[sid.values, "reject"].astype(bool).values, "typed falsification, five types")):
            right = sdec & ~g[arm].values
            byf = {f: f"{int(right[(g.dom == f).values].sum())}/{int((g.dom == f).sum())}" for f in X.FIELDS}
            rows.append(dict(section="pairs", lam=str(lam), arm=arm, cls="F3u", field="all", k=int(right.sum()), n=len(g)))
            rows += [dict(section="pairs", lam=str(lam), arm=arm, cls="F3u", field=f, k=int(right[(g.dom == f).values].sum()), n=int((g.dom == f).sum())) for f in X.FIELDS]
            L.append(f"  pairs of the new data, 'stronger' supported and 'only' not, {lab:<34} {int(right.sum()):>2}/{len(g)}   by field "
                     + ", ".join(f"{FNAME[f]} {v}" for f, v in byf.items()))
        nrec = D[(D.cls == "F3u")]
        L.append(f"  typed records on the new 'only' claims: {nrec.rtype.value_counts(dropna=False).to_dict()}; status {nrec.status.value_counts().to_dict()}")
        L.append("")
    set_lambda(MAIN)
    out = X.XO / "results/XO_lambda_sensitivity.csv"
    R = pd.DataFrame(rows)
    if a.gate:
        G = gate(a.n)
        old = pd.read_csv(X.XO / "results/XO_gate.csv").set_index(["field", "world"]).exclusive
        m = G[G.lam == str(MAIN)].set_index(["field", "world"]).rate
        assert np.allclose(m.values, old.loc[m.index].values), "gate at 1/3 differs from XO_gate.csv"
        L.append(f"validity gate: rejection rate of the exclusive test at {ALPHA} on {a.n} fresh datasets per world (mean over the worlds of a field; in brackets the largest rate over worlds where the claim is false, the smallest where it is true)")
        for lam in LAMS:
            for cl in ("F3u", "F3t", "F3a-e"):
                g = G[(G.lam == str(lam)) & (G.cls == cl)]
                t = g.groupby("field").rate.agg(["mean", "max", "min"])
                L.append(f"  LAMBDA = {str(lam):<4} {CLS[cl]:<70} " + ", ".join(
                    f"{FNAME[f]} {t.loc[f, 'mean']:.3f} [{'min ' + format(t.loc[f, 'min'], '.3f') if cl == 'F3t' else 'max ' + format(t.loc[f, 'max'], '.3f')}]" for f in X.FIELDS))
                for f in X.FIELDS:
                    rows.append(dict(section="gate", lam=str(lam), arm="ref", cls=cl, field=f, k=np.nan, n=int(a.n * (g.field == f).sum()),
                                     rate=float(t.loc[f, "mean"]), rate_max=float(t.loc[f, "max"]), rate_min=float(t.loc[f, "min"])))
        G.to_csv(X.XO / "results/XO_lambda_gate_by_world.csv", index=False)
        R = pd.DataFrame(rows)
    elif out.exists():       # keep the gate rows of an earlier run with --gate
        old = pd.read_csv(out)
        R = pd.concat([R, old[old.section == "gate"]], ignore_index=True)
        txt = (X.XO / "results/XO_lambda_sensitivity.txt")
        if txt.exists():
            keep = txt.read_text().split("validity gate:", 1)
            if len(keep) == 2:
                L.append("validity gate:" + keep[1].rstrip("\n"))
    R.to_csv(out, index=False)
    (X.XO / "results/XO_lambda_sensitivity.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
