#!/usr/bin/env python3
"""M4 occlusion analysis (experiments/1_sequential_agent/decisive_subtest/occlusion/provenance/prespecified_OC.txt). Aggregates only.

Record fields compared with the claim's modal baseline record (3 unoccluded repeats):
  type        record type
  exposure    canonical exposure term(s) of the compiled spec (contrast: ordered, claimed-stronger first)
  outcome     (column, mode, level, versus) of the compiled spec
  direction   semantic sign of the claimed effect: coefficient sign of the focal exposure on the coded scale times the
              polarity of the outcome (+1 if 'worse' = higher or no polarity), i.e. invariant to outcome coding
  adjustment  sorted adjustment columns
  population  compiled population group
  modifier    (modifier group, side where the effect is stronger) for modification claims, else none
'no test' = the occluded request gave no compiled record (untypable or invalid after the one retry).
Cell(op, field) = share of occlusions of op (claims with an ok modal baseline) whose record compiled AND whose field
changed. Own-field sensitivity(op) = share where any own field changed OR no test.
usage: oc_analyze.py [--exp oc_q38] [--mock]
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
P3 = ROOT.parents[3]
FT, G = P3 / "typed_falsification", P3 / "experiments/1_sequential_agent/imaging_test_beds"
sys.path.insert(0, str(FT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts"))
from typed_core import POLARITY, Invalid, compile_record, dictionary_columns, spec_key  # noqa: E402
from oc_build import OWN, PRIMARY_OPS, SECONDARY_OPS  # noqa: E402

FIELDS = ["type", "exposure", "outcome", "direction", "adjustment", "population", "modifier"]
DIRLEX = ("higher", "high", "lower", "low", "greater", "great", "smaller", "small", "larger", "large", "bigger", "more",
          "less", "fewer", "increas", "decreas", "reduc", "elevat", "faster", "slower", "fast", "slow", "worse", "worsen",
          "better", "poor", "declin", "steeper", "accelerat", "improv", "preserv", "protect", "negative", "positive",
          "inverse", "loss", "atroph", "hypometab", "hypermetab", "older", "younger", "risk", "rise", "rising", "drop",
          "thinner", "thicker", "deficit", "impair")
SPECIFIC_OWN, SPECIFIC_OFF, PARTLY_OFF = 0.60, 0.15, 0.30


def cp(k, n):
    if n == 0:
        return (np.nan, np.nan)
    return (stats.beta.ppf(0.025, k, n - k + 1) if k else 0.0, stats.beta.ppf(0.975, k + 1, n - k) if k < n else 1.0)


def fmt(k, n):
    lo, hi = cp(k, n)
    return f"{k}/{n} = {k / n:.3f} [{lo:.3f}, {hi:.3f}]" if n else f"0/0"


_COLS = {}


def cols_of(ds):
    if ds not in _COLS:
        _COLS[ds] = dictionary_columns(G / ds)
    return _COLS[ds]


def w_of(y):
    return -1 if (y in POLARITY and POLARITY[y].get("worse") == "lower") else 1


def fields_of(rec, ds):
    """-> dict of field values, or None if the record does not compile (no test)"""
    if not isinstance(rec, dict) or rec.get("type") == "untypable":
        return None
    try:
        sp = compile_record(rec, "A1", cols_of(ds))
    except Invalid:
        return None
    x = [tuple(t) if isinstance(t, (list, tuple)) else t for t in sp["x"]]
    s0 = sp["s"][0]
    exposure = tuple(x) if sp["kind"] == "contrast" else (x[0],)
    mod = None
    if sp["kind"] == "interaction":
        mod = (tuple(sp["modifier"]), sp["h1_interaction"] * s0)
    return dict(type=rec.get("type"), exposure=exposure,
                outcome=(sp["y"], sp["y_mode"], sp.get("level"), tuple(sp.get("versus") or [])),
                direction=s0 * w_of(sp["y"]), adjustment=tuple(sp["adjust"]),
                population=tuple(sp["population"]) if sp["population"] else None, modifier=mod,
                key=spec_key(sp))


def _first(o):
    """mock only: a gold 'column' given as a list ('any one of these') -> its first element"""
    if isinstance(o, dict):
        return {k: (_first(v[0]) if (k == "column" and isinstance(v, list)) else _first(v)) for k, v in o.items()}
    if isinstance(o, list):
        return [_first(v) for v in o]
    return o


def load(exp, mock, U, C):
    """-> dict unit_id -> fields | None ; mock: baselines = gold, occlusions = gold (no change) except 'no test' for
    OUT-ALL / EXP (pipeline test only)"""
    out = {}
    cl = {c["cid"]: c for c in C}
    for u in U:
        if mock:
            c = cl[u["cid"]]
            g = (c.get("gold") or [None])[0]
            if u["op"] in ("OUT-ALL", "EXP"):
                g = {"type": "untypable"}
            g = _first(g)
            out[u["unit_id"]] = fields_of(g, u["dataset"]) if g else None
            continue
        f = ROOT / "runs" / exp / f"{u['unit_id']}.json"
        if not f.exists():
            out[u["unit_id"]] = "missing"
            continue
        r = json.load(open(f))
        out[u["unit_id"]] = fields_of(r["record"], u["dataset"]) if r["status"] == "ok" else None
    return out


def ftuple(fd):
    return None if fd is None else tuple(str(fd[k]) for k in FIELDS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="oc_q38")
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()
    tag = "_MOCK" if a.mock else ""
    U = [json.loads(l) for l in open(ROOT / "units/oc_units.jsonl")]
    C = [json.loads(l) for l in open(ROOT / "units/oc_claims.jsonl")]
    R = load(a.exp, a.mock, U, C)
    miss = sum(v == "missing" for v in R.values())
    lines = [f"M4 occlusion analysis, exp {a.exp}{' (MOCK: pipeline test, not results)' if a.mock else ''}",
             f"typing requests {len(U)}; result files missing {miss}"]
    byc = defaultdict(list)
    for u in U:
        byc[u["cid"]].append(u)
    # ---------------------------------------------------------------- baselines, noise floor
    base, noise_rows = {}, []
    for c in C:
        reps = [R[f"{c['cid']}__base{r}"] for r in range(3)]
        reps = [x for x in reps if x != "missing"]
        if not reps:
            continue
        cnt = Counter(ftuple(x) for x in reps)
        top = max(cnt.values())
        modal = next(x for x in reps if cnt[ftuple(x)] == top)
        base[c["cid"]] = modal
        ok = [x for x in reps if x is not None]
        row = dict(cid=c["cid"], set=c["set"], n_rep=len(reps), status_disagree=len({x is None for x in reps}) > 1)
        for k in FIELDS:
            row[k] = len({str(x[k]) for x in ok}) > 1 if len(ok) > 1 else False
        noise_rows.append(row)
    N = pd.DataFrame(noise_rows)
    lines.append("")
    lines.append("== Baselines (3 unoccluded repeats per claim)")
    for s, g in N.groupby("set"):
        okb = sum(base[c] is not None for c in g.cid)
        lines.append(f"  {s}: claims {len(g)}; modal baseline compiled {fmt(okb, len(g))}; repeats disagree on status "
                     f"{int(g.status_disagree.sum())}; on any field {int(g[FIELDS].any(axis=1).sum())} "
                     f"(by field: {', '.join(f'{k} {int(g[k].sum())}' for k in FIELDS if g[k].sum())})")
    # reproduction of the original Fig 2 / Fig 3 typing (descriptive)
    if not a.mock:
        rep_ok, rep_n = Counter(), Counter()
        U2 = {}
        for l in open(FT / "units/units.jsonl"):
            u = json.loads(l)
            U2.setdefault(u["claim"], u["unit_id"])
        for c in C:
            b = base.get(c["cid"])
            if c["set"] == "B-L":
                f = P3 / "experiments/4_published_claims/literature_typing/runs/L_A1_q38" / f"{c['cid']}.json"
            else:
                f = FT / "runs/A1_q38" / f"{U2[c['claim']]}.json"
            if not f.exists():
                continue
            r = json.load(open(f))
            orig = fields_of(r["record"], c["dataset"]) if r["status"] == "ok" else None
            rep_n[c["set"]] += 1
            rep_ok[c["set"]] += (ftuple(orig) == ftuple(b))
        lines.append("  modal baseline identical (all fields, or both no test) to the original production typing: " +
                     "; ".join(f"{s} {fmt(rep_ok[s], rep_n[s])}" for s in sorted(rep_n)))
    # ---------------------------------------------------------------- set A matrix
    rows = []
    for c in C:
        if c["set"] != "A" or base.get(c["cid"]) is None:
            continue
        b = base[c["cid"]]
        for u in byc[c["cid"]]:
            if u["op"] == "base":
                continue
            o = R[u["unit_id"]]
            if o == "missing":
                continue
            row = dict(cid=c["cid"], template=c["template"], op=u["op"], span=u["span"], notest=o is None)
            for k in FIELDS:
                row[k] = (o is not None) and (str(o[k]) != str(b[k]))
            row["own"] = row["notest"] or any(row[k] for k in OWN[u["op"]])
            rows.append(row)
    A = pd.DataFrame(rows)
    nA = sum(1 for c in C if c["set"] == "A")
    nA_ok = sum(1 for c in C if c["set"] == "A" and base.get(c["cid"]) is not None)
    lines += ["", f"== Set A: slot occlusion, {nA} templated claims, {nA_ok} with a compiled modal baseline",
              "   cell = occlusions whose record compiled and whose field changed; own = own field changed or no test"]
    mat = []
    for op in PRIMARY_OPS + SECONDARY_OPS:
        g = A[A.op == op]
        n = len(g)
        if not n:
            continue
        d = dict(op=op, n=n, primary=op in PRIMARY_OPS, own_fields="+".join(OWN[op]), own_k=int(g.own.sum()),
                 notest_k=int(g.notest.sum()))
        d["own_rate"], (d["own_lo"], d["own_hi"]) = d["own_k"] / n, cp(d["own_k"], n)
        for k in FIELDS:
            kk = int(g[k].sum())
            d[f"{k}_k"], d[k] = kk, kk / n
            d[f"{k}_lo"], d[f"{k}_hi"] = cp(kk, n)
        d["notest"] = d["notest_k"] / n
        d["notest_lo"], d["notest_hi"] = cp(d["notest_k"], n)
        mat.append(d)
        lines.append(f"  {op:9s} n {n:3d} | own ({d['own_fields']}) or no test {fmt(d['own_k'], n)} | no test "
                     f"{fmt(d['notest_k'], n)}")
        lines.append("            changed: " + "; ".join(f"{k} {d[f'{k}_k']}" for k in FIELDS))
    M = pd.DataFrame(mat)
    M.to_csv(ROOT / f"results/OC_A_matrix{tag}.csv", index=False)
    # prespecified reading
    P = M[M.primary]
    own_ok = {r.op: r.own_rate >= SPECIFIC_OWN for r in P.itertuples()}
    off = [(r.op, k, getattr(r, k)) for r in P.itertuples() for k in FIELDS if k not in OWN[r.op]]
    worst = max(off, key=lambda t: t[2]) if off else (None, None, 0)
    if all(own_ok.values()) and all(v <= SPECIFIC_OFF for _, _, v in off):
        reading = "SPECIFIC"
    elif sum(own_ok.values()) >= 4 and all(v <= PARTLY_OFF for _, _, v in off):
        reading = "PARTLY SPECIFIC"
    else:
        reading = "DIFFUSE"
    lines += ["", f"  READING (prespecified): {reading}",
              f"    primary ops with own >= {SPECIFIC_OWN}: {sum(own_ok.values())}/{len(own_ok)} "
              f"({', '.join(k for k, v in own_ok.items() if not v) or 'all met'} not met)",
              f"    largest off-diagonal cell: {worst[0]} -> {worst[1]} = {worst[2]:.3f}; cells > {SPECIFIC_OFF}: "
              f"{', '.join(f'{o}->{k} {v:.3f}' for o, k, v in off if v > SPECIFIC_OFF) or 'none'}"]
    # direction changed without any direction word deleted (set A: EXP, ADJ, CMP, MOD)
    g = A[A.op.isin(["EXP", "ADJ", "CMP", "MOD"])]
    lines.append(f"  direction changed when no direction word was occluded (EXP, ADJ, CMP, MOD): "
                 f"{fmt(int(g.direction.sum()), len(g))}")
    g = A[A.op == "DIR-del"].copy()
    g["word"] = g.span
    for w, h in g.groupby("word"):
        lines.append(f"  DIR-del, deleted word '{w}': direction changed {fmt(int(h.direction.sum()), len(h))}; "
                     f"no test {int(h.notest.sum())}")
    by_t = A[A.op.isin(PRIMARY_OPS)].groupby(["template", "op"]).own.agg(["sum", "count"])
    lines.append("  own-or-no-test by template x op: " + "; ".join(f"{t}/{o} {int(r['sum'])}/{int(r['count'])}"
                                                               for (t, o), r in by_t.iterrows()))
    A.to_csv(ROOT / f"results/OC_A_units{tag}.csv", index=False)
    # ---------------------------------------------------------------- set B word maps
    brow = []
    cl = {c["cid"]: c for c in C}
    for c in C:
        if not c["set"].startswith("B") or base.get(c["cid"]) is None:
            continue
        b = base[c["cid"]]
        toks = c["claim"].split(" ")
        for u in byc[c["cid"]]:
            if u["op"] not in ("word1", "word3"):
                continue
            o = R[u["unit_id"]]
            if o == "missing":
                continue
            row = dict(cid=c["cid"], set=c["set"], op=u["op"], tok_idx=json.dumps(u["tok_idx"]), span=u["span"],
                       n_tok=len(toks), notest=o is None,
                       dirword=any(w.lower().strip("()[].,;:'\"").startswith(DIRLEX) for w in u["span"].split()))
            for k in FIELDS:
                row[k] = (o is not None) and (str(o[k]) != str(b[k]))
            row["any"] = row["notest"] or any(row[k] for k in FIELDS)
            brow.append(row)
    B = pd.DataFrame(brow)
    B.to_csv(ROOT / f"results/OC_B_units{tag}.csv", index=False)
    lines += ["", "== Set B: word occlusion (width 1 primary; width 3 secondary)"]
    for (s, op), g in B.groupby(["set", "op"]):
        nb = sum(1 for c in C if c["set"] == s)
        nbo = sum(1 for c in C if c["set"] == s and base.get(c["cid"]) is not None)
        lines.append(f"  {s} {op}: claims {nbo}/{nb} with a compiled baseline; deletions {len(g)}; any change or no test "
                     f"{fmt(int(g['any'].sum()), len(g))}; no test {fmt(int(g.notest.sum()), len(g))}")
        lines.append("      field changed: " + "; ".join(f"{k} {fmt(int(g[k].sum()), len(g))}" for k in FIELDS))
        per = g.groupby("cid")["any"].mean()
        lines.append(f"      per claim, share of deletions with any change: median {per.median():.3f} "
                     f"(IQR {per.quantile(.25):.3f}-{per.quantile(.75):.3f})")
        dch = g[g.direction]
        lines.append(f"      direction changes caused by a direction-lexicon word: {fmt(int(dch.dirword.sum()), len(dch))}; "
                     f"direction changed when no lexicon word was deleted: "
                     f"{fmt(int(g[~g.dirword].direction.sum()), int((~g.dirword).sum()))}")
    # prespecified illustrative examples: set L, one per gold claim type, word count closest to 16 (ties: claim id)
    ex = []
    for t in ("association", "independent_association", "comparison", "modification"):
        cand = [c for c in C if c["set"] == "B-L" and c["gold"] and c["gold"][0].get("type") == t]
        if cand:
            cand.sort(key=lambda c: (abs(len(c["claim"].split()) - 16), c["cid"]))
            ex.append(cand[0]["cid"])
    json.dump(dict(examples=ex), open(ROOT / f"results/OC_examples{tag}.json", "w"))
    lines.append(f"  illustrative examples (rule-selected): {len(ex)} claims ({', '.join(ex)})")
    txt = "\n".join(lines)
    open(ROOT / f"results/OC_summary{tag}.txt", "w").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
