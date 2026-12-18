#!/usr/bin/env python3
"""FA: field ablation of the gold typed record (prespecified_FA). Offline, no LLM. For every unit, the gold record (first
reading) is compiled with the frozen domain compiler and executed (full record), then ONE field of the compiled spec is
ablated at a time, replaced by the default a naive analyst would use, and the test is executed again on the same dataset:
  Z  adjustment set -> empty                                   (applies to: slope with adjust; F1)
  C  comparator dropped: contrast -> slope of the claimed-stronger exposure, same sign      (F2, T; = gate naive test)
  M  interaction dropped: modification -> slope of the exposure within the group where the effect is claimed stronger
     (F3; = gate naive subgroup slope)
  S  population filter -> full sample                          (records with a population; E1 / P only)
  V  outcome comparison 'versus' -> all other levels           (level-versus outcomes with a narrower reference set; E1)
  d  direction -> two-sided (p2 = 2 min(p, 1 - p) of the full record's test)                  (every record)
Not ablated (no field): R family (its gate naive test swaps the exposure column for the target region / wave - a column
choice, not a dropped field); outcome polarity (no unique naive reading of worse / better).
Not estimable on the dataset -> not validated (as AD Addendum A). Decision: p < 0.10.
Consistency check: the gate's naive p (same dataset) must equal the ablated p for F1 (Z), F2 (C), F3 (M), T (C).
usage: fa_run.py xd                       -> experiments/1_sequential_agent/intended_analysis/fa/results/fa_xd.csv     (public XD data)
       fa_run.py ad [--limit N] [--check] -> fa_ad.csv ; --check writes fa_ad_CODECHECK.csv and prints COUNTS ONLY
(AD reads AD tables: run on a compute node through Slurm; nothing individual is printed.)"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
P3 = Path("")
sys.path.insert(0, str(P3 / "experiments/1_sequential_agent/intended_analysis/scripts"))
from sx_spec import DATA_ROOT, core  # noqa: E402

FA = P3 / "experiments/1_sequential_agent/intended_analysis/fa"
ALPHA = 0.10
NAIVE_MAP = {"F1": "Z", "F2": "C", "F3": "M", "T": "C"}


def ablate(spec, which, cat_levels):
    """-> ablated spec, or None if the ablation does not apply to this spec"""
    s = json.loads(json.dumps(spec))       # deep copy (tuples become lists; execute() only indexes them)
    if which == "Z":
        if s["kind"] != "slope" or not s["adjust"]:
            return None
        s["adjust"] = []
    elif which == "C":
        if s["kind"] != "contrast":
            return None
        s.update(kind="slope", x=[s["x"][0]], s=[s["s"][0]])
    elif which == "M":
        if s["kind"] != "interaction" or s["population"]:
            return None
        base, v = s["modifier"]
        s.update(kind="slope", population=(base, v, s["h1_interaction"] == s["s"][0]), modifier=None, h1_interaction=None)
    elif which == "S":
        if not s["population"]:
            return None
        s["population"] = None
    elif which == "V":
        if s["y_mode"] != "level_vs":
            return None
        allv = sorted(x for x in cat_levels[s["y"]] if x != s["level"])
        if sorted(s["versus"]) == allv:
            return None
        s["versus"] = allv
    else:
        raise ValueError(which)
    for k in ("x",):
        s[k] = [tuple(t) for t in s[k]]
    if s["population"]:
        s["population"] = tuple(s["population"])
    if s["modifier"]:
        s["modifier"] = tuple(s["modifier"])
    return s


def run_exec(c, spec, df):
    try:
        r = c.execute(spec, df)
        return "ok", r["p"]
    except c.NotEstimable:
        return "not_estimable", np.nan


def units(setting):
    if setting == "xd":
        U = [dict(u, setting=u["dom"], dom=u["dom"], seed=u["seed"]) for u in map(json.loads, open(P3 / "experiments/1_sequential_agent/social_science_and_genetics/typed/units/units.jsonl"))]
    else:
        U = [dict(u, setting="ad", dom="ad", primary=u.get("primary", True)) for u in map(json.loads, open(P3 / "typed_falsification/units/units.jsonl"))]
    return U


def gate_naive(setting):
    """(dom or bench, tpl_id, seed) -> gate naive p"""
    out = {}
    if setting == "xd":
        for dom, f in (("soc", P3 / "experiments/1_sequential_agent/social_science_and_genetics/soc/results/gate_runs.csv"), ("gen", P3 / "experiments/1_sequential_agent/social_science_and_genetics/gen/results/gen_gate_production.csv")):
            g = pd.read_csv(f)
            out.update({(dom, t, int(s)): p for t, s, p in zip(g.tpl_id, g.seed, g.p_naive)})
    else:
        G2 = P3 / "experiments/1_sequential_agent/imaging_test_beds/results"
        for bench, f in (("E2", "e2_gate.csv"), ("E3", "e3_gate.csv"), ("E3b", "e3b_gate.csv")):
            g = pd.read_csv(G2 / f)
            out.update({(bench, t, int(s)): p for t, s, p in zip(g.tpl_id, g.seed, g.p_naive)})
    return out


def main():
    setting = sys.argv[1]
    check = "--check" in sys.argv
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else 0
    U = units(setting)
    if check:   # code check: the first unit of each of these (bench, family) cells, at most --limit units
        pick = []
        for b, f in (("E2", "F1"), ("E2", "F2"), ("E2", "F3"), ("E3", "T"), ("E1", "E1")):
            pick += [u for u in U if u.get("bench") == b and u["family"] == f][:1]
        U = pick
    if limit:
        U = U[:limit]
    GN = gate_naive(setting)
    rows, cache = [], {}
    for u in sorted(U, key=lambda x: (x["dom"], x["dataset"])):
        c = core(u["dom"])
        ds = DATA_ROOT[u["dom"]] / u["dataset"]
        if ds not in cache:
            cache = {ds: c.load_dataset(ds)}
        df = cache[ds]
        spec = c.compile_record(u["gold"][0], "A1", c.dictionary_columns(ds))
        base = dict(setting=u["setting"], unit_id=u["unit_id"], run_id=u["run_id"], bench=u.get("bench", u["dom"]),
                    tpl_id=u["tpl_id"], family=u["family"], truth=bool(u["truth"]), primary=bool(u.get("primary", True)),
                    wording=u.get("wording"))
        st, p = run_exec(c, spec, df)
        rows.append(dict(base, ablation="full", applicable=True, status=st, p=p))
        rows.append(dict(base, ablation="d", applicable=st == "ok", status=st,
                         p=min(1.0, 2 * min(p, 1 - p)) if st == "ok" else np.nan))
        key = (u.get("bench", u["dom"]) if setting == "ad" else u["dom"], u["tpl_id"], int(u.get("seed") or 0))
        for w in ("Z", "C", "M", "S", "V"):
            sa = ablate(spec, w, c.CATEGORICAL)
            if sa is None:
                rows.append(dict(base, ablation=w, applicable=False, status="n/a", p=np.nan))
                continue
            st2, p2 = run_exec(c, sa, df)
            r = dict(base, ablation=w, applicable=True, status=st2, p=p2)
            if NAIVE_MAP.get(u["family"]) == w and key in GN and np.isfinite(GN[key]):
                r["p_gate_naive"] = GN[key]
                r["naive_match"] = bool(np.isfinite(p2) and abs(np.log10(max(p2, 1e-300)) - np.log10(max(GN[key], 1e-300))) < 1e-6)
            rows.append(r)
    D = pd.DataFrame(rows)
    D["reject"] = D.status.eq("ok") & (D.p < ALPHA)
    (FA / "results").mkdir(parents=True, exist_ok=True)
    name = f"fa_{setting}{'_CODECHECK' if check else ''}.csv"
    D.to_csv(FA / "results" / name, index=False)
    nm = D[D.get("naive_match").notna()] if "naive_match" in D else D.iloc[0:0]
    print(f"{name}: units {D.unit_id.nunique()}; rows {len(D)}; applicable ablations {int((D.applicable & D.ablation.ne('full')).sum())}; "
          f"status {D.status.value_counts().to_dict()}; gate-naive comparisons {len(nm)}, identical p {int(nm.naive_match.sum()) if len(nm) else 0}")


if __name__ == "__main__":
    main()
