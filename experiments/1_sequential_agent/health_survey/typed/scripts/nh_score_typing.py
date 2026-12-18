#!/usr/bin/env python3
"""[NH copy of experiments/1_sequential_agent/social_science_and_genetics/typed/scripts/xd_score_typing.py, 2026-11-19: one domain "nh" (experiments/1_sequential_agent/health_survey; compiler
experiments/1_sequential_agent/health_survey/scripts/typed_core_nh.py); otherwise unchanged.]
XD copy of typed_falsification/scripts/score_typing.py (2026-11-19): identical verdicts and error diagnosis; the compiler is the
unit's domain typed_core (soc / gen) and datasets are relative to experiments/1_sequential_agent/social_science_and_genetics. Score typed records against gold (no data:
typing never sees data). Per unit:
  verdict  exact | adjust_superset | untypable_correct | wrong | invalid | untypable | missing
  error    first field that differs from the closest gold: type, outcome, exposure, adjust, population, modifier, direction
usage: xd_score_typing.py <exp> [<exp> ...] [--units experiments/1_sequential_agent/social_science_and_genetics/typed/units/units.jsonl]
       -> experiments/1_sequential_agent/social_science_and_genetics/typed/results/typing_<exp>.csv ; prints aggregates (overall and per domain)
"""
import argparse
import importlib.util
import json
from collections import Counter
from pathlib import Path

import pandas as pd

TY = Path(__file__).resolve().parents[1]
XD = TY.parent
CORES = {"nh": XD / "scripts/typed_core_nh.py"}             # NH copy: one domain (experiments/1_sequential_agent/health_survey)
_CORE = {}


def core(dom):
    if dom not in _CORE:
        spec = importlib.util.spec_from_file_location(f"typed_core_{dom}", CORES[dom])
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _CORE[dom] = mod
    return _CORE[dom]


def diagnose(s, g):
    if s["type"] != g["type"] or s["kind"] != g["kind"]:
        return "type"
    if (s["y"], s["y_mode"]) != (g["y"], g["y_mode"]):
        return "outcome"
    if [tuple(x) for x in s["x"]] != [tuple(x) for x in g["x"]]:
        if sorted(map(tuple, s["x"])) == sorted(map(tuple, g["x"])):
            return "direction"           # comparison: the other exposure claimed stronger
        return "exposure"
    if sorted(s["adjust"]) != sorted(g["adjust"]):
        return "adjust"
    if s["population"] != g["population"]:
        return "population"
    if s.get("modifier") != g.get("modifier"):
        return "modifier"
    return "direction"


def score(units_file, exp):
    U = [json.loads(l) for l in open(units_file)]
    rows, cols_cache = [], {}
    for u in U:
        c = core(u["dom"])
        f = TY / "runs" / exp / f"{u['unit_id']}.json"
        r = json.load(open(f)) if f.exists() else None
        cols = cols_cache.setdefault(u["dataset"], c.dictionary_columns(XD / u["dataset"]))
        gold_untyp = u["gold"][0]["type"] == "untypable"
        row = dict(exp=exp, unit_id=u["unit_id"], dom=u["dom"], family=u["family"], truth=u["truth"],
                   wording=u["wording"], gold_type=u["gold"][0]["type"], n_attempts=None, verdict=None, error=None,
                   seconds=None, completion_tokens=None, shared_from=None)
        if r is None:
            row["verdict"] = "missing"
            rows.append(row)
            continue
        row.update(n_attempts=r["n_attempts"], seconds=r["seconds"], shared_from=r.get("shared_from"),
                   completion_tokens=sum((a.get("completion_tokens") or 0) for a in r["attempts"]))
        if r["status"] == "untypable":
            row["verdict"] = "untypable_correct" if gold_untyp else "untypable"
        elif r["status"] != "ok":
            row["verdict"] = "invalid"
            row["error"] = (r.get("error") or "")[:80]
        elif gold_untyp:
            row["verdict"], row["error"] = "wrong", "typed an untypable claim"
        else:
            spec = c.compile_record(r["record"], r["arm"], cols)
            best, err = "wrong", None
            for g in u["gold"]:
                v = c.compare_to_gold(spec, c.compile_record(g, "A1", cols))
                if v != "wrong":
                    best = v
                    break
            if best == "wrong":
                err = diagnose(spec, c.compile_record(u["gold"][0], "A1", cols))
            row["verdict"], row["error"] = best, err
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exps", nargs="+")
    ap.add_argument("--units", default=str(TY / "units/units.jsonl"))
    a = ap.parse_args()
    for e in a.exps:
        D = score(a.units, e)
        D.to_csv(TY / "results" / f"typing_{e}.csv", index=False)
        ok = D.verdict.isin(["exact", "adjust_superset", "untypable_correct"])
        print(f"\n== {e}: correct {ok.sum()}/{len(D)} ({ok.mean():.3f}); verdicts {dict(Counter(D.verdict))}")
        print("   errors:", dict(Counter(D.error.dropna())))
        for dom, d in D.assign(ok=ok).groupby("dom"):
            print(f"   {dom}: correct {int(d.ok.sum())}/{len(d)} ({d.ok.mean():.3f}); by family "
                  f"{d.groupby('family').ok.agg(['sum', 'size']).to_dict('index')}")
        typed = D[D.shared_from.isna() & (D.verdict != "missing")]
        print(f"   typing requests {len(typed)}; retries {int((typed.n_attempts == 2).sum())}; "
              f"median s {typed.seconds.median():.1f}; median completion tokens {typed.completion_tokens.median():.0f}")


if __name__ == "__main__":
    main()
