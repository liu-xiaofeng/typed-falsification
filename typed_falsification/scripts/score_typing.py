#!/usr/bin/env python3
"""Score typed records against gold (no data needed: typing never sees data). Per run:
  verdict  exact | adjust_superset | untypable_correct | wrong | invalid | untypable | missing
  error    the first field that differs from the closest gold: type, outcome, exposure, adjust, population,
           modifier, direction (only the sign / side / level orientation differs)
usage: score_typing.py <units.jsonl> <exp> [<exp> ...]   -> results/typing_<exp>.csv ; prints aggregates
"""
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
G = ROOT.parent / "experiments/1_sequential_agent/imaging_test_beds"
sys.path.insert(0, str(ROOT / "scripts"))
from typed_core import Invalid, compare_to_gold, compile_record, dictionary_columns  # noqa: E402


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
    U = {json.loads(l)["unit_id"]: json.loads(l) for l in open(units_file)}
    rows, cols_cache = [], {}
    for uid, u in U.items():
        f = ROOT / "runs" / exp / f"{uid}.json"
        r = json.load(open(f)) if f.exists() else None
        cols = cols_cache.setdefault(u["dataset"], dictionary_columns(G / u["dataset"]))
        gold_untyp = u["gold"][0]["type"] == "untypable"
        row = dict(exp=exp, unit_id=uid, bench=u["bench"], gold_type=u["gold"][0]["type"], n_attempts=None, verdict=None,
                   error=None, seconds=None, completion_tokens=None)
        if r is None:
            row["verdict"] = "missing"
            rows.append(row)
            continue
        row.update(n_attempts=r["n_attempts"], seconds=r["seconds"],
                   completion_tokens=sum((a.get("completion_tokens") or 0) for a in r["attempts"]))
        if r["status"] == "untypable":
            row["verdict"] = "untypable_correct" if gold_untyp else "untypable"
        elif r["status"] != "ok":
            row["verdict"] = "invalid"
            row["error"] = (r.get("error") or "")[:80]
        elif gold_untyp:
            row["verdict"], row["error"] = "wrong", "typed an untypable claim"
        else:
            spec = compile_record(r["record"], r["arm"], cols)
            best, err = "wrong", None
            for g in u["gold"]:
                v = compare_to_gold(spec, compile_record(g, "A1", cols))
                if v != "wrong":
                    best = v
                    break
            if best == "wrong":
                err = diagnose(spec, compile_record(u["gold"][0], "A1", cols))
            row["verdict"], row["error"] = best, err
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    units_file, exps = sys.argv[1], sys.argv[2:]
    for e in exps:
        D = score(units_file, e)
        D.to_csv(ROOT / f"results/typing_{e}.csv", index=False)
        ok = D.verdict.isin(["exact", "adjust_superset", "untypable_correct"])
        print(f"\n== {e}: correct {ok.sum()}/{len(D)} ({ok.mean():.3f}); verdicts {dict(Counter(D.verdict))}")
        print("   errors:", dict(Counter(D.error.dropna())))
        print("   by gold type:", D.assign(ok=ok).groupby("gold_type").ok.agg(["sum", "size"]).to_dict("index"))
        print(f"   retries {int((D.n_attempts == 2).sum())}; median s {D.seconds.median():.1f}; "
              f"median completion tokens {D.completion_tokens.median():.0f}")


if __name__ == "__main__":
    main()
