#!/usr/bin/env python3
"""SX dry test + spec file. For every SX run (XD soc + gen: 792 units of experiments/1_sequential_agent/social_science_and_genetics/typed/units/units.jsonl; AD: the 878 Fig 1
runs = typed_falsification units of benches E1, E2, E3 matched by run_id to the GA job lists), render the spec block from the
FIRST gold record (10 AD E1 units carry two acceptable gold readings; the first is rendered), parse it back from the text
lines (the block has no JSON record), and require identical canonical spec keys. Writes experiments/1_sequential_agent/intended_analysis/specs/specs.jsonl (setting, run_id, unit_id, family, spec_key, block). Column names only; no data read.
usage: sx_build_specs.py   (exit 1 on any mismatch)"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sx_spec import P3, core, parse_block, render, unit_columns  # noqa: E402

SX = P3 / "experiments/1_sequential_agent/intended_analysis"


def units():
    out = []
    for u in map(json.loads, open(P3 / "experiments/1_sequential_agent/social_science_and_genetics/typed/units/units.jsonl")):
        out.append(dict(setting=u["dom"], dom=u["dom"], run_id=u["run_id"], unit_id=u["unit_id"], family=u["family"],
                        dataset=u["dataset"], gold=u["gold"]))
    ga = set()
    for e in ("e1", "e2", "e3"):
        ga |= {json.loads(l)["run_id"] for l in open(P3 / f"experiments/2_other_agents_and_models/one_shot_agent/results/ga_q38_{e}/jobs.jsonl")}
    ad = [u for u in map(json.loads, open(P3 / "typed_falsification/units/units.jsonl")) if u["bench"] in ("E1", "E2", "E3")]
    hit = {u["run_id"] for u in ad} & ga
    print(f"AD: GA run_ids {len(ga)}; fig2 units E1-E3 {len(ad)}; matched {len(hit)}; GA runs without a gold unit {len(ga - hit)}")
    for u in ad:
        if u["run_id"] in ga:
            out.append(dict(setting="ad", dom="ad", run_id=u["run_id"], unit_id=u["unit_id"], family=u["family"],
                            bench=u["bench"], dataset=u["dataset"], gold=u["gold"]))
    return out


def main():
    U = units()
    rows, bad, cols_cache = [], [], {}
    for u in U:
        key = (u["dom"], u["dataset"])
        if key not in cols_cache:
            cols_cache[key] = unit_columns(u["dom"], u["dataset"])
        cols = cols_cache[key]
        c = core(u["dom"])
        rec = u["gold"][0]
        block, spec = render(rec, u["dom"], cols)
        k0 = c.spec_key(spec)
        try:
            k1 = c.spec_key(parse_block(block))
        except Exception as e:  # noqa: BLE001
            k1 = f"PARSE ERROR {type(e).__name__}: {e}"
        if k0 != k1:
            bad.append((u["unit_id"], k0, k1))
        rows.append(dict(setting=u["setting"], run_id=u["run_id"], unit_id=u["unit_id"], family=u["family"],
                         n_gold=len(u["gold"]), spec_key=k0, block=block))
    (SX / "specs").mkdir(parents=True, exist_ok=True)
    with open(SX / "specs/specs.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print("units by setting:", dict(Counter(r["setting"] for r in rows)))
    print("units by setting x family:", dict(Counter((r["setting"], r["family"]) for r in rows)))
    print(f"render -> parse-back -> identical spec key: {len(rows) - len(bad)}/{len(rows)}; blocks containing a JSON record: "
          f"{sum('Record (JSON' in r['block'] or '{\"' in r['block'] for r in rows)}")
    print("units with two gold readings (first rendered):", sum(r["n_gold"] > 1 for r in rows))
    for b in bad[:5]:
        print("MISMATCH", b[0], "\n  compiled", b[1], "\n  parsed  ", b[2])
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
