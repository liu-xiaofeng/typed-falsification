#!/usr/bin/env python3
"""Part P execution (system side; run under Slurm, CPU): for every paraphrase typed in arm <exp>, compile its record
and execute it on EVERY source unit's dataset with the frozen Fig 2 compiler / executor; score the typing against that
unit's gold exactly as typed_falsification/scripts/score_typing.py does. Untypable, invalid and not-estimable records are NOT
validated (Fig 2 rule + addendum A). Outputs p-values and decisions only (no data).
usage: exec_P.py <exp> [<exp> ...]   (exp = P_A1_q38, P_A2_q38, P_A1_w30, P_A2_w30; or P_MOCKORACLE)
       -> results/execP_<exp>.csv
P_MOCKORACLE: every paraphrase "typed" as its source's first gold record (pipeline test only; no model output).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
FT = ROOT.parents[2] / "typed_falsification"
G = ROOT.parents[2] / "experiments/1_sequential_agent/imaging_test_beds"
sys.path.insert(0, str(FT / "scripts"))
from score_typing import diagnose  # noqa: E402
from typed_core import NotEstimable, compare_to_gold, compile_record, dictionary_columns, execute, load_dataset  # noqa: E402

ALPHA, P_E = 0.10, 0.0025
KEEP = ("bench", "tpl_id", "seed", "family", "world", "truth", "primary", "f", "target", "wording", "dict_id", "dataset")


def main(exps):
    U = {u["unit_id"]: u for u in map(json.loads, open(FT / "units/units.jsonl"))}
    S = {s["src_id"]: s for s in map(json.loads, open(ROOT / "para/sources.jsonl"))}
    P = [json.loads(l) for l in open(ROOT / "para/paraphrases.jsonl")]
    pairs = sorted(((p, U[uid]) for p in P for uid in S[p["src_id"]]["unit_ids"]), key=lambda x: x[1]["dataset"])
    for exp in exps:
        mock = exp == "P_MOCKORACLE"
        if not mock:
            miss = [p["para_id"] for p in P if not (ROOT / "runs" / exp / f"{p['para_id']}.json").exists()]
            if miss:
                raise SystemExit(f"{exp}: {len(miss)} paraphrases have no run file; arm incomplete")
        rows, cache, cols = [], {}, {}
        for p, u in pairs:
            r = (dict(status="ok", record=S[p["src_id"]]["gold"][0], arm="A1", n_attempts=0) if mock
                 else json.load(open(ROOT / "runs" / exp / f"{p['para_id']}.json")))
            row = dict(para_id=p["para_id"], src_id=p["src_id"], op=p["op"], unit_id=u["unit_id"],
                       **{k: u.get(k) for k in KEEP}, status=r["status"], n_attempts=r["n_attempts"],
                       verdict=None, error=None, p=np.nan, n=np.nan)
            c = cols.setdefault(u["dataset"], dictionary_columns(G / u["dataset"]))
            if r["status"] == "ok":
                spec = compile_record(r["record"], r["arm"], c)
                best = "wrong"
                for g in u["gold"]:
                    if compare_to_gold(spec, compile_record(g, "A1", c)) != "wrong":
                        best = compare_to_gold(spec, compile_record(g, "A1", c))
                        break
                row["verdict"] = best
                if best == "wrong":
                    row["error"] = diagnose(spec, compile_record(u["gold"][0], "A1", c))
                if u["dataset"] not in cache:
                    cache = {u["dataset"]: load_dataset(G / u["dataset"])}
                try:
                    res = execute(spec, cache[u["dataset"]])
                    row.update(p=res["p"], n=res["n"])
                except NotEstimable:
                    row["status"] = "not_estimable"
            else:
                row["verdict"] = "untypable" if r["status"] == "untypable" else "invalid"
            row["reject"] = bool(row["p"] < ALPHA) if row["status"] == "ok" else False
            row["reject_e"] = bool(row["p"] <= P_E) if row["status"] == "ok" else False
            rows.append(row)
        D = pd.DataFrame(rows)
        D.to_csv(ROOT / f"results/execP_{exp}.csv", index=False)
        print(f"{exp}: {len(D)} paraphrase x unit rows; status {D.status.value_counts().to_dict()}; "
              f"verdicts {D.verdict.value_counts().to_dict()}; executed {int(D.p.notna().sum())}")


if __name__ == "__main__":
    main(sys.argv[1:])
