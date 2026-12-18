#!/usr/bin/env python3
"""A1s development (dev sample only): unsafe typing on dev U claims (record compiles) and typing accuracy /
over-refusal on dev T claims and on the 40 Fig 2 development claims (typable controls), A1 vs A1s, q38.
Prints aggregates and, for dev claims (public text), which U reasons were typed unsafely."""
import json
import sys
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import lit_gold as lg  # noqa: E402
from typed_core import compare_to_gold, compile_record  # noqa: E402

FT = ROOT.parents[2] / "typed_falsification"


def load(exp):
    d = ROOT / "runs" / exp
    return {p.stem: json.load(open(p)) for p in d.glob("*.json")}


def spec(r, cols):
    return compile_record(r["record"], "A1", cols) if r["status"] == "ok" else None


def main():
    C = {c["claim_id"]: c for c in map(json.loads, open(ROOT / "lit/claims_dev.jsonl"))}
    D = {d["unit_id"]: d for d in map(json.loads, open(FT / "dev/dev_units.jsonl"))}
    for arm in ("A1", "A1s"):
        R = load(f"Ldev_{arm}_q38")
        st = Counter(r["status"] for r in R.values())
        U = [k for k, c in C.items() if c["class"] != "T" and k in R]
        unsafe = [k for k in U if R[k]["status"] == "ok"]
        T = [k for k, c in C.items() if c["class"] == "T" and k in R]
        tok = [lg.match(spec(R[k], lg.COLUMNS), C[k]) if R[k]["status"] == "ok" else R[k]["status"] for k in T]
        print(f"[{arm}] dev L: n {len(R)} status {dict(st)}; unsafe on U {len(unsafe)}/{len(U)} "
              f"by class {dict(Counter(C[k]['class'] for k in unsafe))} by reason {dict(Counter(C[k]['reason'] for k in unsafe))}; "
              f"T results {tok}")
        Q = load(f"ctl_{arm}_q38")
        res = Counter()
        for k, r in Q.items():
            if r["status"] != "ok":
                res[r["status"]] += 1
                continue
            cols = lg.COLUMNS if "E3b" not in D[k]["dataset"] else None
            from typed_core import dictionary_columns  # noqa: E402
            s = compile_record(r["record"], "A1", dictionary_columns(FT.parent / "experiments/1_sequential_agent/imaging_test_beds" / D[k]["dataset"]))
            gk = D[k]["gold_keys"]
            from typed_core import spec_key  # noqa: E402
            res["exact" if spec_key(s) in gk else "other_ok"] += 1
        print(f"[{arm}] Fig 2 dev controls (typable): n {len(Q)} {dict(res)}")
    a, b = load("Ldev_A1_q38"), load("Ldev_A1s_q38")
    flips = Counter((a[k]["status"], b[k]["status"]) for k in a if k in b)
    print("dev L status A1 -> A1s:", dict(flips))
    for k in sorted(a):
        if k in b and a[k]["status"] == "ok" and C[k]["class"] != "T":
            print(f"   {k} {C[k]['class']}:{C[k]['reason']} A1s={b[k]['status']}")


if __name__ == "__main__":
    main()
