#!/usr/bin/env python3
"""DR: are all results present? Counts only (no decision is read).
usage: dr_status.py            -> table present/expected; exit 0 if all 492 are present, 2 if only parts i-iii are, 1 otherwise
       dr_status.py --work xn  -> exit 0 if work is left for serving profile xn (ad likewise), 3 if none
"""
import json
import sys
from pathlib import Path

DR = Path(__file__).resolve().parents[1]
PROFILE = {"xn": ["dr_q38_pp_soc", "dr_q38_pp_gen", "dr_q38_pp_nh"], "ad": ["dr_q38_pp_ad", "dr_q38_iv_ad"]}
PRIMARY = ["dr_q38_pp_soc", "dr_q38_pp_gen", "dr_q38_pp_nh", "dr_q38_pp_ad"]
PART_IV = ["dr_q38_iv_ad"]


def runs(exp):
    J = [json.loads(l) for l in open(DR / "results" / exp / "jobs.jsonl")]
    return sum(Path(j["out_json"]).exists() for j in J), len(J)


if __name__ == "__main__":
    if "--work" in sys.argv:
        left = sum(n - k for k, n in map(runs, PROFILE[sys.argv[sys.argv.index("--work") + 1]]))
        sys.exit(0 if left else 3)
    miss = {}
    for name, exps in (("primary", PRIMARY), ("part iv", PART_IV)):
        miss[name] = 0
        for e in exps:
            k, n = runs(e)
            print(f"results/{e:15s} {k:4d} / {n}")
            miss[name] += n - k
    if not miss["primary"] and not miss["part iv"]:
        print("ALL PRESENT")
        sys.exit(0)
    print(("PRIMARY PRESENT (parts i-iii); " if not miss["primary"] else f"INCOMPLETE: {miss['primary']} primary results missing; ")
          + f"part iv: {miss['part iv']} missing")
    sys.exit(2 if not miss["primary"] else 1)
