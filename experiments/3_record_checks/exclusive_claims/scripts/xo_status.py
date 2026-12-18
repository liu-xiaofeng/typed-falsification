#!/usr/bin/env python3
"""XO: are all results present? Counts only (no decision is read).
usage: xo_status.py            -> table present/expected; exit 0 if everything is present, 1 otherwise
       xo_status.py --work ad  -> exit 0 if work is left for serving profile ad (xn likewise), 3 if none
"""
import json
import sys
from pathlib import Path

XO = Path(__file__).resolve().parents[1]
PROFILE_DOMS = {"ad": ("ad",), "xn": ("soc", "gen", "nh")}


def units(fn):
    return [json.loads(l) for l in open(XO / "units" / fn)]


def typed(exp, fn, doms=None):
    U = [u for u in units(fn) if doms is None or u["dom"] in doms]
    return sum((XO / "typed/runs" / exp / f"{u['unit_id']}.json").exists() for u in U), len(U)


def runs(exp):
    J = [json.loads(l) for l in open(XO / "results" / exp / "jobs.jsonl")]
    return sum(Path(j["out_json"]).exists() for j in J), len(J)


TYPED = [("A1_q38_new", "units_new.jsonl"), ("A1x_q38_new", "units_new.jsonl"), ("A1x_q38_all", "units_all.jsonl")]
OS = [f"xo_q38_os_{d}" for d in ("ad", "soc", "gen", "nh")]
PP = [f"xo_q38_pp_{d}" for d in ("ad", "soc", "gen", "nh")]


def work(profile):
    doms = PROFILE_DOMS[profile]
    left = sum(n - k for k, n in (typed(e, f, doms) for e, f in TYPED))
    exps = [f"xo_q38_pp_{d}" for d in doms] + (OS if profile == "xn" else [])
    left += sum(n - k for k, n in map(runs, exps))
    return left


if __name__ == "__main__":
    if "--work" in sys.argv:
        sys.exit(0 if work(sys.argv[sys.argv.index("--work") + 1]) else 3)
    tot_k = tot_n = 0
    for e, f in TYPED:
        k, n = typed(e, f)
        print(f"typed/runs/{e:14s} {k:5d} / {n}")
        tot_k, tot_n = tot_k + k, tot_n + n
    for e in OS + PP:
        k, n = runs(e)
        print(f"results/{e:17s} {k:5d} / {n}")
        tot_k, tot_n = tot_k + k, tot_n + n
    print("ALL PRESENT" if tot_k == tot_n else f"INCOMPLETE: {tot_n - tot_k} results missing")
    sys.exit(0 if tot_k == tot_n else 1)
