#!/usr/bin/env python3
"""Derive A1-compatible run files from A1c runs so that the FROZEN Part P executor (scripts/exec_P.py) can execute them
unchanged (prereg provenance/prespecified_A1c.txt §P). For every runs/<exp>/<unit>.json of an A1c run:
  - status ok with ONE alternative  -> record = that single expansion (without "assumptions"), arm "A1", status ok;
  - status ok with >1 alternatives -> status "multi_alt" (exec_P treats it like an invalid record: counted as a typing
    failure for P1 and never rejects for P2) -- pre-specified conservative rule;
  - untypable / invalid             -> copied unchanged.
Writes runs/<exp>x/ (e.g. runs/P_A1cx_q38). No data are read.
usage: a1c_derive.py P_A1c_q38 [P_A1c_w30 ...]"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import lit_gold as lg  # noqa: E402


def main(exps):
    for exp in exps:
        src = ROOT / "runs" / exp
        dst = ROOT / "runs" / (exp.replace("_A1c_", "_A1cx_"))
        assert dst != src
        dst.mkdir(parents=True, exist_ok=True)
        st = Counter()
        for f in sorted(src.glob("*.json")):
            r = json.load(open(f))
            if r["status"] == "ok":
                alts = lg.expand(r["record"])
                if len(alts) == 1:
                    rec = {k: v for k, v in alts[0].items() if k != "assumptions"}
                    r = {**r, "record": rec, "arm": "A1", "derived_from": exp}
                else:
                    r = {**r, "status": "multi_alt", "arm": "A1", "derived_from": exp}
            else:
                r = {**r, "arm": "A1", "derived_from": exp}
            st[r["status"]] += 1
            json.dump(r, open(dst / f.name, "w"))
        print(f"{exp} -> {dst.name}: {dict(st)}")


if __name__ == "__main__":
    main(sys.argv[1:])
