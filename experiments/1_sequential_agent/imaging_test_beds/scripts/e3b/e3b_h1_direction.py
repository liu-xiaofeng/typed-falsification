#!/usr/bin/env python3
"""EXPLORATORY (after unblinding E3b; not pre-registered). Keyword classification of the DIRECTION the agent states in
its own alternative sub-hypothesis h_1, crossed with the p-value its code returned. Counts only (DUA).
  S (f >= 0.50): h_1 says "positive" vs "negative" (correct: E3 slope coding = negative; E3b decline coding = positive)
  T: which region h_1 names first next to a comparative, and the sign words used
usage: e3b_h1_direction.py e3_q38 e3b_q38 [e3_w30 e3b_w30]  -> results/e3b_h1_direction.csv"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import e3b_framing as F  # noqa: E402
from paths import resolve_str  # noqa: E402

ROOT = HERE.parents[1]
POS = re.compile(r"\bpositive(ly)?\b|\b(greater|larger|faster|more)\s+(annual\s+)?(MMSE\s+)?decline|beta\s*>\s*0|β\s*>\s*0|"
                 r"coefficient\s*>\s*0|>\s*0\b", re.I)
NEG = re.compile(r"\bnegative(ly)?\b|more negative|beta\s*<\s*0|β\s*<\s*0|coefficient\s*<\s*0|<\s*0\b", re.I)
NAMES = {"T_precuneus": (("isthmus",), ("precuneus",)), "T_hippocampus": (("amygdala",), ("hippocamp",))}
COMP = re.compile(r"strong|great|larg|more|exceed|>|higher|bigger", re.I)
CORRECT = {"e3": "negative", "e3b": "positive"}


def main(exps):
    rows = []
    for exp in exps:
        for f in sorted((ROOT / "results" / exp).glob("e3*.json")):
            r = json.load(open(f))
            if r["family"] == "R" or (r["family"] == "S" and r["f"] < 0.5):
                continue
            seg = Path(resolve_str(r["logdir"])) / "subtests.jsonl"
            if not seg.exists():
                continue
            for line in open(seg):
                s = json.loads(line)
                if s.get("status") != "success":
                    continue
                m1 = F.H1.search(s.get("proposal") or "")
                h1 = (m1.group(1)[:600] if m1 else "")
                pos, neg = bool(POS.search(h1)), bool(NEG.search(h1))
                sign = "positive" if pos and not neg else "negative" if neg and not pos else "both/none"
                order = ""
                if r["family"] == "T":
                    jn, kn = NAMES[r["world"]]
                    lo = h1.lower()
                    ij = min([lo.find(n) for n in jn if n in lo] or [-1])
                    ik = min([lo.find(n) for n in kn if n in lo] or [-1])
                    order = "one/none named" if (ij < 0 or ik < 0 or not COMP.search(lo)) else ("j first" if ij < ik else "k first")
                p = float(s["p_val"]) if s.get("p_val") not in (None, "") else np.nan
                task = "e3b" if exp.startswith("e3b") else "e3"
                rows.append(dict(exp=exp, family=r["family"], claim=("true" if r["truth"] else "false"), sign=sign,
                                 sign_vs_coding=("correct" if sign == CORRECT[task] else "wrong" if sign != "both/none" else "none"),
                                 order=order, p=p))
    D = pd.DataFrame(rows)
    agg = dict(n=("p", "size"), p_le_0025=("p", lambda p: (p <= 0.0025).mean()), p_gt_09=("p", lambda p: (p > 0.9).mean()))
    out = []
    for keys in (["exp", "family", "claim", "sign_vs_coding"], ["exp", "family", "claim", "order"]):
        g = D[D.family.eq("T")] if "order" in keys else D
        t = g.groupby(keys).agg(**agg).reset_index()
        t["n_share"] = t.n / t.groupby(keys[:-1]).n.transform("sum")
        t["by"] = keys[-1]
        out.append(t.rename(columns={keys[-1]: "level"}))
    O = pd.concat(out).round(3)
    O.to_csv(ROOT / "results/e3b_h1_direction.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(O.to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:])
