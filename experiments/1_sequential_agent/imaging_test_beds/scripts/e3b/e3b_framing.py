#!/usr/bin/env python3
"""EXPLORATORY (written after unblinding E3b, not pre-registered). Does the agent frame sub-tests with the claim as the
NULL ("falsification inversion")? POPPER's proposal prompt asks for "a p-value that measures the evidence to falsify the
main hypothesis", while POPPER's E-value aggregation treats every small sub-test p as support FOR the hypothesis.

For every implemented sub-test (full proposal text from logs/<exp>/<run>/subtests.jsonl), split the agent's own
"Null sub-hypothesis h_0" and "Alternate sub-hypothesis h_1" statements and classify the framing by where the negation /
absence statement sits:
  standard : h_0 states absence / the claim's negation, h_1 does not  (small p = evidence FOR the claim, as POPPER assumes)
  inverted : h_1 states absence / the claim's negation, h_0 does not  (small p = evidence AGAINST the claim)
  unclear  : neither or both, or a statement missing
Cross-tabulated with the sub-test p (S true claims: p > 0.9 vs p <= 0.0025) and with run outcomes. Counts only (DUA).
usage: e3b_framing.py e3_q38 e3b_q38 ...   -> results/e3b_framing.csv
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(next(p for p in ROOT.parents if (p / "shared/paths.py").exists()) / "shared"))
from paths import resolve_str  # noqa: E402

H0 = re.compile(r"null sub-?hypothes[ie]s(?:\s*\(?h_?0\)?)?\s*[:\-]?(.*?)(?=alternat\w*\s+sub-?hypothes|\Z)", re.I | re.S)
H1 = re.compile(r"alternat\w*\s+sub-?hypothes[ie]s(?:\s*\(?h_?1\)?)?\s*[:\-]?(.*?)(?=\n\s*(?:\(?\d\)|#|\*\*[A-Z])|\Z)", re.I | re.S)
NEG = re.compile(r"\b(no|not|none|zero|null|independent|unrelated|absent|absence|equal(?:s)?\s+(?:to\s+)?(?:0|zero)|"
                 r"no stronger|not stronger|weaker|does ?n[o']t|is ?n[o']t|cannot|fail(?:s)? to)\b|=\s*0\b|≤|>=\s*0|<=", re.I)


def frame(text):
    m0, m1 = H0.search(text), H1.search(text)
    if not (m0 and m1):
        return "unclear"
    h0, h1 = m0.group(1)[:600], m1.group(1)[:600]
    n0, n1 = bool(NEG.search(h0)), bool(NEG.search(h1))
    if n0 and not n1:
        return "standard"
    if n1 and not n0:
        return "inverted"
    return "unclear"


def main(exps):
    R = pd.read_csv(ROOT / "results/summary_runs.csv", low_memory=False)
    rows = []
    for exp in exps:
        for f in sorted((ROOT / "results" / exp).glob("e3*.json")):
            r = json.load(open(f))
            seg = Path(resolve_str(r["logdir"])) / "subtests.jsonl"
            if not seg.exists():
                continue
            for k, line in enumerate(open(seg)):
                s = json.loads(line)
                if s.get("status") != "success":
                    continue
                p = float(s["p_val"]) if s.get("p_val") not in (None, "") else np.nan
                rows.append(dict(exp=exp, run_id=r["run_id"], family=r["family"], truth=bool(r["truth"]), f=r.get("f"),
                                 res=bool(r["res"]), k=k, p=p, framing=frame(s.get("proposal") or "")))
    D = pd.DataFrame(rows)
    out = []
    for (exp, fam, truth), g in D.groupby(["exp", "family", "truth"]):
        if fam == "S":
            g = g[g.f >= 0.5]
        tag = f"{exp} {fam} {'true' if truth else 'false'}"
        out.append(dict(group=tag, view="framing share (all sub-tests)", n=len(g),
                        **{c: round((g.framing == c).mean(), 3) for c in ("standard", "inverted", "unclear")}))
        for fr in ("standard", "inverted", "unclear"):
            x = g[g.framing == fr]
            if len(x):
                out.append(dict(group=tag, view=f"{fr}: p distribution", n=len(x), p_le_0025=round((x.p <= 0.0025).mean(), 3),
                                p_gt_09=round((x.p > 0.9).mean(), 3), median_p=float(x.p.median())))
    O = pd.DataFrame(out)
    O.to_csv(ROOT / "results/e3b_framing.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_rows", 200):
        print(O.to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:])
