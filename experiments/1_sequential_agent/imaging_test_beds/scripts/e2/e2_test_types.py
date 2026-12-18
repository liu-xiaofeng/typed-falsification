#!/usr/bin/env python3
"""E2: which kind of test did the agent run? Classified from the sub-test PROPOSAL text (the agent's own description of
its falsification test), by keyword rules; counts only.
  F2 specificity  : 'comparison' (compares the two regions: difference / Steiger / versus / stronger than ...) vs
                    'single region' (an association test of one region)
  F3 modification : 'interaction' (interaction / moderation / slope difference) vs 'subgroup only' (analysis within
                    one subgroup, no interaction wording)
For every model: share among ALL implemented sub-tests of false templates (base rate) and among the sub-tests that
pushed a false (primary) run over POPPER's threshold (crossing tests). Writes results/e2_test_types.csv.
usage: e2_test_types.py e2_q38 e2_w30
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
T = {t["tpl_id"]: t for t in json.load(open(ROOT / "scripts/e2/hypotheses_e2.json"))}
COMP = re.compile(r"differ|compar|steiger|fisher'?s? z|z-test for (?:two|dependent|correlated)|versus|\bvs\.?\b|stronger than|"
                  r"greater than|larger than|contrast|exceed|relative (?:strength|magnitude)|dominan", re.I)
INTER = re.compile(r"interaction|moderat|effect modif|differ\w* (?:in|between) (?:the )?(?:slope|association|effect)|"
                   r"heterogeneity of (?:slope|effect)|slope difference|chow", re.I)
SUB = re.compile(r"\bamong\b|\bwithin\b|only in|subgroup|stratif|restricted to|subset of|in (?:APOE|amyloid|women|men|"
                 r"participants aged|carriers|non-carriers)", re.I)


def kind(fam, txt):
    if fam == "F2":
        return "comparison" if COMP.search(txt) else "single region"
    return "interaction" if INTER.search(txt) else ("subgroup only" if SUB.search(txt) else "other")


def main(exps):
    S = pd.read_csv(ROOT / "results/summary_subtests.csv")
    R = pd.read_csv(ROOT / "results/summary_runs.csv")
    rows = []
    for e in exps:
        s = S[(S.exp == e) & (S.status == "success") & S.p.notna()].copy()
        s["fam"] = s.hyp_id.map(lambda h: T[h]["family"])
        s["false_primary"] = s.hyp_id.map(lambda h: (not T[h]["truth"]) and T[h]["primary"])
        r = R[R.exp == e]
        for fam in ["F2", "F3"]:
            sf = s[(s.fam == fam) & s.false_primary].copy()
            sf["kind"] = [kind(fam, t) for t in sf.proposal.fillna("")]
            base = sf.kind.value_counts(normalize=True)
            cross = []
            rej = r[r.hyp_id.map(lambda h: T[h]["family"] == fam and (not T[h]["truth"]) and T[h]["primary"]) & r.res]
            for rid in rej.run_id:
                g = sf[sf.run_id == rid].sort_values("attempt")
                if not len(g):
                    continue
                p = g.p.clip(1e-12, 1).to_numpy()
                cum = np.cumprod(0.5 * p ** -0.5)
                cross.append(g.kind.iloc[int(np.argmax(cum >= 10)) if (cum >= 10).any() else len(g) - 1])
            cc = pd.Series(cross).value_counts()
            for k in sorted(set(base.index) | set(cc.index)):
                rows.append(dict(exp=e, family=fam, kind=k, base_share=round(base.get(k, 0.0), 3), n_base=len(sf),
                                 crossing_n=int(cc.get(k, 0)), crossing_total=len(cross)))
    D = pd.DataFrame(rows)
    D.to_csv(ROOT / "results/e2_test_types.csv", index=False)
    print(D.to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:])
