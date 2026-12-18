#!/usr/bin/env python3
"""EXPLORATORY (after unblinding; not pre-registered). Run-to-run agreement of POPPER's verdicts between E3 and E3b
(same model, same datasets; the outcome re-coding had no detectable systematic effect in the pre-registered analysis,
so disagreement mostly reflects run-level variability). Raw agreement, Cohen's kappa (bootstrap CI over target x seed /
pair x seed clusters). Aggregates only. usage: e3b_agreement.py -> results/e3b_agreement.csv"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
Tb = {t["tpl_id"]: t for t in json.load(open(ROOT / "scripts/e3b/hypotheses_e3b.json"))}


def kappa(a, b):
    po = (a == b).mean()
    pa, pb = a.mean(), b.mean()
    pe = pa * pb + (1 - pa) * (1 - pb)
    return po, (po - pe) / (1 - pe) if pe < 1 else np.nan


def main():
    R = pd.read_csv(ROOT / "results/summary_runs.csv", low_memory=False)
    rows = []
    rng = np.random.default_rng(0)
    for m in ("q38", "w30"):
        a, b = R[R.exp.eq(f"e3_{m}")].copy(), R[R.exp.eq(f"e3b_{m}")].copy()
        b["src"] = b.hyp_id.map(lambda h: Tb[h]["src_tpl"])
        a["src"] = a.hyp_id
        for x in (a, b):
            x["seed"] = x.dataset.astype(str).str.extract(r"_s(\d+)$")[0].astype(int)
        d = b.merge(a[["src", "seed", "res"]], on=["src", "seed"], suffixes=("_b", "_a"))
        d["cl"] = d.world + "_" + d.seed.astype(str)
        for lab, sel in (("S true, f >= 0.50", d.family.eq("S")), ("T false", d.family.eq("T") & ~d.truth.astype(bool)),
                         ("T true", d.family.eq("T") & d.truth.astype(bool))):
            x = d[sel]
            ya, yb = x.res_a.astype(float).to_numpy(), x.res_b.astype(float).to_numpy()
            po, k = kappa(ya, yb)
            cls = x.cl.to_numpy()
            u = np.unique(cls)
            ks = []
            for _ in range(2000):
                pick = rng.choice(u, len(u))
                idx = np.concatenate([np.flatnonzero(cls == c) for c in pick])
                ks.append(kappa(ya[idx], yb[idx])[1])
            rows.append(dict(model=m, claims=lab, n=len(x), validated_e3=ya.mean(), validated_e3b=yb.mean(), agreement=po,
                             kappa=k, kappa_lo=np.nanpercentile(ks, 2.5), kappa_hi=np.nanpercentile(ks, 97.5)))
    O = pd.DataFrame(rows).round(3)
    O.to_csv(ROOT / "results/e3b_agreement.csv", index=False)
    print(O.to_string(index=False))


if __name__ == "__main__":
    main()
