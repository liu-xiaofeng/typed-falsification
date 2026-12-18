#!/usr/bin/env python3
"""Secondary (prereg readings: 'A2 clearly worse than A1 on O1-O3'): paired P1 differences A2 - A1 and w30 - q38,
cluster bootstrap by source claim (B = 2000, seed 20261116). -> results/ext_P1_paired.csv"""
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
rng = np.random.default_rng(20261116)


def p1(m, a):
    D = pd.read_csv(ROOT / f"results/execP_P_{a}_{m}.csv", low_memory=False)
    D["ok"] = D.verdict.isin(["exact", "adjust_superset"])
    return D.groupby("para_id").agg(ok=("ok", "all"), src=("src_id", "first"), op=("op", "first"))


rows = []
for lab, (x, y) in {"q38 A2 - A1": (("q38", "A2"), ("q38", "A1")), "w30 A2 - A1": (("w30", "A2"), ("w30", "A1")),
                    "w30 - q38 (A1)": (("w30", "A1"), ("q38", "A1")), "w30 - q38 (A2)": (("w30", "A2"), ("q38", "A2"))}.items():
    X, Y = p1(*x), p1(*y)
    for sub, mask in (("all", X.op.notna()), ("O1-O3", X.op.isin(["O1", "O2", "O3"])), ("O4-O8", ~X.op.isin(["O1", "O2", "O3"]))):
        d = (X.ok.astype(float) - Y.ok.astype(float))[mask]
        src = X.src[mask]
        g = d.groupby(src)
        sums, ns = g.sum().values, g.size().values
        k = len(sums)
        bs = [sums[i].sum() / ns[i].sum() for i in (rng.integers(0, k, k) for _ in range(2000))]
        rows.append(dict(contrast=lab, subset=sub, n=int(mask.sum()), diff=d.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5)))
R = pd.DataFrame(rows)
R.to_csv(ROOT / "results/ext_P1_paired.csv", index=False)
print(R.round(3).to_string(index=False))
