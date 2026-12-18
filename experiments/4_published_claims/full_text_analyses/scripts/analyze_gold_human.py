#!/usr/bin/env python3
"""experiments/4_published_claims/full_text_analyses (S1) human coding: rater agreement (S.L. vs F.Z., Cohen's kappa on the categorical fields) and the adjudicated
(X.L.) answers on what the abstract leaves open and what the full text fixes. Public papers only. Writes
results/gold_human_summary.txt."""
import warnings
from collections import Counter
from pathlib import Path
import pandas as pd
warnings.filterwarnings("ignore")
FT = Path(__file__).resolve().parents[1]
R = {r: pd.read_excel(FT / f"gold/returned/S1_original_analysis_{r}.xlsx", sheet_name="claims").set_index("claim_id")
     for r in ("SL", "FZ", "XL")}
g = pd.read_csv(FT / "gold/gold_subset.csv").set_index("claim_id")
CAT = ["abstract_left_measure_open", "full_text_fixes_measure", "full_text_fixes_population", "full_text_fixes_adjustments", "confidence"]


def norm(v):
    s = str(v).strip().lower()
    for k in ("partly", "partial", "yes", "no", "high", "medium", "low"):
        if s.startswith(k):
            return "partly" if k == "partial" else k
    return "other"


def kappa(a, b):
    n = len(a); po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / n ** 2
    return po, (po - pe) / (1 - pe) if pe < 1 else float("nan")


L = []
ids = list(g.index)
for c in CAT:
    a = [norm(R["SL"].loc[i, c]) for i in ids]; b = [norm(R["FZ"].loc[i, c]) for i in ids]
    po, k = kappa(a, b)
    x = Counter(norm(R["XL"].loc[i, c]) for i in ids)
    L.append(f"{c}: raters agree {po:.2f}, kappa {k:.2f}; adjudicated {dict(x)}")
for s in ("discordant",):
    d = [i for i in ids if g.loc[i, "stratum"] == s]
    x = Counter(norm(R["XL"].loc[i, "full_text_fixes_measure"]) for i in d)
    L.append(f"discordant claims ({len(d)}): full text fixes measure {dict(x)}")
xl = R["XL"].loc[ids]
cross = Counter((norm(a), norm(b)) for a, b in zip(xl.abstract_left_measure_open, xl.full_text_fixes_measure))
L.append(f"adjudicated: (abstract leaves measure open, full text fixes measure) {dict(cross)}")
(FT / "results/gold_human_summary.txt").write_text("\n".join(L) + "\n")
print("\n".join(L))
