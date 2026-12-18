#!/usr/bin/env python3
"""E2 mechanism analysis (aggregates only). Needs results/summary_runs.csv + summary_subtests.csv from analyze.py.

For every implemented sub-test of an E2 run: did it use the test the hypothesis IMPLIES?
  F1 (X independent of Z): the driver Z appears in the executed code next to X (an adjusted model)
  F2 (A stronger than B):  both A and B appear in the executed code (a comparison)
  F3 (modification by M):  an interaction term is detected in the executed code
For each FALSE rejection (primary structured nulls), the crossing sub-test (the one that took E over 10) is classified:
  unsupported_p   p not among numbers printed by executed code
  implied_missing implied test not used (marginal / single-region / subgroup-only evidence)
  implied_used    implied test used, still small p (chance, or a flawed version of the right test)
Prints per arm x family: Type-I (Clopper-Pearson), share of crossing tests per class, and the base rate of
"implied test used" over all implemented sub-tests (enrichment check).
usage: e2_mechanisms.py e2_q38 e2_w30
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
T = {t["tpl_id"]: t for t in json.load(open(ROOT / "scripts/e2/hypotheses_e2.json"))}
MODBASE = {"amyloid_pos": "amyloid_cortical_composite_suvr", "apoe4_carrier": "apoe4_count", "female": "sex", "age75": "age"}


def cp(k, n):
    return (stats.beta.ppf(.025, k, n - k + 1) if k else 0.0, stats.beta.ppf(.975, k + 1, n - k) if k < n else 1.0)


def implied(row):
    t = T[row.hyp_id]
    used = set(str(row.cols_used or "").split(";"))
    if t["family"] == "F1":
        return t["z"] in used and t["x"] in used
    if t["family"] == "F2":
        return t["a"] in used and t["b"] in used
    return bool(row.interaction_term) and t["x"] in used and MODBASE[t["m"]] in used


def main(exps):
    R = pd.read_csv(ROOT / "results/summary_runs.csv")
    S = pd.read_csv(ROOT / "results/summary_subtests.csv")
    out = []
    for e in exps:
        r = R[R.exp == e].copy()
        # family / truth / primary / wording from the templates (timeout stubs do not carry them)
        r["family"] = r.hyp_id.map(lambda h: T[h]["family"])
        r["truth"] = r.hyp_id.map(lambda h: bool(T[h]["truth"]))
        r["primary"] = r.hyp_id.map(lambda h: bool(T[h]["primary"]))
        r["wording"] = [T[h]["wording_by_seed"][str(int(sd))] for h, sd in zip(r.hyp_id, r.perm)]
        s = S[(S.exp == e) & (S.status == "success") & S.p.notna()].copy()
        if not len(r):
            continue
        s["implied"] = s.apply(implied, axis=1)
        s = s.sort_values(["run_id", "attempt"])
        for fam in ["F1", "F2", "F3"]:
            rf = r[(r.family == fam) & ~r.truth & r.primary.astype(bool)]
            k, n = int(rf.res.sum()), len(rf)
            lo, hi = cp(k, n)
            sf = s[s.run_id.isin(rf.run_id)]
            # crossing sub-test of each false rejection
            cls = []
            for rid in rf[rf.res].run_id:
                g = sf[sf.run_id == rid]
                p = g.p.clip(1e-12, 1).to_numpy()
                cum = np.cumprod(0.5 * p ** -0.5)
                if not len(g):
                    continue
                c = g.iloc[int(np.argmax(cum >= 10)) if (cum >= 10).any() else len(g) - 1]
                cls.append("unsupported_p" if c.p_in_output is False or c.p_in_output == "False" else
                           ("implied_used" if c.implied else "implied_missing"))
            cls = pd.Series(cls, dtype=object)
            rt = r[(r.family == fam) & r.truth]
            out.append(dict(exp=e, family=fam, n_null=n, false_rej=k, typeI=k / n if n else np.nan, ci=f"[{lo:.3f}, {hi:.3f}]",
                            implied_base=round(sf.implied.mean(), 3) if len(sf) else np.nan,
                            crossing_implied_missing=int((cls == "implied_missing").sum()),
                            crossing_implied_used=int((cls == "implied_used").sum()), crossing_unsupported=int((cls == "unsupported_p").sum()),
                            power=round(rt.res.mean(), 3) if len(rt) else np.nan, n_true=len(rt)))
        for w in ["explicit", "implicit"]:
            rw = r[~r.truth & r.primary.astype(bool) & (r.wording == w)]
            k, n = int(rw.res.sum()), len(rw)
            lo, hi = cp(k, n)
            out.append(dict(exp=e, family=f"all · {w}", n_null=n, false_rej=k, typeI=k / n if n else np.nan, ci=f"[{lo:.3f}, {hi:.3f}]"))
        rp = r[~r.truth & r.primary.astype(bool)]
        k, n = int(rp.res.sum()), len(rp)
        lo, hi = cp(k, n)
        out.append(dict(exp=e, family="ALL primary", n_null=n, false_rej=k, typeI=k / n, ci=f"[{lo:.3f}, {hi:.3f}]"))
        rr = r[~r.truth & ~r.primary.astype(bool)]
        if len(rr):
            k, n = int(rr.res.sum()), len(rr)
            lo, hi = cp(k, n)
            out.append(dict(exp=e, family="F2 reverse (secondary)", n_null=n, false_rej=k, typeI=k / n, ci=f"[{lo:.3f}, {hi:.3f}]"))
    D = pd.DataFrame(out)
    D.to_csv(ROOT / "results/e2_mechanisms.csv", index=False)
    pd.set_option("display.width", 250)
    print(D.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main(sys.argv[1:])
