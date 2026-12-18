#!/usr/bin/env python3
"""Human round 2, AMENDMENT H2-A1 (2026-12-07, written before any annotation exists): secondary endpoint S9.

S9 asks what the human check implies for the audit (pre-submission review, consensus concern S1). Among the audit claims in
the sample that the frozen audit could test outside their source cohorts (ST1 testable, discovered_prespecified yes/no):
  S9a share discovered among claims whose 2-of-3 MAJORITY record equals the curated record (strict, frozen A1c scorer);
  S9b share discovered among the other claims (majority record differs, or no majority);
  S9c the same split for 'at least 2 of 3 annotators individually correct';
with Clopper-Pearson and PMID-cluster bootstrap intervals (seed 20261121) and the difference S9a - S9b (cluster bootstrap).
The frozen audit is not re-run and no curated record changes; S9 is descriptive and enters no reading.
It imports the frozen analyze_round2.py (not modified) and reads only claim text, records and the public ST1 table.
usage: analyze_round2_A1.py            (real annotations; runs/H2_*)
       analyze_round2_A1.py --mock     (code check on the existing runs/MOCK of analyze_round2.py --mock)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
H2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(H2 / "scripts"))
import analyze_round2 as ar  # noqa: E402  (frozen; sets the import paths of the A1c scorer)

P3 = ar.P3
SEED = ar.SEED


def boot_diff(a, b, ca, cb, rng, reps=2000):
    """Cluster bootstrap (PMID) of mean(a) - mean(b) over the union of clusters."""
    da = pd.DataFrame({"y": np.asarray(a, float), "c": list(ca), "g": 1})
    db = pd.DataFrame({"y": np.asarray(b, float), "c": list(cb), "g": 0})
    d = pd.concat([da, db])
    cl = d.c.unique()
    groups = {c: d[d.c == c] for c in cl}
    out = []
    for _ in range(reps):
        s = pd.concat([groups[c] for c in rng.choice(cl, len(cl), replace=True)])
        x, y = s[s.g == 1].y, s[s.g == 0].y
        if len(x) and len(y):
            out.append(x.mean() - y.mean())
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def s9(base: Path, tag: str):
    rng = np.random.default_rng(SEED)
    key = json.load(open(H2 / "private/KEY_round2.json"))
    by = ar.load_claims()
    items = key["items"]
    F_ids = [v["claim_id"] for v in items.values() if v["set"] == "F"]
    L_ids = [v["claim_id"] for v in items.values() if v["set"] != "F"]
    ann = [a for a in ar.ANN if (base / f"H2_{a}").is_dir()]
    if not (base / "H2_MAJ").is_dir() or len(ann) < 2:
        print("S9 needs the majority set and at least two annotators")
        return
    rel = lambda w: str(Path("..") / "human_round2" / base.relative_to(H2) / f"H2_{w}")  # noqa: E731

    def t_scores(w):
        sf, sl = ar.score_set([by[c] for c in F_ids], rel(w)), ar.score_set([by[c] for c in L_ids], rel(w))
        t = pd.concat([sf[sf.cls == "T"], sl[sl.cls == "T"]])
        return t.set_index("claim_id")

    maj = t_scores("MAJ")
    indiv = {a: t_scores(a).correct for a in ann}
    st1 = pd.read_csv(P3 / "paper/supplementary/ST1_claims.csv", dtype=str)
    disc = dict(zip(st1.claim_id, st1.discovered_prespecified))
    T = maj[["correct", "pmid"]].copy()
    T["n_ok"] = sum(indiv[a].reindex(T.index).fillna(False).astype(bool).astype(int) for a in ann)
    T["discovered"] = [disc.get(c) for c in T.index]
    T = T[T.discovered.isin(["yes", "no"])]
    T["d"] = T.discovered.eq("yes")
    L = [f"S9 ({tag}; AMENDMENT H2-A1): audit discoveries by human confirmation of the curated record; "
         f"{len(T)} sampled audit claims testable outside their source cohorts", ""]
    rows = []
    for label, mask in (("majority record = curated", T.correct.astype(bool)),
                        (">= 2 of 3 annotators individually correct", T.n_ok >= 2)):
        a, b = T[mask], T[~mask]
        for part, sub in (("confirmed", a), ("not confirmed", b)):
            p = ar.ae.prop(sub.d, sub.pmid, rng)
            rows.append(dict(split=label, part=part, **p))
            L.append(f"  {label:42s} {part:13s} {p['k']}/{p['n']} = {p['rate']:.3f} "
                     f"[CP {p['cp_lo']:.3f}, {p['cp_hi']:.3f}]")
        lo, hi = boot_diff(a.d, b.d, a.pmid, b.pmid, rng)
        L.append(f"  {label:42s} difference confirmed - not confirmed {a.d.mean() - b.d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
    L.append("  Descriptive; enters no reading; the frozen audit is not re-run and no curated record changes.")
    sfx = "_MOCK" if tag == "MOCK" else ""
    (H2 / "results" / f"H2_S9{sfx}.txt").write_text("\n".join(L) + "\n")
    pd.DataFrame(rows).to_csv(H2 / "results" / f"H2_S9{sfx}.csv", index=False)
    print("\n".join(L))


if __name__ == "__main__":
    if "--mock" in sys.argv:
        s9(H2 / "runs/MOCK", "MOCK")
    else:
        s9(H2 / "runs", "REAL")
