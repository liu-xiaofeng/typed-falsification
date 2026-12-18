"""VAL-S sensitivity (amendment S-V1 of prespecified_Fig3.txt): E1 of the prespecified audit (CONF_confirmed) recomputed
with the adjudicator-confirmed MISSED cohorts (results/VAL_S_confirmed_missed.json) treated as source cohorts of the
affected papers' claims, i.e. their chunks removed from those claims' tests. Same aggregation as
experiments/4_published_claims/imaging_audit/scripts/audit/analyze_audit.py (reading e = product over eligible non-source chunks, claim e = minimum over
testable readings, e-BH q 0.10 over testable claims). Post hoc; reported beside the prespecified value. Aggregates only.
usage: python val_source_sensitivity.py [name, default CONF_confirmed]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

VAL = Path(__file__).resolve().parents[1]
F3 = VAL.parents[2] / "experiments/4_published_claims/imaging_audit"
sys.dont_write_bytecode = True
sys.path.insert(0, str(F3 / "scripts/stats"))
sys.path.insert(0, str(F3 / "scripts/audit"))
import evalues as ev  # noqa: E402
from analyze_audit import Q, SEED, cluster_boot, cp, readings  # noqa: E402


def e1(T, rng):
    R, _ = readings(T)
    C = R.groupby(["claim_id", "pmid"]).agg(e=("e", "min")).reset_index()
    C["disc"] = ev.ebh(C.e.to_numpy(), Q)
    k, n = int(C.disc.sum()), len(C)
    lo, hi = cp(k, n)
    blo, bhi = cluster_boot(C.disc, C.pmid, rng)
    return C, k, n, (lo, hi), (blo, bhi)


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "CONF_confirmed"
    T = pd.read_csv(F3 / f"results/audit/{name}_tests.csv", dtype={"pmid": str})
    conf = {(str(p), c) for p, c in json.load(open(VAL / "results/VAL_S_confirmed_missed.json"))}
    C0, k0, n0, ci0, b0 = e1(T, np.random.default_rng(SEED))
    T1 = T.copy()
    hit = T1.apply(lambda r: (r.pmid, r.cohort) in conf, axis=1)
    newly = hit & ~T1.source
    T1.loc[hit, "source"] = True
    C1, k1, n1, ci1, b1 = e1(T1, np.random.default_rng(SEED))
    aff = set(T1.claim_id[newly])
    m = C0.merge(C1, on=["claim_id", "pmid"], how="outer", suffixes=("_0", "_1"), indicator=True)
    lost = int(((m._merge == "both") & m.disc_0 & ~m.disc_1.astype(bool)).sum())
    gained = int(((m._merge == "both") & ~m.disc_0.astype(bool) & m.disc_1.astype(bool)).sum())
    untestable = int((m._merge == "left_only").sum())
    L = [f"VAL-S E1 sensitivity ({name}): {len(conf)} confirmed MISSED pairs in {len({p for p, _ in conf})} papers; "
         f"tests newly treated as source {int(newly.sum())} (eligible {int((newly & T1.eligible).sum())}); claims affected "
         f"{len(aff)}",
         f"  prespecified: E1 {k0}/{n0} = {k0 / n0:.3f} [CP {ci0[0]:.3f}, {ci0[1]:.3f}; cluster-bootstrap {b0[0]:.3f}, {b0[1]:.3f}]",
         f"  sensitivity:  E1 {k1}/{n1} = {k1 / n1:.3f} [CP {ci1[0]:.3f}, {ci1[1]:.3f}; cluster-bootstrap {b1[0]:.3f}, {b1[1]:.3f}]",
         f"  claims no longer testable {untestable}; discovered -> not {lost}; not -> discovered {gained} "
         f"(e-BH is joint, so unaffected claims can change)"]
    out = VAL / f"results/VAL_S_E1_sensitivity_{name}.txt"
    out.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
