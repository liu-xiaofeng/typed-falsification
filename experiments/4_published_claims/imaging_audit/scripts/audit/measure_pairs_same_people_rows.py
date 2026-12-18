#!/usr/bin/env python3
"""Per-pair rows of CB-P (2026-12-17, NMI round: Supplementary Table 6 gets a pair index so that the 13 of 60 discordant
pairs of Fig. 5g can be traced). Identical computation to measure_pairs_same_people.py (copied, not changed); it additionally
writes one row per pair (claim, the two readings, blocks, e-values and decisions; no person-level values) and checks that the
counts equal the saved aggregate file, which it does not overwrite.
Original docstring follows.
CB-P (exploratory, 2026-12-14): the CDR-SB / MMSE pairs of common_blocks.py, re-tested on the same people.
For every pair of readings of one claim that differ only in the outcome (slope of CDR-SB versus slope of MMSE) and every
cohort-tracer block that the two readings share in the corrected audit, both readings are re-tested with the frozen
test (typed_core.execute through exec_core) on the people of the block who have BOTH slopes; a block is kept for a pair
only if both readings are eligible on these people. Reading e-value = product of the mixture-LR e-values over the kept
blocks; decision = the threshold of the main reading-level e-BH (parametric P values), held fixed.
Check first: the tests of the audit are reproduced on the full blocks (largest absolute difference in P is printed).
Person-level data are read only inside this job; the output is counts only.
Writes results/audit_sv/CB_measure_pairs_same_people.txt and .csv.   usage: measure_pairs_same_people.py"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
F3 = Path(__file__).resolve().parents[2]                    # experiments/4_published_claims/imaging_audit (person-level tables live here)
sys.path.insert(0, str(F3 / "scripts/audit"))
import run_audit as RA  # noqa: E402  (sets the import paths of exec_core / typed_core / evalues)
import common_blocks as CB  # noqa: E402  (corrected audit: results/audit_sv)

ec, tc, ev = RA.ec, RA.tc, RA.ev
YC, YM = "cdr_sb_slope_per_year", "mmse_slope_per_year"


def main():
    T, R, ok, C = CB.load("CONF_confirmed")                 # corrected audit
    S, b = CB.structure(ok)
    P = CB.pairs_table(R, b)
    m, nd = len(R), int(R.disc_read.sum())
    thr = m / (CB.Q * nd)
    D = RA.tables("CONF")
    cols = list(D.columns)
    recs = {(cid, k): rec for cid, pmid, k, rec, src in RA.items("confirmed")}
    ptab = ok.set_index(["claim_id", "reading", "chunk"]).p
    ntab = ok.set_index(["claim_id", "reading", "chunk"]).n
    lab_cache, rows, maxdiff, nfull, nsame = {}, [], 0.0, 0, 0
    for r in P.itertuples():
        sc = tc.compile_record(recs[(r.claim_id, r.reading_c)], "A1", cols)
        sm = tc.compile_record(recs[(r.claim_id, r.reading_m)], "A1", cols)
        key = json.dumps(sorted(ec.families(sc)))
        assert key == json.dumps(sorted(ec.families(sm)))
        if key not in lab_cache:
            lab_cache[key] = ec.chunk(sc, D)
        lab = lab_cache[key]
        ec_, em_, kept, same_n = 1.0, 1.0, 0, True
        for ch in sorted(r.share):
            g = D[lab.eq(ch).to_numpy()]
            for sp, k in ((sc, r.reading_c), (sm, r.reading_m)):          # reproduction check on the full block
                p0 = float(tc.execute(sp, g)["p"])
                maxdiff = max(maxdiff, abs(p0 - float(ptab[(r.claim_id, k, ch)])))
            g2 = g[pd.to_numeric(g[YC], errors="coerce").notna() & pd.to_numeric(g[YM], errors="coerce").notna()]
            if not (ec.sample(sc, g2)["eligible"] and ec.sample(sm, g2)["eligible"]):
                continue
            try:
                rc, rm = tc.execute(sc, g2), tc.execute(sm, g2)
            except Exception:  # noqa: BLE001  (not estimable on the common people)
                continue
            kept += 1
            same_n &= rc["n"] == rm["n"]
            nfull += int(ntab[(r.claim_id, r.reading_c, ch)]) + int(ntab[(r.claim_id, r.reading_m, ch)])
            nsame += int(rc["n"]) + int(rm["n"])
            ec_ *= float(ev.e_mixlr(np.array([float(rc["p"])]), np.array([rc["n"]]))[0])
            em_ *= float(ev.e_mixlr(np.array([float(rm["p"])]), np.array([rm["n"]]))[0])
        rows.append(dict(kept=kept, shared=len(r.share), same_n=same_n, c=ec_ >= thr if kept else None, m=em_ >= thr if kept else None,
                         c0=bool(r.disc_read_c), m0=bool(r.disc_read_m),
                         claim_id=r.claim_id, reading_c=int(r.reading_c), reading_m=int(r.reading_m),
                         log10_e_c=float(np.log10(ec_)) if kept else None, log10_e_m=float(np.log10(em_)) if kept else None))
    X = pd.DataFrame(rows)
    E = X[X.kept > 0]
    c, mm = E.c.astype(bool), E.m.astype(bool)
    L = ["CB-P CDR-SB versus MMSE slope pairs on the same people (exploratory, 2026-12-14; parametric P values; counts only)",
         f"  reproduction of the audit's tests on the full shared blocks: largest |P difference| {maxdiff:.2e}",
         f"  pairs {len(X)}; pairs with at least one shared block in which both readings are eligible on the people with both "
         f"slopes {len(E)}; shared blocks kept {int(X.kept.sum())} of {int(X.shared.sum())}; pairs with the same n for both tests in "
         f"every kept block {int(E.same_n.sum())}",
         f"  people-tests kept: {nsame} of {nfull} on the kept blocks ({nsame / max(nfull, 1):.3f})",
         f"  main analysis, all {len(X)} pairs: both {int((X.c0 & X.m0).sum())}, neither {int((~X.c0 & ~X.m0).sum())}, CDR-SB only "
         f"{int((X.c0 & ~X.m0).sum())}, MMSE only {int((X.m0 & ~X.c0).sum())}",
         f"  main analysis, the {len(E)} evaluable pairs: both {int((E.c0 & E.m0).sum())}, neither {int((~E.c0 & ~E.m0).sum())}, CDR-SB only "
         f"{int((E.c0 & ~E.m0).sum())}, MMSE only {int((E.m0 & ~E.c0).sum())}",
         f"  same people, main threshold (e >= {thr:.2f}): both {int((c & mm).sum())}, neither {int((~c & ~mm).sum())}, CDR-SB only "
         f"{int((c & ~mm).sum())}, MMSE only {int((mm & ~c).sum())} (agree {int((c == mm).sum())}/{len(E)})"]
    od = F3 / "results/audit_sv"
    agg = pd.read_csv(od / "CB_measure_pairs_same_people.csv").set_index("item").k
    got = {"pairs": len(X), "evaluable pairs": len(E), "same people: both supported": int((c & mm).sum()),
           "same people: neither": int((~c & ~mm).sum()), "same people: CDR-SB only": int((c & ~mm).sum()),
           "same people: MMSE only": int((mm & ~c).sum())}
    assert all(int(agg[k]) == v for k, v in got.items()), (got, agg.to_dict())
    X = X.sort_values(["claim_id", "reading_c"]).reset_index(drop=True)
    X.insert(0, "pair_id", [f"SP{i:02d}" for i in range(1, len(X) + 1)])
    X.rename(columns={"c0": "supported_cdr_sb_main", "m0": "supported_mmse_main", "c": "supported_cdr_sb_same_people",
                      "m": "supported_mmse_same_people", "shared": "shared_blocks", "kept": "kept_blocks"}
             ).to_csv(od / "CB_measure_pairs_same_people_pairs.csv", index=False)
    L.append(f"  per-pair rows written: {len(X)} (checked against CB_measure_pairs_same_people.csv)")
    print("\n".join(L))


if __name__ == "__main__":
    main()
