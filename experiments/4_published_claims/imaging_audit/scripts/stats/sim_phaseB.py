#!/usr/bin/env python3
"""Fig 3 phase B simulation (no data values; only the PROJECTED design: which readings are eligible in which chunks
and the chunk sizes, from results/eligibility_D_readings.csv). Confirmatory chunk sizes are projected as D size x 1/3
(registry: D 60%, C2 20% of internal people); E cohorts are left out (conservative).
Compares the two chunk e-values (kappa calibrator vs mixture likelihood ratio) on:
  validity : all claims null (FDR = P(any discovery)) and mixed scenarios (FDR among discoveries)
  power    : share of true claims discovered, by true standardised effect d in {0.1, 0.2, 0.3}
Readings of one claim share people: within a chunk their z-statistics have correlation 0.8. One-sided z per
(reading, chunk) ~ N(d_reading sqrt(n), 1). Operationalisation-sensitive claims (one reading null, others true) are
nulls for the claim-level hypothesis.
Writes results/phaseB_sim.csv and results/phaseB_sim.txt (rule for the choice written before running: pick the
e-value with the higher mean power across d in {0.1, 0.2, 0.3} among those with FDR <= 0.10 in every scenario)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
F3 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import evalues as ev  # noqa: E402

Q, RHO, REPS, SEED = 0.10, 0.8, 400, 20261117


def design():
    E = pd.read_csv(F3 / "results/eligibility_D_readings.csv")
    E = E[E.eligible & ~E.source].copy()
    E["n_conf"] = np.maximum(10, (E.n / 3).round()).astype(int)
    claims = []
    for cid, g in E.groupby("claim_id"):
        reads = {k: gg[["chunk", "n_conf"]].to_numpy() for k, gg in g.groupby("reading")}
        claims.append((cid, reads))
    return claims


def simulate(claims, kind, d_true, pi1, sens, rng):
    """One replicate -> (n discoveries, n false discoveries, n true claims, n true discovered)."""
    m = len(claims)
    is_true = rng.random(m) < pi1
    e_claim = np.empty(m)
    for i, (_, reads) in enumerate(claims):
        ks = list(reads)
        null_k = set()
        if is_true[i] and len(ks) > 1 and rng.random() < sens:      # operationalisation-sensitive: one reading null
            null_k = {ks[rng.integers(len(ks))]}
        shared = {}
        e_read = []
        for k in ks:
            arr = reads[k]
            d = d_true if (is_true[i] and k not in null_k) else 0.0
            z = []
            for ch, n in arr:
                if ch not in shared:
                    shared[ch] = rng.standard_normal()
                z.append(d * np.sqrt(n) + np.sqrt(RHO) * shared[ch] + np.sqrt(1 - RHO) * rng.standard_normal())
            z = np.array(z)
            p = ev.stats.norm.sf(z)
            e_read.append(np.prod(ev.chunk_e(p, arr[:, 1].astype(float), kind)))
        e_claim[i] = min(e_read)
        if null_k:
            is_true[i] = False                                          # claim-level null
    rej = ev.ebh(e_claim, Q)
    return rej.sum(), (rej & ~is_true).sum(), is_true.sum(), (rej & is_true).sum()


def main():
    claims = design()
    rng = np.random.default_rng(SEED)
    rows = []
    scen = [("all null", 0.0, 0.0, 0.0)] + [(f"pi1 0.7, d {d}", d, 0.7, 0.2) for d in (0.1, 0.2, 0.3)] + \
           [(f"pi1 0.3, d {d}", d, 0.3, 0.2) for d in (0.1, 0.2, 0.3)]
    for kind in ("kappa", "mixLR"):
        for name, d, pi1, sens in scen:
            R = np.array([simulate(claims, kind, d, pi1, sens, rng) for _ in range(REPS)])
            disc, false, ntrue, tdisc = R.T
            fdp = np.where(disc > 0, false / np.maximum(disc, 1), 0.0)
            rows.append({"evalue": kind, "scenario": name, "d": d, "pi1": pi1, "FDR": fdp.mean(),
                         "FDR_se": fdp.std() / np.sqrt(REPS),
                         "power": float(np.mean(tdisc / np.maximum(ntrue, 1))) if pi1 > 0 else np.nan,
                         "mean_discoveries": disc.mean()})
    S = pd.DataFrame(rows)
    S.to_csv(F3 / "results/phaseB_sim.csv", index=False)
    ok = S.groupby("evalue").FDR.max() <= Q + 2 * S.groupby("evalue").FDR_se.max()
    pw = S[S.pi1 > 0].groupby("evalue").power.mean()
    choice = pw[ok[pw.index]].idxmax() if ok.any() else "none"
    txt = (f"design: {len(claims)} claims with >= 1 eligible non-source chunk on the D projection; "
           f"readings {sum(len(r) for _, r in claims)}; reps {REPS}\n" + S.round(3).to_string(index=False) +
           f"\n\nvalid (max FDR <= {Q} + 2 se): {ok.to_dict()}\nmean power: {pw.round(3).to_dict()}\nchoice: {choice}\n")
    (F3 / "results/phaseB_sim.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
