#!/usr/bin/env python3
"""NH datasets (spec: nh_spec.py -> worlds_nh.json). Mirrors experiments/1_sequential_agent/social_science_and_genetics/soc/scripts/soc_generate.py. Prints aggregate checks only.

Outcome model (every plasmode dataset; all OUTCOME columns regenerated, every EXPOSURE column real):
  E (complete rows) : every variable of the world's linear predictor observed
  LP                : sum_k w_k z(var_k) [* M] (+ w M for binary moderators); z() and the final standardisation use the
                      mean / SD over E, so on E the generating structure is exactly linear in z(var) as the oracle tests
                      assume. Rows outside E (a generating variable unmeasured, e.g. triglycerides / glucose outside the
                      fasting subsample) keep the terms they have (a missing term counts 0), so the outcome stays observed
                      for every examined participant, as in the real survey (design decision: no outcome missingness tied
                      to the fasting subsample).
  latent            : L_sbp = sqrt(r2) LP + sqrt(1 - r2) N_sbp, N_sbp drawn with replacement from the empirical,
                      standardised REAL distribution of systolic_bp (keeps its real shape);
                      L_dbp = sqrt(r2) LP + sqrt(1 - r2) N_dbp, N_dbp = rho N_sbp + sqrt(1 - rho^2) E_dbp (E_dbp from the real
                      standardised diastolic distribution) with rho chosen so that corr(L_sbp, L_dbp) equals the real
                      correlation of systolic and diastolic pressure
  systolic_bp / diastolic_bp = real mean + real SD * L (linear, so the equal-loading null of F2 is exact), 1 decimal
  hypertension      = 1[systolic >= 140 or diastolic >= 90]
  phq9_score        : drawn with replacement from the real PHQ-9 scores (independent of everything; no world acts on it)
  depression        = 1[phq9_score >= 10]
  missingness       : each outcome keeps the real table's missing pattern
Localisation worlds (S / T): LP = z(k). S: one noise draw per world and seed shared by all f (common random numbers),
outcome R2 = f x 0.0007; R claims use the S datasets at f = 0.75 (seeds 1-12). T: R2 = 0.02.
Permutation-null tables: the real table with the five outcome columns permuted jointly (one permutation per table).

writes data/<dataset>/{nh_cohort.csv, metadata.json}, results/datasets_summary.csv
usage: nh_generate.py            (all datasets)
"""
from __future__ import annotations

import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from nh_base import CSV_NAME, OUTCOMES, ROOT, load_base, metadata  # noqa: E402
from nh_oracle import moderators  # noqa: E402

DATA = ROOT / "data"


def pools(real):
    out = {}
    for c in ("systolic_bp", "diastolic_bp"):
        x = real[c].dropna().to_numpy()
        out[c] = (x - x.mean()) / x.std()
    out["phq9_score"] = real.phq9_score.dropna().to_numpy()
    both = real[["systolic_bp", "diastolic_bp"]].dropna()
    out["corr_sd"] = float(both.corr().iloc[0, 1])
    out["mean"] = {c: float(real[c].mean()) for c in ("systolic_bp", "diastolic_bp")}
    out["sd"] = {c: float(real[c].std()) for c in ("systolic_bp", "diastolic_bp")}
    return out


def draw_noise(P, n, rng):
    """the random parts of one dataset (shared by every effect level f of a localisation world and seed)"""
    return {"sbp": rng.choice(P["systolic_bp"], size=n, replace=True),
            "dbp": rng.choice(P["diastolic_bp"], size=n, replace=True),
            "phq": rng.choice(P["phq9_score"], size=n, replace=True)}


def outcomes(real, P, lp, r2, nz):
    """regenerate every outcome column from the standardised linear predictor lp (all rows)"""
    st = lambda v: (v - v.mean()) / v.std()  # noqa: E731
    rho = max(0.0, (P["corr_sd"] - r2) / (1 - r2))
    ns = st(nz["sbp"])
    nd = st(rho * ns + np.sqrt(1 - rho ** 2) * st(nz["dbp"]))
    out = pd.DataFrame(index=real.index)
    for c, noise in (("systolic_bp", ns), ("diastolic_bp", nd)):
        lat = np.sqrt(r2) * lp + np.sqrt(1 - r2) * noise
        out[c] = np.round(P["mean"][c] + P["sd"][c] * lat, 1)
    out["hypertension"] = ((out.systolic_bp >= 140) | (out.diastolic_bp >= 90)).astype(float)
    out["phq9_score"] = nz["phq"].astype(float)
    out["depression"] = (out.phq9_score >= 10).astype(float)
    for c in ("systolic_bp", "diastolic_bp", "phq9_score"):
        out.loc[real[c].isna(), c] = np.nan
    out.loc[real.systolic_bp.isna() | real.diastolic_bp.isna(), "hypertension"] = np.nan
    out.loc[real.phq9_score.isna(), "depression"] = np.nan
    return out[OUTCOMES]


def rng_for(world, seed):
    return np.random.default_rng(10_000 * seed + zlib.crc32(world.encode()) % 10_000)


def linear_predictor(real, M, terms):
    """LP for all rows (see module doc); returns (lp, E mask)"""
    V = pd.concat([real, M], axis=1)
    need = sorted({t["var"] for t in terms} | {t["times"] for t in terms if "times" in t})
    E = V[need].notna().all(axis=1).to_numpy()
    lp = np.zeros(len(V))
    for t in terms:
        v = V[t["var"]].astype(float)
        if t.get("binary"):
            term = v.fillna(0.0).to_numpy()
        else:
            mu, sd = v[E].mean(), v[E].std()
            term = ((v - mu) / sd).fillna(0.0).to_numpy()
        if "times" in t:
            term = term * V[t["times"]].astype(float).fillna(0.0).to_numpy()
        lp += t["w"] * term
    mu, sd = lp[E].mean(), lp[E].std()
    return (lp - mu) / sd, E


def make_struct(real, M, P, world, seed):
    rng = rng_for(world["world"], seed)
    lp, E = linear_predictor(real, M, world["terms"])
    nz = draw_noise(P, len(real), rng)
    out = real.copy()
    out[OUTCOMES] = outcomes(real, P, lp, world["r2"], nz)
    return out, E, lp


def make_loc(real, M, P, world, seed, levels):
    """{f: dataset} for an S world (r2 = r2_by_f) or {None: dataset} for a T world; one noise draw for all levels"""
    rng = rng_for(world["world"], seed)
    lp, E = linear_predictor(real, M, world["terms"])
    nz = draw_noise(P, len(real), rng)
    res = {}
    for f in levels:
        r2 = world["r2"] if f is None else world["r2_by_f"][str(f)]
        out = real.copy()
        out[OUTCOMES] = outcomes(real, P, lp, r2, nz)
        res[f] = out
    return res, E, lp


def write(ds, df, md):
    d = DATA / ds
    d.mkdir(parents=True, exist_ok=True)
    df.to_csv(d / CSV_NAME, index=False)
    json.dump(md, open(d / "metadata.json", "w"), indent=1)


def ftag(f):
    return f"f{int(round(100 * f)):02d}"


def main():
    real = load_base()
    M = moderators(real)
    P = pools(real)
    md = metadata()
    W = json.load(open(HERE / "worlds_nh.json"))
    rows = []

    def r2_real(out, lp, E):
        y = out.systolic_bp.to_numpy()
        ok = E & ~np.isnan(y)
        return round(np.corrcoef(lp[ok], y[ok])[0, 1] ** 2, 4)

    for w in W:
        if w["family"] in ("F1", "F2", "F3"):
            for s in w["seeds"]:
                out, E, lp = make_struct(real, M, P, w, s)
                write(f"{w['world']}_s{s}", out, md)
                rows.append(dict(dataset=f"{w['world']}_s{s}", family=w["family"], n_E=int(E.sum()),
                                 n_y=int(out.systolic_bp.notna().sum()), r2_target=w["r2"], r2_realised_E=r2_real(out, lp, E),
                                 sbp_mean=round(out.systolic_bp.mean(), 1), sbp_sd=round(out.systolic_bp.std(), 1),
                                 sbp_max=round(out.systolic_bp.max(), 1), ht_prev=round(out.hypertension.mean(), 3),
                                 corr_sbp_dbp=round(out[["systolic_bp", "diastolic_bp"]].corr().iloc[0, 1], 3)))
        elif w["family"] == "S":
            seeds = list(w["seeds"]) + list(w.get("seeds_f75_extra", []))
            for s in seeds:
                levels = w["f_levels"] if s in w["seeds"] else [0.75]
                res, E, lp = make_loc(real, M, P, w, s, levels)
                for f, out in res.items():
                    ds = f"{w['world']}_{ftag(f)}_s{s}"
                    write(ds, out, md)
                    rows.append(dict(dataset=ds, family="S", f=f, n_E=int(E.sum()), n_y=int(out.systolic_bp.notna().sum()),
                                     r2_target=w["r2_by_f"][str(f)], r2_realised_E=r2_real(out, lp, E),
                                     sbp_max=round(out.systolic_bp.max(), 1)))
        else:   # T
            for s in w["seeds"]:
                res, E, lp = make_loc(real, M, P, w, s, [None])
                out = res[None]
                ds = f"{w['world']}_s{s}"
                write(ds, out, md)
                rows.append(dict(dataset=ds, family="T", n_E=int(E.sum()), n_y=int(out.systolic_bp.notna().sum()),
                                 r2_target=w["r2"], r2_realised_E=r2_real(out, lp, E), sbp_max=round(out.systolic_bp.max(), 1),
                                 corr_target_neighbour_E=round(real.loc[E, [w["target"], w["neighbour"]]].corr().iloc[0, 1], 3)))
    for k in range(1, 6):        # permutation-null tables: outcomes permuted jointly
        rng = np.random.default_rng(20261119 + k)
        out = real.copy()
        perm = rng.permutation(len(real))
        out[OUTCOMES] = real[OUTCOMES].to_numpy()[perm]
        write(f"perm_{k:02d}", out, md)
        rows.append(dict(dataset=f"perm_{k:02d}", family="P", n_E=len(real)))
    S = pd.DataFrame(rows)
    (ROOT / "results").mkdir(exist_ok=True)
    S.to_csv(ROOT / "results/datasets_summary.csv", index=False)
    pd.set_option("display.width", 250)
    num = [c for c in S.columns if c not in ("dataset", "family")]
    print(S.groupby("family")[num].mean().round(4).to_string())
    print(f"datasets written: {len(S)}; real: SBP mean {P['mean']['systolic_bp']:.1f} sd {P['sd']['systolic_bp']:.1f} max "
          f"{real.systolic_bp.max():.1f}; hypertension {real.hypertension.mean():.3f}; corr SBP-DBP {P['corr_sd']:.3f}; "
          f"depression {real.depression.mean():.3f}")


if __name__ == "__main__":
    main()
