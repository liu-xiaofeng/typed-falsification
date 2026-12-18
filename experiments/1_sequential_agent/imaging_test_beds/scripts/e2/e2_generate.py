#!/usr/bin/env python3
"""E2 plasmode datasets: real exposures of data/adni_D_table.csv, every outcome column regenerated from the world's
model (scripts/e2/worlds_e2.json). Prints aggregate checks only (DUA).

Per world and seed:
  eligible rows : all variables of the world's linear predictor observed (others get NaN outcomes)
  LP            : sum_k w_k * z(var_k) [* M if 'times'] (+ w * M for binary moderators), standardised to SD 1
  decline       : L_y = sqrt(r2) * LP + sqrt(1 - r2) * N_y, with N_y = standardised(rho * U + sqrt(1 - rho^2) * E_y);
                  U, E_y drawn with replacement from the empirical, standardised REAL distribution of the outcome
                  (keeps skewness), independent of every exposure; rho set so the three slopes correlate ~0.6 (real)
  slopes        : mmse = mean - sd * L_mmse ; cdr_sb, adas13 = mean + sd * L   (real mean / sd)
  progression   : Bernoulli(sigmoid(a + 1.5 * L_mmse)), a tuned to the real prevalence
  baseline      : B = sqrt(r2) * LP + sqrt(1 - r2) * E_b -> MMSE / CDR-SB / ADAS13 (real mean / sd, clipped to range),
                  CDR global from CDR-SB, diagnosis from B by the real CN / MCI / Dementia proportions
  follow-up     : followup_years, n_followup_visits permuted jointly (independent of everything)
  missingness   : each outcome keeps the real table's missing pattern
writes data/plasmode_E2/<world>_s<seed>/{adni_pet_cohort.csv, metadata.json}
"""
from __future__ import annotations

import json
import zlib
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[2]
SPEC = Path(__file__).resolve().parent
OUT = ROOT / "data/plasmode_E2"
SEEDS = [1, 2, 3, 4]
OUTCOMES = ["diagnosis", "mmse", "cdr_sb", "cdr_global", "adas_cog13", "mmse_slope_per_year", "cdr_sb_slope_per_year",
            "adas_cog13_slope_per_year", "followup_years", "n_followup_visits", "progressed_to_worse_diagnosis"]


def moderators(d):
    amy_cut = np.where(d.amyloid_tracer.eq("FBB"), 1.08, 1.11)
    return pd.DataFrame({
        "amyloid_pos": np.where(d.amyloid_cortical_composite_suvr.notna(), (d.amyloid_cortical_composite_suvr >= amy_cut).astype(float), np.nan),
        "apoe4_carrier": np.where(d.apoe4_count.notna(), (d.apoe4_count >= 1).astype(float), np.nan),
        "female": np.where(d.sex.notna(), d.sex.eq("Female").astype(float), np.nan),
        "age75": np.where(d.age.notna(), (d.age >= 75).astype(float), np.nan)}, index=d.index)


def zs(x):
    return (x - x.mean()) / x.std()


def make(d, M, world, seed, real):
    rng = np.random.default_rng(10_000 * seed + zlib.crc32(world["world"].encode()) % 10_000)  # deterministic
    V = pd.concat([d, M], axis=1)
    need = sorted({t["var"] for t in world["terms"]} | {t["times"] for t in world["terms"] if "times" in t})
    elig = V[need].notna().all(axis=1).to_numpy()
    E = V.loc[elig]
    lp = np.zeros(elig.sum())
    for t in world["terms"]:
        v = E[t["var"]].astype(float)
        term = v.to_numpy() if t.get("binary") else zs(v).to_numpy()
        if "times" in t:
            term = term * E[t["times"]].to_numpy()
        lp += t["w"] * term
    lp = (lp - lp.mean()) / lp.std()
    n, r2 = len(lp), world["r2"]
    rho = np.sqrt(max(0.0, (0.6 - r2) / (1 - r2)))

    def pool(col, sign=1.0):
        x = real[col].dropna().to_numpy() * sign
        return (x - x.mean()) / x.std()

    def draw(p):
        return rng.choice(p, size=n, replace=True)

    U = draw(pool("mmse_slope_per_year", -1))
    lat = {}
    for col, sign in [("mmse_slope_per_year", -1), ("cdr_sb_slope_per_year", 1), ("adas_cog13_slope_per_year", 1)]:
        noise = rho * U + np.sqrt(1 - rho ** 2) * draw(pool(col, sign))
        noise = (noise - noise.mean()) / noise.std()
        lat[col] = np.sqrt(r2) * lp + np.sqrt(1 - r2) * noise
    g = pd.DataFrame(index=E.index)
    mu, sd = real.mean(numeric_only=True), real.std(numeric_only=True)
    g["mmse_slope_per_year"] = mu["mmse_slope_per_year"] - sd["mmse_slope_per_year"] * lat["mmse_slope_per_year"]
    g["cdr_sb_slope_per_year"] = mu["cdr_sb_slope_per_year"] + sd["cdr_sb_slope_per_year"] * lat["cdr_sb_slope_per_year"]
    g["adas_cog13_slope_per_year"] = mu["adas_cog13_slope_per_year"] + sd["adas_cog13_slope_per_year"] * lat["adas_cog13_slope_per_year"]
    prev = real.progressed_to_worse_diagnosis.mean()
    lo, hi = -10.0, 10.0
    for _ in range(60):  # intercept for the real prevalence
        a = (lo + hi) / 2
        lo, hi = (a, hi) if (1 / (1 + np.exp(-(a + 1.5 * lat["mmse_slope_per_year"])))).mean() < prev else (lo, a)
    g["progressed_to_worse_diagnosis"] = rng.binomial(1, 1 / (1 + np.exp(-(a + 1.5 * lat["mmse_slope_per_year"])))).astype(float)
    B = np.sqrt(r2) * lp + np.sqrt(1 - r2) * draw(pool("mmse", -1))
    B = (B - B.mean()) / B.std()
    g["mmse"] = np.clip(np.round(mu["mmse"] - sd["mmse"] * B), 0, 30)
    g["cdr_sb"] = np.clip(np.round(2 * (mu["cdr_sb"] + sd["cdr_sb"] * B)) / 2, 0, 18)
    g["adas_cog13"] = np.clip(np.round(mu["adas_cog13"] + sd["adas_cog13"] * B, 2), 0, 85)
    g["cdr_global"] = pd.cut(g.cdr_sb, [-0.1, 0.25, 4.25, 9.25, 15.75, 18.1], labels=[0, 0.5, 1, 2, 3]).astype(float)
    props = real.diagnosis.value_counts(normalize=True)
    cut = np.quantile(B, [props.get("CN", 0), props.get("CN", 0) + props.get("MCI", 0)])
    g["diagnosis"] = np.where(B <= cut[0], "CN", np.where(B <= cut[1], "MCI", "Dementia"))
    out = d.copy()
    for c in OUTCOMES:
        out[c] = np.nan if c != "diagnosis" else None
    out.loc[E.index, g.columns] = g
    perm = rng.permutation(len(d))  # follow-up block independent of everything
    out["followup_years"] = real["followup_years"].to_numpy()[perm]
    out["n_followup_visits"] = real["n_followup_visits"].to_numpy()[perm]
    for c in OUTCOMES:  # the real missingness pattern of each outcome
        mask = real[c].isna().to_numpy() if c not in ("followup_years", "n_followup_visits") else real[c].isna().to_numpy()[perm]
        out.loc[mask, c] = np.nan
    return out, elig, lp


def main():
    d = pd.read_csv(ROOT / "data/adni_D_table.csv")
    real = d.copy()
    M = moderators(d)
    worlds = json.load(open(SPEC / "worlds_e2.json"))
    md = json.load(open(ROOT / "data/null_tables/perm_01/metadata.json"))
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for w in worlds:
        for s in w.get("seeds", SEEDS):
            out, elig, lp = make(d, M, w, s, real)
            dd = OUT / f"{w['world']}_s{s}"
            dd.mkdir(exist_ok=True)
            out.to_csv(dd / "adni_pet_cohort.csv", index=False)
            json.dump(md, open(dd / "metadata.json", "w"), indent=1)
            y = out.loc[elig, "mmse_slope_per_year"]
            ok = y.notna().to_numpy()
            r2 = np.corrcoef(lp[ok], y.to_numpy()[ok])[0, 1] ** 2
            sl = out[["mmse_slope_per_year", "cdr_sb_slope_per_year", "adas_cog13_slope_per_year"]].corr().to_numpy()
            rows.append(dict(world=w["world"], seed=s, n_elig=int(elig.sum()), n_slope=int(ok.sum()), r2_target=w["r2"],
                             r2_realised=round(r2, 3), corr_mmse_cdr=round(sl[0, 1], 2), prev_prog=round(out.progressed_to_worse_diagnosis.mean(), 3),
                             skew_mmse=round(out.mmse_slope_per_year.skew(), 2)))
    S = pd.DataFrame(rows)
    S.to_csv(ROOT / "results/e2_datasets_summary.csv", index=False)
    print(S.groupby("world").agg(n_elig=("n_elig", "first"), n_slope=("n_slope", "first"), r2_target=("r2_target", "first"),
                                 r2_mean=("r2_realised", "mean"), corr_mc=("corr_mmse_cdr", "mean"), prev=("prev_prog", "mean"),
                                 skew=("skew_mmse", "mean")).round(3).to_string())
    print(f"\nreal: corr mmse-cdr slope {real[['mmse_slope_per_year','cdr_sb_slope_per_year']].corr().iloc[0,1]:.2f}, "
          f"prevalence {real.progressed_to_worse_diagnosis.mean():.3f}, skew mmse slope {real.mmse_slope_per_year.skew():.2f}")


if __name__ == "__main__":
    main()
