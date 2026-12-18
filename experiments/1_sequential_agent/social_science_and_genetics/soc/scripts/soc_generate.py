#!/usr/bin/env python3
"""XD-S datasets (spec: soc_spec.py -> worlds_soc.json). Mirrors gng2 scripts/e2/e2_generate.py and e3_generate.py.
Prints aggregate checks only.

Outcome model (every plasmode dataset; all OUTCOME columns regenerated, every EXPOSURE column real):
  eligible rows : every variable of the world's linear predictor observed (others get NaN outcomes)
  LP            : sum_k w_k z(var_k) [* M] (+ w M for binary moderators), standardised to SD 1
  latent        : L_c = sqrt(r2) LP + sqrt(1 - r2) N_c. N_wealth = E_w, drawn with replacement from the empirical,
                  standardised REAL distribution of net_wealth_1996 (so the primary outcome keeps the real shape:
                  skewness, heavy tails, share of net debt); for the other continuous outcomes
                  N_c = standardised(rho E_w + sqrt(1 - rho^2) E_c), E_c from the real distribution of column c;
                  all noise independent of every exposure; rho gives a ~0.45 correlation between the noises
  net_wealth_1996        = real mean + real sd * L   (linear, so that the equal-loading null of F2 is exact)
  home_value_1996, vehicle_value_1996 = max(0, real mean + real sd * L_c)
  negative_net_wealth_1996 = 1[net_wealth_1996 < 0]
  ba_degree     : Bernoulli(sigmoid(a + 1.5 L_wealth)), a tuned to the real prevalence
  missingness   : each outcome keeps the real table's missing pattern
Temporal localisation (S / T worlds): u ~ N(0, 1) for people with the target wave observed (independent of all real
data); outcomes from LP = sign * z(u) (shared by all f of a world and seed: common random numbers); for effect level f,
kappa = sqrt(f / (1 - f)), x_k += kappa sd_k u and every LATER wave j of the same measure x_j += pi^(year_j - year_k)
kappa sd_k u (sd_k: SD of the real target wave among planted people). Earlier waves are untouched.
Permutation-null tables: the real table with the five outcome columns permuted jointly (one permutation per table).

writes data/<dataset>/{soc_cohort.csv, metadata.json}, results/datasets_summary.csv
usage: soc_generate.py            (all datasets)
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
from soc_base import CSV_NAME, OUTCOMES, ROOT, load_base, metadata  # noqa: E402
from soc_oracle import moderators  # noqa: E402

DATA = ROOT / "data"
CONT = ["net_wealth_1996", "home_value_1996", "vehicle_value_1996"]
NOISE_CORR = 0.45


def zs(x):
    return (x - x.mean()) / x.std()


def pools(real):
    out = {}
    for c in CONT:
        x = real[c].dropna().to_numpy()
        out[c] = (x - x.mean()) / x.std()
    return out


def outcomes(real, P, lp, elig, r2, rng):
    """regenerate every outcome column from the standardised linear predictor lp (eligible rows only)"""
    n = int(elig.sum())
    lp = (lp - lp.mean()) / lp.std()
    rho = np.sqrt(max(0.0, (NOISE_CORR - r2) / (1 - r2)))
    U = rng.choice(P["net_wealth_1996"], size=n, replace=True)          # E_w: the primary outcome's own noise
    g = pd.DataFrame(index=real.index[elig])
    lat = {}
    for c in CONT:
        if c == "net_wealth_1996":
            noise = U
        else:
            e = rng.choice(P[c], size=n, replace=True)
            noise = rho * U + np.sqrt(1 - rho ** 2) * e
        noise = (noise - noise.mean()) / noise.std()
        lat[c] = np.sqrt(r2) * lp + np.sqrt(1 - r2) * noise
        mu, sd = real[c].mean(), real[c].std()
        v = mu + sd * lat[c]
        g[c] = v if c == "net_wealth_1996" else np.maximum(0.0, v)
    g["negative_net_wealth_1996"] = (g.net_wealth_1996 < 0).astype(float)
    prev = real.ba_degree.mean()
    lo, hi = -15.0, 15.0
    for _ in range(60):
        a = (lo + hi) / 2
        lo, hi = (a, hi) if (1 / (1 + np.exp(-(a + 1.5 * lat["net_wealth_1996"])))).mean() < prev else (lo, a)
    g["ba_degree"] = rng.binomial(1, 1 / (1 + np.exp(-(a + 1.5 * lat["net_wealth_1996"])))).astype(float)
    out = pd.DataFrame(np.nan, index=real.index, columns=OUTCOMES)
    out.loc[g.index, OUTCOMES] = g[OUTCOMES].to_numpy()
    for c in OUTCOMES:
        out.loc[real[c].isna(), c] = np.nan
    return out


def rng_for(world, seed):
    return np.random.default_rng(10_000 * seed + zlib.crc32(world.encode()) % 10_000)


def make_struct(real, M, P, world, seed):
    rng = rng_for(world["world"], seed)
    V = pd.concat([real, M], axis=1)
    need = sorted({t["var"] for t in world["terms"]} | {t["times"] for t in world["terms"] if "times" in t})
    elig = V[need].notna().all(axis=1).to_numpy()
    E = V.loc[elig]
    lp = np.zeros(int(elig.sum()))
    for t in world["terms"]:
        v = E[t["var"]].astype(float)
        term = v.to_numpy() if t.get("binary") else zs(v).to_numpy()
        if "times" in t:
            term = term * E[t["times"]].to_numpy()
        lp += t["w"] * term
    out = real.copy()
    out[OUTCOMES] = outcomes(real, P, lp, elig, world["r2"], rng)
    return out, elig, lp


def plant(real, P, world, seed):
    """latent u and regenerated outcomes for a localisation world (shared by all f)"""
    rng = rng_for(world["world"], seed)
    elig = real[world["target"]].notna().to_numpy()
    u = rng.standard_normal(int(elig.sum()))
    lp = world["sign"] * u
    oc = outcomes(real, P, lp, elig, world["r2"], rng)
    return elig, u, oc


def apply_f(real, world, elig, u, oc, f, waves):
    out = real.copy()
    out[OUTCOMES] = oc
    kappa = np.sqrt(f / (1 - f))
    xk = world["target"]
    sd_k = real.loc[elig, xk].std()
    delta = pd.Series(0.0, index=real.index)
    delta[elig] = kappa * sd_k * u
    yk = world["target_year"]
    for yr, col in waves.items():
        if yr < yk:
            continue
        carry = 1.0 if yr == yk else world["pi_per_year"] ** (yr - yk)
        obs = out[col].notna() & pd.Series(elig, index=real.index)
        out.loc[obs, col] = out.loc[obs, col] + carry * delta[obs]
    return out


def write(ds, df, md):
    d = DATA / ds
    d.mkdir(parents=True, exist_ok=True)
    df.to_csv(d / CSV_NAME, index=False)
    json.dump(md, open(d / "metadata.json", "w"), indent=1)


def ftag(f):
    return f"f{int(round(100 * f)):02d}"


def main():
    from soc_spec import MEASURE
    real = load_base()
    M = moderators(real)
    P = pools(real)
    md = metadata()
    W = json.load(open(HERE / "worlds_soc.json"))
    rows = []
    for w in W:
        if w["family"] in ("F1", "F2", "F3"):
            for s in w["seeds"]:
                out, elig, lp = make_struct(real, M, P, w, s)
                write(f"{w['world']}_s{s}", out, md)
                y = out.loc[elig, "net_wealth_1996"]
                ok = y.notna().to_numpy()
                rows.append(dict(dataset=f"{w['world']}_s{s}", family=w["family"], n_elig=int(elig.sum()), n_y=int(ok.sum()),
                                 r2_target=w["r2"], r2_realised=round(np.corrcoef(lp[ok], y.to_numpy()[ok])[0, 1] ** 2, 3),
                                 ba_prev=round(out.ba_degree.mean(), 3), neg_share=round(out.negative_net_wealth_1996.mean(), 3),
                                 corr_w_home=round(out[["net_wealth_1996", "home_value_1996"]].corr().iloc[0, 1], 2)))
        else:
            waves = MEASURE[w["measure"]]["waves"]
            seeds = list(w["seeds"]) + list(w.get("seeds_f75_extra", []))
            for s in seeds:
                elig, u, oc = plant(real, P, w, s)
                levels = w["f_levels"] if s in w["seeds"] else [0.75]
                for f in levels:
                    out = apply_f(real, w, elig, u, oc, f, waves)
                    ds = f"{w['world']}_{ftag(f)}_s{s}"
                    write(ds, out, md)
                    zu = pd.Series(np.nan, index=real.index)
                    zu[elig] = u
                    cr = {c: round(out[c].corr(zu), 3) for c in waves.values()}
                    rows.append(dict(dataset=ds, family=w["family"], n_elig=int(elig.sum()),
                                     n_y=int(out.loc[elig, "net_wealth_1996"].notna().sum()), r2_target=w["r2"], f=f,
                                     **{f"corr_u_{c}": v for c, v in cr.items()}))
    for k in range(1, 6):        # permutation-null tables: outcomes permuted jointly
        rng = np.random.default_rng(20261119 + k)
        out = real.copy()
        perm = rng.permutation(len(real))
        out[OUTCOMES] = real[OUTCOMES].to_numpy()[perm]
        write(f"perm_{k:02d}", out, md)
        rows.append(dict(dataset=f"perm_{k:02d}", family="P", n_elig=len(real)))
    S = pd.DataFrame(rows)
    (ROOT / "results").mkdir(exist_ok=True)
    S.to_csv(ROOT / "results/datasets_summary.csv", index=False)
    pd.set_option("display.width", 250)
    st = S[S.family.isin(["F1", "F2", "F3"])]
    print(st.groupby("family")[["n_elig", "n_y", "r2_target", "r2_realised", "ba_prev", "neg_share", "corr_w_home"]].mean()
          .round(3).to_string())
    lc = S[S.family.isin(["S", "T"])]
    cc = [c for c in lc.columns if c.startswith("corr_u_")]
    print(lc.assign(world=lc.dataset.str.split("_f").str[0]).groupby(["world", "f"])[["n_elig", "n_y"] + cc].mean().round(3)
          .to_string())
    print(f"datasets written: {len(S)}; real: ba prevalence {real.ba_degree.mean():.3f}, negative wealth share "
          f"{real.negative_net_wealth_1996.mean():.3f}, corr wealth-home {real[['net_wealth_1996', 'home_value_1996']].corr().iloc[0, 1]:.2f}")


if __name__ == "__main__":
    main()
