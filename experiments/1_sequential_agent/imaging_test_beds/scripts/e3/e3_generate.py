#!/usr/bin/env python3
"""E3 spike-in datasets (spec: scripts/e3/e3_spec.py -> worlds_e3.json). Prints aggregate checks only (DUA).

Per world (target region k) and seed:
  u          : latent planted signal, N(0, 1) per person with a baseline scan of the world's tracer and labels
               (AV45: 884, AV1451: 707), independent of every real variable; NaN for everyone else
  outcomes   : the E2 generator (scripts/e2/e2_generate.make) with LP = z(u) and R2 = world r2; every outcome column
               regenerated (slopes, baseline scores, diagnosis, progression), real missingness kept. Shared by all
               effect levels of the same world and seed (common random numbers), so f only changes the imaging.
  imaging    : for effect level f, kappa = sqrt(f / (1 - f)), delta_i = kappa * sd_k * u_i (sd_k: SD of the target
               region's image read-out among planted people); every agent-facing column R of the tracer family (8 ROIs
               and the composite / meta-ROI) = the person's own image read-out of R + delta_i * s_i(k -> R) at FWHM 6 mm.
writes data/plasmode_E3/<world>_f<100f>_s<seed>/{adni_pet_cohort.csv, metadata.json}, results/e3_datasets_summary.csv
"""
from __future__ import annotations

import json
import math
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e2"))
from e2_generate import make  # noqa: E402

OUT = ROOT / "data/plasmode_E3"
ROIS = {"amyloid": ["precuneus", "posteriorcingulate", "isthmuscingulate", "medialorbitofrontal", "superiorfrontal",
                    "inferiorparietal", "middletemporal", "lateraloccipital"],
        "tau": ["entorhinal", "parahippocampal", "amygdala", "hippocampus", "fusiform", "inferiortemporal", "precuneus",
                "lateraloccipital"]}
COMP = {"amyloid": ("amyloid_cortical_composite_suvr", "comp_amy"), "tau": ("tau_temporal_metaroi_suvr", "comp_tau")}


def ftag(f):
    return f"f{int(round(100 * f)):02d}"


def columns(fam):
    """agent-facing column -> spillover region name"""
    m = {f"{fam}_suvr_{r}": r for r in ROIS[fam]}
    m[COMP[fam][0]] = COMP[fam][1]
    return m


def load():
    d = pd.read_csv(ROOT / "data/adni_D_table.csv")
    sp = {t: pd.read_parquet(ROOT / f"data/e3/spill_{t}.parquet").set_index("person_code") for t in ("AV45", "AV1451")}
    md = json.load(open(ROOT / "data/null_tables/perm_01/metadata.json"))
    return d, sp, md


def planted_rows(d, sp_t, fam=None):
    """people with an image read-out of the world's tracer; amyloid: only if the D table's amyloid scan is also AV45
    (2 people whose D-table amyloid baseline is an FBB scan are left unplanted)"""
    ok = d.person_code.isin(sp_t.index)
    if fam == "amyloid":
        ok &= d.amyloid_tracer.eq("AV45")
    return np.flatnonzero(ok.to_numpy())


def draw_u(d, rows, world, seed):
    rng = np.random.default_rng([seed, zlib.crc32(("u|" + world).encode())])
    u = np.full(len(d), np.nan)
    u[rows] = rng.standard_normal(len(rows))
    return u


def outcomes(d, u, world, seed, r2):
    """E2 generator with LP = z(u). Returns the table with regenerated outcomes (imaging still real)."""
    M = pd.DataFrame({"u_latent": u}, index=d.index)
    w = dict(world=world, terms=[dict(var="u_latent", w=1.0)], r2=r2)
    out, elig, lp = make(d, M, w, seed, d)
    return out


def plant(out0, d, sp_t, rows, fam, target, f, u, fwhm=6):
    """planted people: every agent-facing column of the family = the region mean read from the person's own image
    with the person's own labels (e3_spillover orig_*) + the blurred planted increment delta_i * s_i(k -> R).
    (The D table's regional values come from a separate regional-CSV pipeline; for 39% of AV45 people they differ
    from the image read-out, so the image read-out is used to keep 'planted in the image, read out by the ROI' exact.)"""
    out = out0.copy()
    kappa = math.sqrt(f / (1 - f))
    codes = d.person_code.iloc[rows].to_numpy()
    base = {c: sp_t.loc[codes, f"orig_{reg}"].to_numpy(dtype=float) for c, reg in columns(fam).items()}
    sdk = float(np.nanstd(base[f"{fam}_suvr_{target}"], ddof=1))
    delta = kappa * sdk * u[rows]
    for c, reg in columns(fam).items():
        s = np.nan_to_num(sp_t.loc[codes, f"s_{target}_{fwhm}_{reg}"].to_numpy(dtype=float))
        v = out[c].to_numpy(dtype=float).copy()
        v[rows] = np.where(np.isfinite(base[c]), base[c], v[rows]) + delta * s
        out[c] = v
    return out


def main():
    d, sp, md = load()
    worlds = json.load(open(HERE / "worlds_e3.json"))
    OUT.mkdir(parents=True, exist_ok=True)
    rows_out = []
    for w in worlds:
        sp_t, fam, k = sp[w["tracer"]], w["fam"], w["target"]
        rows = planted_rows(d, sp_t, fam)
        for s in w["seeds"]:
            u = draw_u(d, rows, w["world"], s)
            out0 = outcomes(d, u, w["world"], s, w["r2"])
            for f in w["f_levels"]:
                out = plant(out0, d, sp_t, rows, fam, k, f, u, w["fwhm"])
                dd = OUT / f"{w['world']}_{ftag(f)}_s{s}"
                dd.mkdir(exist_ok=True)
                out.to_csv(dd / "adni_pet_cohort.csv", index=False)
                json.dump(md, open(dd / "metadata.json", "w"), indent=1)
                y = out.mmse_slope_per_year.to_numpy()
                xk = out[f"{fam}_suvr_{k}"].to_numpy()
                ok = np.isfinite(y) & np.isfinite(xk) & np.isfinite(u)
                rows_out.append(dict(world=w["world"], f=f, seed=s, n_planted=len(rows), n_slope=int(ok.sum()),
                                     corr_xk_u=np.corrcoef(xk[ok], u[ok])[0, 1], corr_xk_y=-np.corrcoef(xk[ok], y[ok])[0, 1],
                                     r2_u_y=np.corrcoef(u[ok], y[ok])[0, 1] ** 2,
                                     **({f"corr_{w['neighbour']}_y": -np.corrcoef(out[f"{fam}_suvr_{w['neighbour']}"].to_numpy()[ok], y[ok])[0, 1]}
                                        if "neighbour" in w else {})))
    S = pd.DataFrame(rows_out)
    S.to_csv(ROOT / "results/e3_datasets_summary.csv", index=False)
    print(S.groupby(["world", "f"]).mean(numeric_only=True).drop(columns="seed").round(3).to_string())
    print(f"\n{len(S)} datasets -> {OUT}")


if __name__ == "__main__":
    main()
