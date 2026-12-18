#!/usr/bin/env python3
"""XD-G plasmode datasets (mirrors e2_generate.py / e3_generate.py): real 1000 Genomes genotypes, sex, super-population
and genotype PCs; the three phenotype columns regenerated from the world's model. Prints aggregate checks only.

Per world and seed
  LP        : sum_k w_k * z(dosage_k) [* 1(group) if 'times'] + w * 1(group) for binary groups
              + w * shift[super_population] for ancestry terms; standardised to SD 1
  noise     : N_y = standardise(rho * U + sqrt(1 - rho^2) * E_y), rho = 0.4, U and E_y standardised Gamma(10) draws
              (right skew ~0.6), independent of every real column; shared U correlates the three phenotypes
  latent    : target phenotype L = sqrt(R2) * LP + sqrt(1 - R2) * N; the other phenotypes L = N (base world: all three
              phenotypes use LP)
  scale     : LDL = 120 + 35 L mg/dL; HDL = 52 - 14 L mg/dL (lower = worse); SBP = 125 + 17 L mmHg (clipped, rounded)
  missing   : fixed MCAR pattern (lipid panel 6%, jointly; SBP 3%), identical for every dataset
Row order is one fixed random permutation of the 2,504 people; person_code = p0001 ... in that order.
Permutation nulls: the base world (seed 1) with the three phenotype columns permuted jointly (perm_01 ... perm_05).
writes data/<dataset>/{gen_cohort.csv, metadata.json}; results/gen_datasets_summary.csv
"""
from __future__ import annotations

import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
SPEC = Path(__file__).resolve().parent
GENO = ROOT / "data/geno"
PHENO = ["ldl_cholesterol", "hdl_cholesterol", "systolic_bp"]
RHO = 0.4


def zs(x):
    return (x - x.mean()) / x.std()


class Base:
    """Real columns of the agent-facing panel, in the fixed row order."""

    def __init__(self):
        G = np.load(GENO / "dosage.npy")
        S = pd.read_csv(GENO / "snps.csv")
        P = pd.read_csv(GENO / "people.csv")
        panel = json.load(open(SPEC / "panel.json"))
        order = np.random.default_rng(20261119).permutation(len(P))
        self.S = S.iloc[panel["panel_index"]].reset_index(drop=True)
        self.loci = panel["loci"]
        df = pd.DataFrame({"person_code": [f"p{i + 1:04d}" for i in range(len(P))]})
        df["sex"] = P.sex.to_numpy()[order]
        df["super_population"] = P.super_population.to_numpy()[order]
        for k in range(1, 5):
            df[f"pc{k}"] = P[f"pc{k}"].to_numpy()[order].round(4)
        for i, c in zip(panel["panel_index"], panel["panel_columns"]):
            df[c] = G[order, i].astype(int)
        self.df = df
        rng = np.random.default_rng(99)
        n = len(df)
        self.miss = {"lipid": rng.random(n) < 0.06, "systolic_bp": rng.random(n) < 0.03}
        self.groups = {"EUR": df.super_population.eq("EUR").to_numpy().astype(float),
                       "AFR": df.super_population.eq("AFR").to_numpy().astype(float),
                       "EAS": df.super_population.eq("EAS").to_numpy().astype(float),
                       "female": df.sex.eq("Female").to_numpy().astype(float)}

    def lp(self, world):
        lp = np.zeros(len(self.df))
        for t in world["terms"]:
            if "shift" in t:
                lp += t.get("w", 1.0) * self.df.super_population.map(t["shift"]).to_numpy()
                continue
            if t.get("binary"):
                term = self.groups[t["var"]]
            else:
                term = zs(self.df[t["var"]].astype(float)).to_numpy()
            if "times" in t:
                term = term * self.groups[t["times"]]
            lp += t["w"] * term
        return (lp - lp.mean()) / lp.std()

    def phenotypes(self, world, seed, r2):
        """-> dict phenotype -> values (with the fixed missing pattern)"""
        rng = np.random.default_rng(10_000 * seed + zlib.crc32(world["world"].encode()) % 10_000)
        n = len(self.df)
        lp = self.lp(world)

        def gam():
            g = rng.gamma(10.0, 1.0, size=n)
            return (g - g.mean()) / g.std()

        U = gam()
        out = {}
        for y in PHENO:
            noise = zs(RHO * U + np.sqrt(1 - RHO ** 2) * gam())
            if world["outcome"] in (y, "all"):
                L = np.sqrt(r2) * lp + np.sqrt(1 - r2) * noise
            else:
                L = noise
            if y == "ldl_cholesterol":
                v = np.round(np.clip(120 + 35 * L, 30, 320), 1)
            elif y == "hdl_cholesterol":
                v = np.round(np.clip(52 - 14 * L, 15, 130), 1)
            else:
                v = np.round(np.clip(125 + 17 * L, 80, 230), 0)
            m = self.miss["lipid"] if y != "systolic_bp" else self.miss["systolic_bp"]
            out[y] = np.where(m, np.nan, v)
        return out, lp

    def frame(self, ph):
        d = self.df.copy()
        for y in PHENO:
            d[y] = ph[y]
        return d


def metadata(B):
    S = B.S
    cols = [{"name": "person_code", "description": "Pseudonymous participant code (one row per participant)"},
            {"name": "sex", "description": "Sex (Female / Male)"},
            {"name": "super_population", "description": "Continental ancestry group (1000 Genomes super-population): AFR African, "
                                                        "AMR admixed American, EAS East Asian, EUR European, SAS South Asian"},
            ]
    for k in range(1, 5):
        cols.append({"name": f"pc{k}", "description": f"Genetic ancestry principal component {k} (computed from genome-wide "
                                                      f"genotypes of all participants; standardised)"})
    for _, r in S.iterrows():
        cols.append({"name": r.col, "description": f"Genotype at chr{r.chrom}:{r.pos} ({r.ref}>{r.alt}), {r.locus} gene region: "
                                                   f"number of copies of the alternative allele {r.alt} (0, 1 or 2)"})
    cols += [{"name": "ldl_cholesterol", "description": "Fasting LDL cholesterol (mg/dL); higher = worse cardiovascular risk profile"},
             {"name": "hdl_cholesterol", "description": "Fasting HDL cholesterol (mg/dL); higher = better (protective)"},
             {"name": "systolic_bp", "description": "Systolic blood pressure (mmHg), mean of two seated readings; higher = worse"}]
    return {"domain": "genetics",
            "datasets": [{"name": "gen_cohort.csv",
                          "description": "One row per participant of a multi-ancestry genetic cohort: sex, continental ancestry "
                                         "group, genetic ancestry principal components, genotypes of common variants in four "
                                         f"cardiometabolic gene regions ({', '.join(B.loci)}), and fasting lipids and blood "
                                         "pressure.",
                          "columns": {"raw": cols}}]}


def write(B, md, name, d):
    dd = ROOT / "data" / name
    dd.mkdir(parents=True, exist_ok=True)
    d.to_csv(dd / "gen_cohort.csv", index=False)
    json.dump(md, open(dd / "metadata.json", "w"), indent=1)


def main():
    B = Base()
    md = metadata(B)
    W = {w["world"]: w for w in json.load(open(SPEC / "worlds_gen.json"))}
    T = json.load(open(SPEC / "hypotheses_gen.json"))
    need = {}
    for t in T:
        for s in t["seeds"]:
            ds = t["dataset_by_seed"][str(s)]
            if ds.startswith("perm_"):
                continue
            r2 = t.get("r2", W[t["world"]].get("r2"))
            need[ds] = (t["world"], s, r2)
    rows = []
    for ds, (w, s, r2) in sorted(need.items()):
        ph, lp = B.phenotypes(W[w], s, r2)
        d = B.frame(ph)
        write(B, md, ds, d)
        y = W[w]["outcome"] if W[w]["outcome"] != "all" else "ldl_cholesterol"
        ok = ~np.isnan(ph[y])
        sgn = -1 if y == "hdl_cholesterol" else 1
        rows.append(dict(dataset=ds, world=w, seed=s, r2_target=r2, r2_realised=round(np.corrcoef(lp[ok], sgn * ph[y][ok])[0, 1] ** 2, 4),
                         skew=round(pd.Series(ph[y]).skew(), 2), corr_ldl_hdl=round(pd.DataFrame(ph).corr().iloc[0, 1], 2)))
    # permutation nulls: base world seed 1, phenotypes permuted jointly
    ph, _ = B.phenotypes(W["base"], 1, W["base"]["r2"])
    base = B.frame(ph)
    write(B, md, "base_s1", base)
    for k in range(1, 6):
        perm = np.random.default_rng(500 + k).permutation(len(base))
        d = base.copy()
        d[["ldl_cholesterol", "hdl_cholesterol", "systolic_bp"]] = base[["ldl_cholesterol", "hdl_cholesterol", "systolic_bp"]].to_numpy()[perm]
        write(B, md, f"perm_{k:02d}", d)
    R = pd.DataFrame(rows)
    (ROOT / "results").mkdir(exist_ok=True)
    R.to_csv(ROOT / "results/gen_datasets_summary.csv", index=False)
    print(f"datasets written: {len(R)} world datasets + base_s1 + 5 permutation tables; columns {base.shape[1]}, rows {base.shape[0]}")
    print(R.groupby("world").agg(n=("seed", "size"), r2_target=("r2_target", "mean"), r2_real=("r2_realised", "mean"),
                                 skew=("skew", "mean"), c_lh=("corr_ldl_hdl", "mean")).round(4).to_string())


if __name__ == "__main__":
    main()
