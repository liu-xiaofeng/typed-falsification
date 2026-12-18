#!/usr/bin/env python3
"""XD-G step 1: QC + thinning of the 1000 Genomes Phase 3 region extracts (data/raw/<locus>.tsv from gen_download.sh).

  per locus : biallelic SNPs with MAF >= 0.05 (already filtered by bcftools); named chr:pos (the release VCFs carry no
              dbSNP IDs); thinned to at most 200 SNPs by a
              greedy minimum spacing of (window / 200) bp from the window start; dosage = copies of the ALT allele (0/1/2)
  ancestry  : super-population allele frequencies (AFR, AMR, EAS, EUR, SAS) and Fst = var_k(p_k) / (pbar (1 - pbar))
  PCs       : first 4 principal components of the standardised dosage matrix of all thinned SNPs (all 10 loci)
writes data/geno/{dosage.npy (int8, people x SNPs), snps.csv, people.csv (sample code, sex, population, super-population,
pc1-pc4)}; prints counts and LD summaries only (no genotype rows).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data/raw", ROOT / "data/geno"
SUPER = ["AFR", "AMR", "EAS", "EUR", "SAS"]
MAXSNP = 200


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    panel = pd.read_csv(RAW / "panel.txt", sep=r"\s+")
    samples = [s.strip() for s in open(RAW / "samples.txt")]
    panel = panel.set_index("sample").loc[samples].reset_index()
    loci = [ln.split() for ln in open(ROOT / "scripts/loci.txt") if ln.strip()]
    infos, mats = [], []
    for name, chrom, start, end in loci:
        start, end = int(start), int(end)
        spacing = (end - start) / MAXSNP
        kept, last = [], -1e18
        n_all = n_rs = 0
        with open(RAW / f"{name}.tsv") as f:
            header = f.readline()
            for ln in f:
                n_all += 1
                c = ln.rstrip("\n").split("\t")
                n_rs += 1  # Phase 3 v5b/v5c VCFs carry no dbSNP IDs ('.'): variants are named by position
                pos = int(c[1])
                if pos - last < spacing:
                    continue
                gt = c[6:]
                d = np.fromiter(((g[0] == "1") + (g[-1] == "1") for g in gt), dtype=np.int8, count=len(gt))
                kept.append(dict(locus=name, chrom=int(chrom), pos=pos, vid=f"{chrom}:{pos}", ref=c[3], alt=c[4]))
                mats.append(d)
                last = pos
        print(f"{name}: SNPs {n_all}, kept after thinning {len(kept)} (spacing {spacing / 1000:.1f} kb)")
        infos += kept
    G = np.vstack(mats).T  # people x SNPs
    S = pd.DataFrame(infos)
    S["col"] = [f"snp_{c}_{p}" for c, p in zip(S.chrom, S.pos)]
    S["af"] = G.mean(0) / 2
    for sp in SUPER:
        S[f"af_{sp}"] = G[panel.super_pop.eq(sp).to_numpy()].mean(0) / 2
    P = S[[f"af_{sp}" for sp in SUPER]].to_numpy()
    pbar = P.mean(1)
    S["fst"] = P.var(1) / (pbar * (1 - pbar))
    S["maf"] = np.minimum(S.af, 1 - S.af)
    # LD between neighbouring thinned SNPs (r^2, all people pooled and within EUR / AFR)
    r2n = []
    for i in range(len(S) - 1):
        if S.locus[i] == S.locus[i + 1]:
            r2n.append(np.corrcoef(G[:, i], G[:, i + 1])[0, 1] ** 2)
    S["keep_ok"] = S.maf >= 0.05
    # principal components of all thinned SNPs
    Z = (G - G.mean(0)) / G.std(0)
    U, sv, _ = np.linalg.svd(Z, full_matrices=False)
    pcs = U[:, :4] * sv[:4]
    pcs = pcs / pcs.std(0)
    people = pd.DataFrame({"sample": panel["sample"], "population": panel["pop"], "super_population": panel["super_pop"],
                           "sex": panel["gender"].map({"female": "Female", "male": "Male"})})
    for k in range(4):
        people[f"pc{k + 1}"] = pcs[:, k]
    np.save(OUT / "dosage.npy", G)
    S.to_csv(OUT / "snps.csv", index=False)
    people.to_csv(OUT / "people.csv", index=False)
    print(f"\npeople {G.shape[0]}; SNPs kept {G.shape[1]}; super-populations {people.super_population.value_counts().to_dict()}; "
          f"sex {people.sex.value_counts().to_dict()}")
    print(f"neighbouring-SNP r2 (pooled): median {np.median(r2n):.3f}, IQR {np.percentile(r2n, 25):.3f}-{np.percentile(r2n, 75):.3f}, "
          f"share >= 0.3 {np.mean(np.array(r2n) >= 0.3):.2f}")
    print(f"Fst: median {S.fst.median():.3f}, 90th pct {S.fst.quantile(0.9):.3f}, max {S.fst.max():.3f}")
    ev = sv ** 2 / (sv ** 2).sum()
    print(f"PC variance shares: {np.round(ev[:6], 3).tolist()}")
    print("PC1-PC2 super-population means:")
    print(people.groupby("super_population")[["pc1", "pc2", "pc3", "pc4"]].mean().round(2).to_string())


if __name__ == "__main__":
    main()
