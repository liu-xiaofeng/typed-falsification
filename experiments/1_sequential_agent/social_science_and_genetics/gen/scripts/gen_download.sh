#!/bin/bash
# XD-G data acquisition: 1000 Genomes Phase 3 (GRCh37) panel + region extracts via remote tabix (bcftools, htslib/libcurl).
# Writes data/raw/panel.txt, data/raw/<locus>.tsv (CHROM POS ID REF ALT AF + GT per sample) and data/raw/samples.txt.
# Filters at extraction: biallelic SNPs, minor allele frequency >= 0.05 over all 2,504 samples. Prints counts only.
set -euo pipefail
cd "$(dirname "$0")/.."
module load BCFtools/1.21-GCC-13.3.0 >/dev/null 2>&1
B=https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/release/20130502
OUT=data/raw
curl -s -o $OUT/panel.txt $B/integrated_call_samples_v3.20130502.ALL.panel
echo "panel lines: $(wc -l < $OUT/panel.txt)"
while read -r name chr start end; do
  [ -z "$name" ] && continue
  url=$B/ALL.chr${chr}.phase3_shapeit2_mvncall_integrated_v5b.20130502.genotypes.vcf.gz
  cd $OUT
  bcftools view -r ${chr}:${start}-${end} -m2 -M2 -v snps -q 0.05:minor $url -Ou 2>/dev/null \
    | bcftools query -H -f '%CHROM\t%POS\t%ID\t%REF\t%ALT\t%INFO/AF[\t%GT]\n' > ${name}.tsv
  [ -f samples.txt ] || bcftools query -l $url > samples.txt 2>/dev/null
  rm -f ALL.chr${chr}.*.tbi
  cd - >/dev/null
  echo "$name chr$chr:$start-$end SNPs (MAF>=0.05, biallelic): $(($(wc -l < $OUT/${name}.tsv) - 1))"
done < scripts/loci.txt
echo "samples: $(wc -l < $OUT/samples.txt)"
sha256sum $OUT/panel.txt $OUT/*.tsv > $OUT/SHA256SUMS
