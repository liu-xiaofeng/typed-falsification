#!/bin/bash
# rsIDs for the region extracts: the v5b genotype VCFs carry ID '.', the v5c sites VCF carries dbSNP IDs.
set -euo pipefail
cd "$(dirname "$0")/.."
module load BCFtools/1.21-GCC-13.3.0 >/dev/null 2>&1
URL=https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/release/20130502/ALL.wgs.phase3_shapeit2_mvncall_integrated_v5c.20130502.sites.vcf.gz
cd data/raw
while read -r name chr start end; do
  [ -z "$name" ] && continue
  bcftools query -r ${chr}:${start}-${end} -f '%CHROM\t%POS\t%ID\t%REF\t%ALT\n' $URL 2>/dev/null > ${name}.ids
  echo "$name ids: $(wc -l < ${name}.ids), with rs: $(cut -f3 ${name}.ids | grep -c '^rs' || true)"
done < ../../scripts/loci.txt
rm -f ALL.wgs.*.tbi
sha256sum *.ids >> SHA256SUMS
