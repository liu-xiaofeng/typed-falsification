#!/bin/bash
#SBATCH --job-name=fig3_all
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=devel,scavenge
#SBATCH --requeue
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=experiments/4_published_claims/imaging_audit/logs/slurm/all_%j.log
# Phase A: rebuild every internal cohort's D table with the final framework (one code version for all tables),
# then the amyloid cut-offs, the ADNI validation, the dictionary and the availability projection. Aggregates only in the log.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd experiments/4_published_claims/imaging_audit
PY="python3 -B"
echo "[$(date)] $(hostname) code sha: $(cat scripts/harmonise/*.py | sha256sum | cut -c1-16)"
rc=0
for c in ADNI SCAN HABS_HD MCSA POINTER A4LEARN HABS ADNI_DOD; do
  echo "=== $c"; $PY scripts/harmonise/build_tables.py --cohort $c --workers 4 | grep -E "^\[|^rows|^built" || rc=1
done
$PY scripts/harmonise/derive_amyloid_cutoffs.py || rc=1
$PY scripts/harmonise/validate_adni.py > /dev/null || rc=1
$PY scripts/harmonise/write_dictionary.py || rc=1
$PY scripts/harmonise/availability.py || rc=1
echo "[$(date)] exit $rc"
exit $rc
