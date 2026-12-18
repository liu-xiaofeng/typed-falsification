#!/bin/bash
#SBATCH --job-name=fig3_D0
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=devel,scavenge
#SBATCH --requeue
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=experiments/4_published_claims/imaging_audit/logs/slurm/phaseD0_%j.log
# Phase D step D0 (prereg §3, §10): C2 tables of the 8 internal cohorts and E tables of OASIS, AIBL, HABS_MK with the
# frozen builders; integrity counts only. Stops here: the D0 counts are reviewed (allowed fixes only, logged in
# provenance/sec_D0_log.txt) before run_phaseD_tests.sh.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd experiments/4_published_claims/imaging_audit
PY="python3 -B"
$PY scripts/freeze_fig3.py --verify || exit 2
rc=0
for c in ADNI SCAN HABS_HD MCSA POINTER A4LEARN HABS ADNI_DOD; do
  echo "=== C2 $c"; $PY scripts/harmonise/build_tables.py --cohort $c --roles C2 --phase-d --workers 4 | grep -E "^\[|^rows|^built" || rc=1
done
for c in OASIS AIBL HABS_MK; do
  echo "=== E $c"; $PY scripts/harmonise/build_tables.py --cohort $c --roles E --phase-d --workers 4 | grep -E "^\[|^rows|^built" || rc=1
done
echo "[$(date)] exit $rc"
exit $rc
