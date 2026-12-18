#!/bin/bash
#SBATCH --job-name=fig3_valD
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=devel,scavenge
#SBATCH --requeue
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=experiments/4_published_claims/imaging_audit/logs/slurm/valD_%j.log
# Phase C pipeline validation on D: control panel (real D) and the claims ONLY with outcomes permuted (no claim
# result on real data is computed before the freeze). Aggregates only.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd experiments/4_published_claims/imaging_audit
PY="python3 -B"
rc=0
$PY scripts/audit/run_audit.py --tables D --controls && $PY scripts/audit/analyze_audit.py D_controls --sim 0 || rc=1
for s in 1 2 3 4 5; do
  $PY scripts/audit/run_audit.py --tables D --arm confirmed --permute $s && $PY scripts/audit/analyze_audit.py D_confirmed_perm$s --sim 0 || rc=1
done
$PY scripts/audit/run_audit.py --tables D --arm raw --permute 1 && $PY scripts/audit/analyze_audit.py D_raw_perm1 --sim 0 || rc=1
echo "[$(date)] exit $rc"
exit $rc
