#!/bin/bash
#SBATCH --job-name=cbp_rows
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=devel
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=experiments/4_published_claims/imaging_audit/logs/slurm/cbp_rows_%j.log
# 2026-12-17 (NMI round): per-pair rows of the CDR-SB / MMSE same-people analysis for Supplementary Table 6. Pair-level output only.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd experiments/4_published_claims/imaging_audit
python3 -B scripts/audit/measure_pairs_same_people_rows.py
echo "exit $?"
