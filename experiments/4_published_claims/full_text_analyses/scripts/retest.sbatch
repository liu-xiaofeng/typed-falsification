#!/bin/bash
#SBATCH --job-name=s1_retest
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=devel
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=experiments/4_published_claims/full_text_analyses/logs/retest_%j.log
# experiments/4_published_claims/full_text_analyses (S1) measure 3 on a compute node: re-test of the executable original analyses with the audit pipeline (aggregates only).
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd experiments/4_published_claims/full_text_analyses
python3 -B scripts/retest_original.py
