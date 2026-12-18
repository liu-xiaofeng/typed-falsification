#!/bin/bash
#SBATCH --job-name=fig3_cpu
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=scavenge
#SBATCH --requeue
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=experiments/4_published_claims/imaging_audit/logs/slurm/cpu_%j.log
# usage: sbatch scripts/run_cpu.sbatch <script.py> [args...]   (CPU-only Fig 3 steps; aggregates only in the log)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd experiments/4_published_claims/imaging_audit
echo "[$(date)] $(hostname) $*"
python3 -B "$@"
rc=$?
echo "[$(date)] exit $rc"
exit $rc
