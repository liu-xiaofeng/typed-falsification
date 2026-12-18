#!/bin/bash
#SBATCH --job-name=ext_cpu
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=devel
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=experiments/4_published_claims/literature_typing/logs/slurm/cpu_%j.log
# usage: sbatch scripts/run_cpu.sbatch <script.py> [args...]   (CPU-only external-validity steps: gate, execution, analysis)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd experiments/4_published_claims/literature_typing
echo "[$(date)] $(hostname) $*"
python3 -B "$@"
rc=$?
echo "[$(date)] exit $rc"
