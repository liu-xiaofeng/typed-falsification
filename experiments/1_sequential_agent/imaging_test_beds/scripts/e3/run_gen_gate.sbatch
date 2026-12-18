#!/bin/bash
#SBATCH --job-name=e3_gate
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=devel
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=experiments/1_sequential_agent/imaging_test_beds/logs/e3/gate_%j.log
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
PY=python3
S=experiments/1_sequential_agent/imaging_test_beds/scripts/e3
set -e
[ "${SKIP_GEN:-0}" = 1 ] || $PY -B $S/e3_generate.py
$PY -B $S/e3_gate.py 4
