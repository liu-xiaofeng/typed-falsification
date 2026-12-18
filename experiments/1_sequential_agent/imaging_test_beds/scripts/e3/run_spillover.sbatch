#!/bin/bash
#SBATCH --job-name=e3_spill
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=devel
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=experiments/1_sequential_agent/imaging_test_beds/logs/e3/spill_%j.log
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python3 -B experiments/1_sequential_agent/imaging_test_beds/scripts/e3/e3_spillover.py 4 ${TRACER:-AV45,AV1451}
