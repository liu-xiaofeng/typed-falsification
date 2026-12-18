#!/bin/bash
#SBATCH -J xd_soc_gate
#SBATCH -p devel
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 01:30:00
#SBATCH -o experiments/1_sequential_agent/social_science_and_genetics/soc/results/gate_sim_%j.log
cd experiments/1_sequential_agent/social_science_and_genetics/soc/scripts
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B soc_gate.py sim ${1:-200}
