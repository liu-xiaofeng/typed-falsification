#!/bin/bash
#SBATCH --job-name=t1_counts
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=devel
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=paper/tables/table1_counts_%j.log
cd paper/tables
python3 -B table1_cohort_counts.py
