#!/bin/bash
#SBATCH -J nh_rval
#SBATCH -p devel,day
#SBATCH -c 1
#SBATCH --mem 8G
#SBATCH -t 00:30:00
#SBATCH -o experiments/1_sequential_agent/health_survey/audit/logs/r_validate_%j.log
module load R/4.4.1-foss-2022b-meta
export R_LIBS_USER=experiments/1_sequential_agent/health_survey/audit/Rlib
Rscript experiments/1_sequential_agent/health_survey/audit/rcheck/validate_db303.R
