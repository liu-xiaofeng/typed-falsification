#!/bin/bash
#SBATCH -J nh_rnhsr
#SBATCH -p devel,day
#SBATCH -c 1
#SBATCH --mem 8G
#SBATCH -t 00:30:00
#SBATCH -o experiments/1_sequential_agent/health_survey/audit/logs/r_nhsr158_%j.log
module load R/4.4.1-foss-2022b-meta
R=experiments/1_sequential_agent/health_survey/audit/rcheck/validate_nhsr158.R
FAST_RULE=0 Rscript $R
FAST_RULE=1 Rscript $R
