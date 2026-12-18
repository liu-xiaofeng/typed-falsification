#!/bin/bash
#SBATCH -J nh_rtest
#SBATCH -p devel,day
#SBATCH -c 1
#SBATCH --mem 8G
#SBATCH -t 00:30:00
#SBATCH -o experiments/1_sequential_agent/health_survey/audit/logs/r_test_%j.log
# usage: sbatch rcheck/rtest.sbatch <R script>
module load R/4.4.1-foss-2022b-meta
Rscript "$1"
