#!/bin/bash
#SBATCH -J nh_rsim
#SBATCH -p devel,day
#SBATCH -c 1
#SBATCH --mem 16G
#SBATCH -t 02:00:00
#SBATCH -o experiments/1_sequential_agent/health_survey/audit/logs/r_sim_%j.log
module load R/4.4.1-foss-2022b-meta
export SIM_R=${SIM_R:-400}
Rscript experiments/1_sequential_agent/health_survey/audit/rcheck/sim_executor.R
