#!/bin/bash
#SBATCH -J nh_rsetup
#SBATCH -p devel,day
#SBATCH -c 1
#SBATCH --mem 6G
#SBATCH -t 01:00:00
#SBATCH -o experiments/1_sequential_agent/health_survey/audit/logs/r_setup_%j.log
# Check R on a compute node; install 'survey' into the project-local library experiments/1_sequential_agent/health_survey/audit/Rlib only.
A=experiments/1_sequential_agent/health_survey/audit
module purge 2>/dev/null
for m in R/4.4.1-foss-2022b-meta R/4.4.1-foss-2022b R/4.4.1-foss-2022b-bare; do module load $m 2>&1 && break; done
module list 2>&1 | tail -3
which Rscript && Rscript --version
export R_LIBS_USER=$A/Rlib
Rscript -e '
.libPaths(c(Sys.getenv("R_LIBS_USER"), .libPaths()))
cat("libPaths:", .libPaths(), sep="\n  ")
have <- requireNamespace("survey", quietly=TRUE)
cat("survey present before install:", have, "\n")
if (!have) install.packages("survey", lib=Sys.getenv("R_LIBS_USER"), repos="https://cloud.r-project.org")
library(survey); cat("survey version", as.character(packageVersion("survey")), "from", find.package("survey"), "\n")
cat("haven/foreign:", requireNamespace("foreign", quietly=TRUE), requireNamespace("haven", quietly=TRUE), "\n")
'
