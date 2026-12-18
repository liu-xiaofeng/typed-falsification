#!/bin/bash
#SBATCH --job-name=nh_exec
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=day
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=experiments/1_sequential_agent/health_survey/audit/logs/exec_%j.log
# NH-AUDIT design-based execution (§8b) for one typing arm/model: specs B and C, weighted (primary) and unweighted
# (sensitivity). usage: sbatch scripts/nh_exec.sbatch <arm original|extended> [key q38]
set -u
ARM=${1:?arm}; KEY=${2:-q38}
A=experiments/1_sequential_agent/health_survey/audit
PYA=python3
export PYTHONDONTWRITEBYTECODE=1
module load R/4.4.1-foss-2022b-meta
cd $A
for V in b c; do
  for U in "" "--unweighted"; do
    env -u PYTHONPATH $PYA -B scripts/nh_execute.py --typing runs/typing_${ARM}_${KEY} --variant $V $U --extraction runs/extract_q38
    D=runs/exec_${ARM}_${KEY}_${V}${U:+_unw}
    Rscript scripts/nh_svy_execute.R $D/plans.jsonl $D/results.jsonl
  done
done
echo "[$(date)] done"
