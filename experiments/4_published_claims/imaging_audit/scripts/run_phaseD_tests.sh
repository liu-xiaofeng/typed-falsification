#!/bin/bash
#SBATCH --job-name=fig3_D1
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=devel,scavenge
#SBATCH --requeue
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=experiments/4_published_claims/imaging_audit/logs/slurm/phaseD1_%j.log
# Phase D steps D2-D5 (prereg §10): N1 controls (stop rule) -> confirmed arm (E1-E4) -> raw arm (S1) -> N2 permutations.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd experiments/4_published_claims/imaging_audit
PY="python3 -B"
$PY scripts/freeze_fig3.py --verify || exit 2
$PY scripts/audit/run_audit.py --tables CONF --controls && $PY scripts/audit/analyze_audit.py CONF_controls --sim 0 || exit 3
grep -q "N1 stop rule (any flipped control discovered): pass" results/audit/CONF_controls_summary.txt || { echo "N1 STOP"; exit 4; }
$PY scripts/audit/run_audit.py --tables CONF --arm confirmed && $PY scripts/audit/analyze_audit.py CONF_confirmed --sim 500 || exit 5
$PY scripts/audit/run_audit.py --tables CONF --arm raw && $PY scripts/audit/analyze_audit.py CONF_raw --sim 500 || exit 6
for s in $(seq 1 20); do
  $PY scripts/audit/run_audit.py --tables CONF --arm confirmed --permute $s > /dev/null && \
  $PY scripts/audit/analyze_audit.py CONF_confirmed_perm$s --sim 0 > /dev/null || exit 7
done
$PY scripts/audit/summarize_n2.py CONF_confirmed 20
echo "[$(date)] exit 0"
