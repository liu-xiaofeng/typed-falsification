#!/bin/bash
#SBATCH --job-name=fig3_R1
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=scavenge
#SBATCH --requeue
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=experiments/4_published_claims/imaging_audit/logs/slurm/R1_%j.log
# R1 permutation-p robustness (provenance/addendum_R1_permutation_p.txt). usage: sbatch scripts/run_R1.sh V|CONF
#   V     development check on D (controls; outcome-permuted claims 1-5; floor-only on the frozen D permutations)
#   CONF  C2 + E: N1 -> confirmed (E1-E4) -> contested sensitivity -> raw (S1) -> N2 x 20 -> floor-only decomposition
# Resumable (per-test cache); aggregates only in the log.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd experiments/4_published_claims/imaging_audit
PY="python3 -B"
A=scripts/audit
echo "[$(date)] $(hostname) stage $1"
if [ "$1" = "V" ]; then
  $PY $A/run_audit_perm.py --tables D --controls && $PY $A/analyze_perm.py D_pperm_controls --sim 0 || exit 3
  for s in 1 2 3 4 5; do
    $PY $A/run_audit_perm.py --tables D --arm confirmed --permute $s && \
    $PY $A/analyze_perm.py D_pperm_confirmed_perm$s --sim 0 > /dev/null || exit 4
    $PY $A/floor_only.py D_confirmed_perm$s && $PY $A/analyze_perm.py D_floor_confirmed_perm$s --sim 0 > /dev/null || exit 5
  done
  $PY $A/summarize_n2.py D_pperm_confirmed 5
  $PY $A/summarize_n2.py D_floor_confirmed 5
  cat results/audit/D_confirmed_N2.txt
elif [ "$1" = "CONF" ]; then
  $PY scripts/freeze_fig3.py --verify || exit 2
  $PY $A/run_audit_perm.py --tables CONF --controls && $PY $A/analyze_perm.py CONF_pperm_controls --sim 0 || exit 3
  grep -q "N1 stop rule (any flipped control discovered): pass" results/audit/CONF_pperm_controls_summary.txt || { echo "N1 STOP"; exit 4; }
  $PY $A/run_audit_perm.py --tables CONF --arm confirmed && $PY $A/analyze_perm.py CONF_pperm_confirmed --sim 500 || exit 5
  $PY $A/contested_sensitivity.py CONF_pperm_confirmed
  $PY $A/run_audit_perm.py --tables CONF --arm raw && $PY $A/analyze_perm.py CONF_pperm_raw --sim 500 || exit 6
  for s in $(seq 1 20); do
    $PY $A/run_audit_perm.py --tables CONF --arm confirmed --permute $s > /dev/null && \
    $PY $A/analyze_perm.py CONF_pperm_confirmed_perm$s --sim 0 > /dev/null || exit 7
  done
  $PY $A/summarize_n2.py CONF_pperm_confirmed 20
  $PY $A/floor_only.py CONF_confirmed && $PY $A/analyze_perm.py CONF_floor_confirmed --sim 500 || exit 8
  for s in $(seq 1 20); do
    $PY $A/floor_only.py CONF_confirmed_perm$s > /dev/null && \
    $PY $A/analyze_perm.py CONF_floor_confirmed_perm$s --sim 0 > /dev/null || exit 9
  done
  $PY $A/summarize_n2.py CONF_floor_confirmed 20
  $PY $A/compare_R1.py CONF
else
  echo "usage: run_R1.sh V|CONF"; exit 1
fi
echo "[$(date)] exit 0"
