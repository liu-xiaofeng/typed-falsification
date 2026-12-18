#!/bin/bash
#SBATCH --job-name=fig3_sv
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=day
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=experiments/4_published_claims/imaging_audit/logs/slurm/sv_%j.log
# NOTE S-V2d: corrected audit = the frozen analysis steps of run_phaseD_tests.sh and run_R1.sh CONF, run on the
# corrected per-test tables (no test is re-run). Aggregates only.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
PY="python3 -B"
cd experiments/4_published_claims/imaging_audit
$PY scripts/audit/make_sv_arms.py || exit 2
cd ../fig3_audit_sv; A=scripts/audit
$PY $A/analyze_audit.py CONF_confirmed --sim 500 || exit 3
$PY $A/contested_sensitivity.py CONF_confirmed
$PY $A/analyze_audit.py CONF_raw --sim 500 || exit 4
for s in $(seq 1 20); do $PY $A/analyze_audit.py CONF_confirmed_perm$s --sim 0 > /dev/null || exit 5; done
$PY $A/summarize_n2.py CONF_confirmed 20
$PY $A/analyze_perm.py CONF_pperm_confirmed --sim 500 || exit 6
$PY $A/contested_sensitivity.py CONF_pperm_confirmed
$PY $A/analyze_perm.py CONF_pperm_raw --sim 500 || exit 7
for s in $(seq 1 20); do $PY $A/analyze_perm.py CONF_pperm_confirmed_perm$s --sim 0 > /dev/null || exit 8; done
$PY $A/summarize_n2.py CONF_pperm_confirmed 20
$PY $A/floor_only.py CONF_confirmed && $PY $A/analyze_perm.py CONF_floor_confirmed --sim 500 || exit 9
for s in $(seq 1 20); do
  $PY $A/floor_only.py CONF_confirmed_perm$s > /dev/null && $PY $A/analyze_perm.py CONF_floor_confirmed_perm$s --sim 0 > /dev/null || exit 10
done
$PY $A/summarize_n2.py CONF_floor_confirmed 20
$PY $A/compare_R1.py CONF
$PY $A/sensitivity_20261202.py
echo "[$(date)] exit 0"
