#!/bin/bash
# Scheduling helper for XO (not part of the frozen pipeline; changes nothing in any run): keeps ONE gpu_devel job (6 h)
# working while work is left -- profile ad first (Alzheimer's typed + sequential), then profile xn (other fields, one-shot).
# Other XO jobs (scavenge_gpu) share the run lists through claim files and the typed phase through a per-profile lock.
# At most 8 devel jobs; stops after two consecutive devel jobs that ended neither COMPLETED nor TIMEOUT.
# usage: setsid nohup bash experiments/3_record_checks/exclusive_claims/scripts/xo_chain.sh > /dev/null 2>&1 &     (log: experiments/3_record_checks/exclusive_claims/logs/xo_chain.log)
set -u
P3=
XO=$P3/experiments/3_record_checks/exclusive_claims; PYA=python3
LOG=$XO/logs/xo_chain.log
log() { echo "[$(date '+%F %T')] $*" >> $LOG; }
state() { squeue -h -j "$1" -o %T 2>/dev/null; }
work() { $PYA -B $XO/scripts/xo_status.py --work $1 > /dev/null 2>&1; local rc=$?; [ $rc = 3 ] && return 1; return 0; }
log "chain starts (pid $$)"
fails=0
for attempt in $(seq 1 8); do
  if work ad; then PROF=ad; elif work xn; then PROF=xn; else log "no work left"; break; fi
  for try in $(seq 1 360); do
    J=$(sbatch --parsable -p gpu_devel --constraint="gpu:rtx_pro_6000_blackwell|gpu:h200" -t 06:00:00 --mem=240G --no-requeue \
          -J xo_dev_$PROF $XO/scripts/xo_worker.sbatch $PROF 2>> $LOG) && break
    sleep 120
  done
  log "attempt $attempt: profile $PROF -> devel job $J"
  while [ -n "$(state $J)" ]; do sleep 60; done
  END=$(sacct -n -X -j $J -o State,Elapsed 2>/dev/null | head -1 | xargs)
  log "devel job $J ended: $END"
  case $END in COMPLETED*|TIMEOUT*) fails=0 ;; *) fails=$((fails + 1)) ;; esac
  [ $fails -ge 2 ] && { log "two failed devel jobs in a row -> chain stops"; break; }
done
log "chain done"
