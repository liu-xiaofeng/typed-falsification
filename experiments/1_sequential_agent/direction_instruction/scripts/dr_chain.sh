#!/bin/bash
# Scheduling helper for DR (not part of the frozen pipeline; changes nothing in any run): keeps ONE gpu_devel job (6 h)
# working while work is left -- profile xn first (social science, genetics, health survey: parts i-iii), then profile ad
# (Alzheimer's: parts i-iii, then part iv). At most 2 devel jobs per profile (so part iv gets at most about 12 GPU-hours,
# as prespecified); stops after two consecutive devel jobs that ended neither COMPLETED nor TIMEOUT.
# usage: setsid nohup bash experiments/1_sequential_agent/direction_instruction/scripts/dr_chain.sh > /dev/null 2>&1 &     (log: experiments/1_sequential_agent/direction_instruction/logs/dr_chain.log)
set -u
P3=
DR=$P3/experiments/1_sequential_agent/direction_instruction; PYA=python3
LOG=$DR/logs/dr_chain.log
log() { echo "[$(date '+%F %T')] $*" >> $LOG; }
state() { squeue -h -j "$1" -o %T 2>/dev/null; }
work() { $PYA -B $DR/scripts/dr_status.py --work $1 > /dev/null 2>&1; local rc=$?; [ $rc = 3 ] && return 1; return 0; }
log "chain starts (pid $$)"
fails=0; nxn=0; nad=0
for attempt in $(seq 1 4); do
  if work xn && [ $nxn -lt 2 ]; then PROF=xn; nxn=$((nxn + 1))
  elif work ad && [ $nad -lt 2 ]; then PROF=ad; nad=$((nad + 1))
  else log "no work left, or the job limit of a profile is reached (xn $nxn, ad $nad)"; break; fi
  for try in $(seq 1 360); do
    J=$(sbatch --parsable -p gpu_devel --constraint="gpu:rtx_pro_6000_blackwell|gpu:h200" -t 06:00:00 --mem=240G --no-requeue \
          -J dr_dev_$PROF $DR/scripts/dr_worker.sbatch $PROF 2>> $LOG) && break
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
