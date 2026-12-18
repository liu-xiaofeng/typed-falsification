#!/bin/bash
# Scheduling helper 2 for DR (note DR-N1 of the plan; changes nothing in any run). Waits until dr_chain.sh (pid given as
# $1) has ended and no dr_ job is in the queue, then keeps ONE gpu_devel job (6 h) working while work is left: profile xn
# if any xn work remains, else profile ad; at most 8 devel jobs for profile ad in total (counting those of dr_chain.sh),
# and 3 for xn; stops after two consecutive devel jobs that ended neither COMPLETED nor TIMEOUT.
# usage: setsid nohup bash experiments/1_sequential_agent/direction_instruction/scripts/dr_chain2.sh <pid of dr_chain.sh> > /dev/null 2>&1 &   (log: experiments/1_sequential_agent/direction_instruction/logs/dr_chain.log)
set -u
P3=
DR=$P3/experiments/1_sequential_agent/direction_instruction; PYA=python3
LOG=$DR/logs/dr_chain.log
log() { echo "[$(date '+%F %T')] $*" >> $LOG; }
state() { squeue -h -j "$1" -o %T 2>/dev/null; }
work() { $PYA -B $DR/scripts/dr_status.py --work $1 > /dev/null 2>&1; local rc=$?; [ $rc = 3 ] && return 1; return 0; }
used() { grep -c "profile $1 -> devel job" $LOG; }
log "chain2 starts (pid $$), waiting for chain pid ${1:-none} and the queue"
while [ -n "${1:-}" ] && kill -0 "$1" 2>/dev/null; do sleep 60; done
while squeue -u $USER -h -o %j | grep -q '^dr_'; do sleep 60; done
fails=0
for attempt in $(seq 1 10); do
  if work xn && [ $(used xn) -lt 3 ]; then PROF=xn
  elif work ad && [ $(used ad) -lt 8 ]; then PROF=ad
  else log "chain2: no work left, or the job limit is reached (xn $(used xn), ad $(used ad))"; break; fi
  for try in $(seq 1 360); do
    J=$(sbatch --parsable -p gpu_devel --constraint="gpu:rtx_pro_6000_blackwell|gpu:h200" -t 06:00:00 --mem=240G --no-requeue \
          -J dr_dev_$PROF $DR/scripts/dr_worker.sbatch $PROF 2>> $LOG) && break
    sleep 120
  done
  log "chain2 attempt $attempt: profile $PROF -> devel job $J"
  while [ -n "$(state $J)" ]; do sleep 60; done
  END=$(sacct -n -X -j $J -o State,Elapsed 2>/dev/null | head -1 | xargs)
  log "devel job $J ended: $END"
  case $END in COMPLETED*|TIMEOUT*) fails=0 ;; *) fails=$((fails + 1)) ;; esac
  [ $fails -ge 2 ] && { log "chain2: two failed devel jobs in a row -> stops"; break; }
done
log "chain2 done"
