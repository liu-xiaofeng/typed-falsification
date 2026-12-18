#!/bin/bash
# DR: run when the GPU jobs are done. Checks completeness and runs the frozen analysis (wrapper only). Parts i-iii must be
# complete; part iv is analysed only if all of it is present (prespecified). Prints aggregates only.
# usage: bash experiments/1_sequential_agent/direction_instruction/scripts/dr_finish.sh
set -u
P3=; DR=$P3/experiments/1_sequential_agent/direction_instruction; PYA=python3
cd $P3
$PYA -B $DR/scripts/dr_status.py; rc=$?
[ $rc = 1 ] && { echo "parts i-iii not complete: nothing is analysed"; exit 1; }
echo "analysis script sha256 $(sha256sum $DR/scripts/analyze_dr.py | cut -d' ' -f1) (frozen: $(grep '^   experiments/1_sequential_agent/direction_instruction/scripts/analyze_dr.py' $DR/provenance/prespecified_DR.txt | awk '{print $2}'))"
$PYA -B $DR/scripts/analyze_dr.py
