#!/bin/bash
# XO: run when the GPU jobs are done. Checks that every result is present, executes the typed records and runs the frozen
# analysis (wrapper only; the steps are xo_status.py, xo_execute.py, analyze_xo.py). Prints aggregates only.
# usage: bash experiments/3_record_checks/exclusive_claims/scripts/xo_finish.sh
set -eu
P3=; XO=$P3/experiments/3_record_checks/exclusive_claims; PYA=python3
cd $P3
$PYA -B $XO/scripts/xo_status.py || { echo "not complete: nothing is analysed"; exit 1; }
echo "analysis script sha256 $(sha256sum $XO/scripts/analyze_xo.py | cut -d' ' -f1) (frozen: $(grep '^   experiments/3_record_checks/exclusive_claims/scripts/analyze_xo.py' $XO/provenance/prespecified_XO.txt | awk '{print $2}'))"
$PYA -B $XO/scripts/xo_execute.py --units $XO/units/units_new.jsonl A1_q38_new A1x_q38_new
$PYA -B $XO/scripts/xo_execute.py --units $XO/units/units_all.jsonl A1x_q38_all
$PYA -B $XO/scripts/analyze_xo.py
