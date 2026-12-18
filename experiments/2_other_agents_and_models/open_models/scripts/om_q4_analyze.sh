#!/bin/bash
# OM-Q4 analysis (prespecified_OM_Q4.txt section 5; frozen analysis code; aggregates only). Safe to run when only some arms are
# complete: om_analyze.py skips an agent arm with an empty test bed, so the sequential agent joins when its three beds are done.
# usage: bash scripts/om_q4_analyze.sh        -> logs in experiments/2_other_agents_and_models/open_models/logs/q4_analysis_<stamp>/
set -u
P3=; PY=python3
ST=$(date +%Y%m%d_%H%M); LD=$P3/experiments/2_other_agents_and_models/open_models/logs/q4_analysis_$ST; mkdir -p $LD
cd $P3/experiments/2_other_agents_and_models/open_models
if [ ! -f results/_pre_Q4/DONE ]; then mkdir -p results/_pre_Q4 && cp -p results/OM_paired.txt results/OM_typed_ext* results/_pre_Q4/ && touch results/_pre_Q4/DONE; fi
for b in e1 e2 e3; do n=$(ls results/om_q4_35b_pp_$b/*_*.json 2>/dev/null | wc -l); t=$(wc -l < results/om_q4_35b_pp_$b/jobs.jsonl); echo "sequential $b: $n / $t"; done | tee $LD/sequential_progress.txt
# the frozen om_analyze.py analyses an agent arm as soon as each bed has ANY result; hide the sequential arm unless every bed is complete
SEQ_DONE=1; for b in e1 e2 e3; do [ $(ls results/om_q4_35b_pp_$b/*_*.json 2>/dev/null | wc -l) = $(wc -l < results/om_q4_35b_pp_$b/jobs.jsonl) ] || SEQ_DONE=0; done
if [ $SEQ_DONE = 0 ] && ls results/om_q4_35b_pp_e1/*_*.json results/om_q4_35b_pp_e3/*_*.json >/dev/null 2>&1; then
  echo "sequential arm incomplete but all beds started: om_analyze would analyse a partial arm -> STOP (run again when complete)"; exit 2; fi
( cd $P3/experiments/2_other_agents_and_models/open_models && $PY -B scripts/om_analyze.py gemma4 glimmer huatuo3 mg2_26b mg2_e4b g4_26b g4_e4b q4_35b ) > $LD/om_analyze.log 2>&1; echo "om_analyze rc=$?"
( cd $P3/experiments/1_sequential_agent/social_science_and_genetics && $PY -B scripts/xd_analyze.py q4_35b ) > $LD/xd_analyze.log 2>&1; echo "xd_analyze rc=$?"
( cd $P3/experiments/1_sequential_agent/health_survey && $PY -B scripts/nh_analyze.py q4_35b ) > $LD/nh_analyze.log 2>&1; echo "nh_analyze rc=$?"
( cd $P3/experiments/2_other_agents_and_models/open_models && $PY -B scripts/om_q4_ni_analyze.py ) > $LD/ni_analyze_q4copy.log 2>&1; echo "ni copy rc=$?"
( cd $P3/experiments/2_other_agents_and_models/open_models && $PY -B scripts/om_q4_h2_row.py ) > $LD/h2_row.log 2>&1; echo "h2 row rc=$?"
grep -h "READING R3\|q4_35b" $LD/om_analyze.log | cut -c1-200 | head -20
echo "logs: $LD"
