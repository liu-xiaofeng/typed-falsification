#!/bin/bash
# Body of xo_worker.sbatch (XO arm; experiments/3_record_checks/exclusive_claims/provenance/prespecified_XO.txt). One GPU = one vLLM replica of Qwen3.8-27B
# served with the frozen profile of the ORIGINAL runs of the field (as experiments/1_sequential_agent/same_claims_shuffled/scripts/ms_worker_body.sh):
#   ad : experiments/1_sequential_agent/imaging_test_beds/serving/popper_worker_body.sh profile q38main (Alzheimer's typed and sequential runs)
#   xn : the same flags plus --enable-auto-tool-choice --tool-call-parser qwen3_coder (experiments/1_sequential_agent/social_science_and_genetics/scripts/xd_worker.sbatch and
#        experiments/1_sequential_agent/health_survey/scripts/nh_worker.sbatch key q38: social science, genetics, NHANES, all arms; experiments/2_other_agents_and_models/one_shot_agent/scripts/ga_worker.sbatch:
#        the Alzheimer's one-shot agent)
# Phases, in this order (each restartable; several jobs may share the run lists through claim files):
#   D  until experiments/3_record_checks/exclusive_claims/provenance/A1x_FROZEN exists: type the development sentences with the prompt versions queued in
#      experiments/3_record_checks/exclusive_claims/dev/queue/<tag>.todo (experiments/3_record_checks/exclusive_claims/dev/prompts/system_<tag>.txt); no test unit is touched in this phase
#   T  typed falsification, one request per unit, temperature 0: A1_q38_new (current prompt, new units), A1x_q38_new and
#      A1x_q38_all (extended prompt; new units; every existing unit of the profile's fields)
#   G  (xn only) one-shot agent on the new units of all four fields, workers 28, timeout 60 min, as the original runs
#   S  sequential agent on the new units of the profile's fields, workers 28, timeout 150 min, as the original runs
# DUA: server on 127.0.0.1 of the compute node only; telemetry off; HF offline; the runners refuse non-loopback sockets.
set -u
PROFILE=${1:?profile ad|xn}; WORKERS=${2:-28}
P3=
XO=$P3/experiments/3_record_checks/exclusive_claims; E=${ENVS:?set ENVS}; W=${WEIGHTS:?set WEIGHTS}
PYP=$E/popper/bin/python; PYA=$E/ana/bin/python
PORT=$(( 20000 + ${SLURM_JOB_ID:-0} % 20000 ))
MODEL=$W/Qwen3.8-27B; NAME=local-qwen3.8-27b
TPL="{\"enable_thinking\": true, \"reasoning_effort\": \"${REASONING_EFFORT:?set REASONING_EFFORT}\"}"; SPEC='{"method":"mtp","num_speculative_tokens":3}'
case $PROFILE in
  ad) TOOL=(); DOMS=ad; TW=64; SEQ="xo_q38_pp_ad"; ONE="" ;;
  xn) TOOL=(--enable-auto-tool-choice --tool-call-parser qwen3_coder); DOMS=soc,gen,nh; TW=32
      SEQ="xo_q38_pp_soc+xo_q38_pp_gen+xo_q38_pp_nh"; ONE="xo_q38_os_ad+xo_q38_os_soc+xo_q38_os_gen+xo_q38_os_nh" ;;
  *) echo "unknown profile $PROFILE"; exit 1 ;;
esac
echo "[$(date)] job ${SLURM_JOB_ID:-} on $(hostname), partition ${SLURM_JOB_PARTITION:-}, port $PORT, profile $PROFILE, workers $WORKERS; revision $(cat $MODEL/REVISION.txt 2>/dev/null)"
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TRANSFORMERS_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_CACHE_ROOT=$W/.vllm_cache PYTHONDONTWRITEBYTECODE=1
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
VLOG=$XO/logs/slurm/vllm_${SLURM_JOB_ID:-x}.log
echo "profile $PROFILE model $MODEL name $NAME tpl $TPL spec $SPEC tool ${TOOL[*]:-none}" > $VLOG
$E/vllm/bin/vllm serve $MODEL --served-model-name $NAME --host 127.0.0.1 --port $PORT \
  --dtype bfloat16 --max-model-len 65536 --gpu-memory-utilization 0.92 --tensor-parallel-size 1 \
  --max-num-seqs 64 --enable-prefix-caching --reasoning-parser qwen3 "${TOOL[@]}" \
  --limit-mm-per-prompt '{"image":0,"video":0}' --default-chat-template-kwargs "$TPL" --speculative-config "$SPEC" >> $VLOG 2>&1 &
VPID=$!
trap 'echo "[$(date)] stopping vLLM $VPID"; kill $VPID 2>/dev/null; wait $VPID 2>/dev/null' EXIT
for i in $(seq 1 180); do
  curl -s -m 5 http://127.0.0.1:$PORT/v1/models >/dev/null && break
  kill -0 $VPID 2>/dev/null || { echo "vLLM died during startup; see $VLOG"; exit 1; }
  sleep 10
done
curl -s -m 5 http://127.0.0.1:$PORT/v1/models >/dev/null || { echo "vLLM not ready after 30 min"; exit 1; }
echo "[$(date)] vLLM ready"
cd $P3
CL="$PYP -B $XO/scripts/xo_typed_client.py --per-unit --ports $PORT --model $NAME"
# ---------------------------------------------------------------- D: prompt development (development sentences only)
FROZEN=$XO/provenance/A1x_FROZEN; T0=$(date +%s)
while [ ! -f $FROZEN ]; do
  for q in $XO/dev/queue/*.todo; do
    [ -e "$q" ] || continue
    tag=$(basename "$q" .todo)
    echo "[$(date)] development: typing the development sentences with prompt $tag"
    $CL --exp dev_$tag --system $XO/dev/prompts/system_$tag.txt --units $XO/dev/dev_units.jsonl --domains dev --workers 16 > $XO/logs/dev_$tag.log 2>&1
    mv "$q" "$XO/dev/queue/$tag.done"
  done
  [ $(( $(date +%s) - T0 )) -gt 7200 ] && { echo "[$(date)] no frozen prompt after 120 min; exiting"; exit 0; }
  sleep 10
done
A1X=$XO/prompts/system_A1x.txt
[ "$(sha256sum $A1X | cut -d' ' -f1)" = "$(head -1 $FROZEN | cut -d' ' -f1)" ] || { echo "prompt A1x does not match the frozen hash; exiting"; exit 1; }
echo "[$(date)] prompt A1x frozen: $(head -1 $FROZEN)"
# ---------------------------------------------------------------- T: typed falsification (one job per profile at a time)
LOCK=$XO/typed/.lock_$PROFILE
if mkdir $LOCK 2>/dev/null; then echo ${SLURM_JOB_ID:-0} > $LOCK/job; MINE=1
else H=$(cat $LOCK/job 2>/dev/null)
  if [ -n "$H" ] && [ "$H" != "${SLURM_JOB_ID:-0}" ] && [ -n "$(squeue -h -j "$H" -o %T 2>/dev/null)" ]; then MINE=0; echo "[$(date)] typed phase of profile $PROFILE is held by job $H; skipping it here"
  else echo ${SLURM_JOB_ID:-0} > $LOCK/job; MINE=1; fi
fi
if [ $MINE = 1 ]; then
  $CL --exp A1_q38_new  --system $P3/typed_falsification/prompts/system_A1.txt --units $XO/units/units_new.jsonl --domains $DOMS --workers $TW
  $CL --exp A1x_q38_new --system $A1X --units $XO/units/units_new.jsonl --domains $DOMS --workers $TW
  $CL --exp A1x_q38_all --system $A1X --units $XO/units/units_all.jsonl --domains $DOMS --workers $TW
  echo "[$(date)] T done: $(ls $XO/typed/runs/A1_q38_new 2>/dev/null | wc -l) + $(ls $XO/typed/runs/A1x_q38_new 2>/dev/null | wc -l) + $(ls $XO/typed/runs/A1x_q38_all 2>/dev/null | wc -l) unit files (all profiles)"
fi
# ---------------------------------------------------------------- G: one-shot agent (needs native tool calling: profile xn)
if [ -n "$ONE" ]; then
  $PYP -B $XO/scripts/xo_run_batch.py --exp $ONE --workers $WORKERS --timeout-min 60 --port $PORT
  echo "[$(date)] G driver finished"
fi
# ---------------------------------------------------------------- S: sequential agent (settings of the original runs)
$PYP -B $XO/scripts/xo_run_batch.py --exp $SEQ --workers $WORKERS --timeout-min 150 --port $PORT
echo "[$(date)] S driver finished"
grep -E "generation throughput|SpecDecoding" $VLOG | tail -2 | cut -c1-300
