#!/bin/bash
# Body of ms_worker.sbatch (MS arm). Serving = the frozen Qwen3.8-27B profile of the ORIGINAL sequential runs of the field:
#   ad : experiments/1_sequential_agent/imaging_test_beds/serving/popper_worker_body.sh profile q38main (Fig 1 Alzheimer's runs)
#   xn : experiments/1_sequential_agent/social_science_and_genetics/scripts/xd_worker.sbatch and experiments/1_sequential_agent/health_survey/scripts/nh_worker.sbatch key q38 (social science, genetics, NHANES):
#        the same flags plus --enable-auto-tool-choice --tool-call-parser qwen3_coder
# Driver: experiments/1_sequential_agent/same_claims_shuffled/scripts/ms_run_batch.py (copy of xd_run_batch.py; runners = the frozen original runners), workers 28,
# per-run timeout 150 min, launch margin 10 min -- as the original runs.
# DUA: server on 127.0.0.1 of the compute node only; telemetry off; HF offline; the runners refuse non-loopback sockets.
set -u
PROFILE=${1:?profile ad|xn}; EXPS=${2:?exp groups}; WORKERS=${3:-28}
P3=
MS=$P3/experiments/1_sequential_agent/same_claims_shuffled; E=${ENVS:?set ENVS}; W=${WEIGHTS:?set WEIGHTS}
PYP=$E/popper/bin/python
PORT=$(( 20000 + ${SLURM_JOB_ID:-0} % 20000 ))
MODEL=$W/Qwen3.8-27B; NAME=local-qwen3.8-27b
TPL="{\"enable_thinking\": true, \"reasoning_effort\": \"${REASONING_EFFORT:?set REASONING_EFFORT}\"}"; SPEC='{"method":"mtp","num_speculative_tokens":3}'
case $PROFILE in
  ad) TOOL=() ;;
  xn) TOOL=(--enable-auto-tool-choice --tool-call-parser qwen3_coder) ;;
  *) echo "unknown profile $PROFILE"; exit 1 ;;
esac
echo "[$(date)] job ${SLURM_JOB_ID:-} on $(hostname), partition ${SLURM_JOB_PARTITION:-}, port $PORT, profile $PROFILE, exps '$EXPS', workers $WORKERS; revision $(cat $MODEL/REVISION.txt 2>/dev/null)"
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TRANSFORMERS_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_CACHE_ROOT=$W/.vllm_cache PYTHONDONTWRITEBYTECODE=1
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
VLOG=$MS/logs/slurm/vllm_${SLURM_JOB_ID:-x}.log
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
$PYP -B $MS/scripts/ms_run_batch.py --exp $EXPS --workers $WORKERS --timeout-min 150 --port $PORT
echo "[$(date)] driver finished"
grep -E "generation throughput|SpecDecoding" $VLOG | tail -2 | cut -c1-300
